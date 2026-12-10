"""检测级 OSCR（Open Set Classification Rate）评估。

``open_set_eval.py`` 已经报告 AUROC / AUPR / FPR@95TPR / AURC，但缺开放集
检测最常被审稿人追问的 OSCR。本模块直接消费它的 ``scores.csv``，不需要重跑
推理，保证与主结果同一批框、同一套阈值口径。

定义（与 Open-Set Recognition 文献一致，落到检测框上）：

- CCR(tau)：已知框被正确接受的比例。``scores.csv`` 里的 known 行本身已经是
  “类别正确且 IoU≥0.5”的 TP，因此这里衡量的是“检测对了之后还敢不敢用”。
- FPR(tau)：未知框被错误接受的比例（未知 GT 被强行判成已知病）。
- 以 FPR 为横轴、CCR 为纵轴，从 (0,0) 到 (1,1) 的曲线下面积即 OSCR；
  随机打分器 ≈ 0.5，完美分离 = 1.0。

分母口径（论文必须写清楚）：
- 默认 ``detected``：FPR 的分母是“已检出的未知框”，与 ``open_set_eval.py``
  的 ``unknown_recall_detected`` 一致；
- ``gt``：用 metrics.json 的 ``unknown_gt_boxes`` 做分母，检测器漏掉的未知
  不计为误接受（没有预测就没有误判），但会拉低 FPR，需在正文说明；
- 已知侧分母默认是 ``scores.csv`` 的 known 行数；若 known GT 多于已检出 TP，
  用 ``--known-gt`` 传入真实分母，否则 CCR 会被高估。

用法::

    python training/research/oscr.py \
        --scores research_out/eval/S1_s42/scores.csv \
        --metrics research_out/eval/S1_s42/metrics.json \
        --scorer fusion --out research_out/oscr/S1_s42
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Sequence

import numpy as np

from risk_model import BoxRecord, load_metrics, load_scores, metrics_counts, write_csv, write_json


def _accepted(record: BoxRecord, tau: float, scorer: str) -> bool:
    score = record.score(scorer)
    return score is not None and score <= tau


def _curve_points(known: Sequence[BoxRecord], unknown: Sequence[BoxRecord],
                  scorer: str, known_total: float, unknown_total: float) -> list[dict]:
    scores = sorted({float(r.score(scorer)) for r in known + unknown
                     if r.score(scorer) is not None})
    if not scores:
        return []
    candidates = [scores[0] - 1e-9, *scores, scores[-1] + 1e-9]
    rows: list[dict] = []
    for tau in candidates:
        ccr = sum(1 for r in known if _accepted(r, tau, scorer)) / known_total
        fpr = sum(1 for r in unknown if _accepted(r, tau, scorer)) / unknown_total
        rows.append({"tau": round(float(tau), 6), "ccr": round(ccr, 6), "fpr": round(fpr, 6)})
    # 同一 FPR 只保留最高 CCR，去掉重复点后再按 FPR 排序
    best: dict[float, float] = {}
    for row in rows:
        best[row["fpr"]] = max(best.get(row["fpr"], 0.0), row["ccr"])
    points = [{"fpr": f, "ccr": c} for f, c in sorted(best.items())]
    # 补上端点，保证曲线从 (0,0) 到 (1,1)
    if not points or points[0]["fpr"] > 0:
        points.insert(0, {"fpr": 0.0, "ccr": 0.0})
    if points[-1]["fpr"] < 1.0:
        points.append({"fpr": 1.0, "ccr": points[-1]["ccr"]})
    return points


def _auc(points: Sequence[dict], x_key: str, y_key: str) -> float:
    area = 0.0
    for a, b in zip(points, points[1:]):
        width = float(b[x_key] - a[x_key])
        if width <= 0:
            continue
        area += width * (float(a[y_key]) + float(b[y_key])) / 2.0
    return float(area)


def _interp(points: Sequence[dict], target_fpr: float) -> float | None:
    """在 OSCR 曲线上线性插值给定 FPR 处的 CCR。"""
    if not points:
        return None
    for a, b in zip(points, points[1:]):
        x1, x2 = float(a["fpr"]), float(b["fpr"])
        if x1 <= target_fpr <= x2 and x2 > x1:
            ratio = (target_fpr - x1) / (x2 - x1)
            return float(a["ccr"]) + ratio * (float(b["ccr"]) - float(a["ccr"]))
    return float(points[-1]["ccr"]) if target_fpr >= float(points[-1]["fpr"]) else 0.0


def _p_auc(points: Sequence[dict], max_fpr: float) -> float | None:
    """FPR≤max_fpr 的归一化 pAUC（除以 max_fpr，随机≈max_fpr/2）。"""
    clipped = [p for p in points if float(p["fpr"]) <= max_fpr]
    if not clipped:
        return None
    if float(clipped[-1]["fpr"]) < max_fpr:
        ccr = _interp(points, max_fpr)
        if ccr is not None:
            clipped.append({"fpr": max_fpr, "ccr": ccr})
    area = _auc(clipped, "fpr", "ccr")
    return float(area / max_fpr) if max_fpr > 0 else None


def image_level_curve(records: Sequence[BoxRecord], scorer: str) -> list[dict]:
    """图级 OSCR：已知图用“最大未知度”，未知图用“最大未知度”。"""
    known: dict[str, float] = {}
    unknown: dict[str, float] = {}
    for r in records:
        score = r.score(scorer)
        if score is None:
            continue
        bucket = unknown if r.is_unknown else known
        bucket[r.image] = max(bucket.get(r.image, -math.inf), score)
    if not known or not unknown:
        return []
    scores = sorted(set(known.values()) | set(unknown.values()))
    candidates = [scores[0] - 1e-9, *scores, scores[-1] + 1e-9]
    rows = []
    for tau in candidates:
        ccr = sum(1 for s in known.values() if s <= tau) / len(known)
        fpr = sum(1 for s in unknown.values() if s <= tau) / len(unknown)
        rows.append({"tau": round(float(tau), 6), "ccr": round(ccr, 6), "fpr": round(fpr, 6)})
    best: dict[float, float] = {}
    for row in rows:
        best[row["fpr"]] = max(best.get(row["fpr"], 0.0), row["ccr"])
    points = [{"fpr": f, "ccr": c} for f, c in sorted(best.items())]
    if not points or points[0]["fpr"] > 0:
        points.insert(0, {"fpr": 0.0, "ccr": 0.0})
    if points[-1]["fpr"] < 1.0:
        points.append({"fpr": 1.0, "ccr": points[-1]["ccr"]})
    return points


def evaluate_oscr(records: Sequence[BoxRecord], scorer: str,
                  known_gt: int | None = None, unknown_gt: int | None = None,
                  denominator: str = "detected", level: str = "box") -> dict:
    """计算框级/图级 OSCR 及工作点。"""
    known = [r for r in records if not r.is_unknown and r.score(scorer) is not None]
    unknown = [r for r in records if r.is_unknown and r.score(scorer) is not None]
    if not known or not unknown:
        raise ValueError("known 或 unknown 侧没有可用检测框，无法计算 OSCR")

    known_total = float(known_gt or len(known))
    if denominator == "gt":
        unknown_total = float(unknown_gt or len(unknown))
    else:
        unknown_total = float(len(unknown))

    points = _curve_points(known, unknown, scorer, known_total, unknown_total)
    result = {
        "scorer": scorer,
        "level": level,
        "denominator": denominator,
        "n_known_boxes": len(known),
        "n_unknown_boxes": len(unknown),
        "known_denominator": known_total,
        "unknown_denominator": unknown_total,
        "oscr": round(_auc(points, "fpr", "ccr"), 6),
        "pauc_fpr_10": round(_p_auc(points, 0.10), 6) if _p_auc(points, 0.10) is not None else None,
        "ccr_at_fpr_1pct": round(_interp(points, 0.01), 6),
        "ccr_at_fpr_5pct": round(_interp(points, 0.05), 6),
        "ccr_at_fpr_10pct": round(_interp(points, 0.10), 6),
        "curve": points,
    }

    if level in {"image", "both"}:
        img_points = image_level_curve(records, scorer)
        if img_points:
            result["image"] = {
                "oscr": round(_auc(img_points, "fpr", "ccr"), 6),
                "pauc_fpr_10": round(_p_auc(img_points, 0.10), 6),
                "n_images": len({r.image for r in records if r.score(scorer) is not None}),
                "curve": img_points,
            }
    return result


def _setup_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def plot_oscr(path: Path, result: dict) -> None:
    points = result.get("curve") or []
    if not points:
        return
    plt = _setup_matplotlib()
    fig, ax = plt.subplots(figsize=(5.2, 4.6), dpi=150)
    ax.plot([p["fpr"] for p in points], [p["ccr"] for p in points],
            color="#1f77b4", lw=2, label=f"OSCR={result['oscr']:.3f}")
    ax.plot([0, 1], [0, 1], ls="--", color="#999999", lw=1, label="random=0.500")
    ax.set_xlabel("FPR (unknown accepted / unknown)")
    ax.set_ylabel("CCR (known correctly accepted / known)")
    ax.set_title(f"OSCR - {result['scorer']} ({result['level']})")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="检测级 OSCR 评估（复用 scores.csv）")
    parser.add_argument("--scores", required=True)
    parser.add_argument("--metrics", default="")
    parser.add_argument("--scorer", default="fusion",
                        choices=["msp", "entropy", "energy", "mahalanobis", "proto", "fusion"])
    parser.add_argument("--known-gt", type=int, default=0,
                        help="已知 GT 总数；缺省用 scores.csv 的 known 行数")
    parser.add_argument("--unknown-gt", type=int, default=0,
                        help="未知 GT 总数；denominator=gt 时必须给或用 metrics.json")
    parser.add_argument("--denominator", default="detected", choices=["detected", "gt"])
    parser.add_argument("--level", default="both", choices=["box", "image", "both"])
    parser.add_argument("--out", default="")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    metrics = load_metrics(args.metrics or None)
    counts = metrics_counts(metrics)
    records = load_scores(args.scores, scorer=args.scorer)
    if not records:
        print(f"[错误] {args.scores} 没有可用记录", file=sys.stderr)
        return 2

    known_gt = args.known_gt or counts.get("known_boxes")
    unknown_gt = args.unknown_gt or counts.get("unknown_gt_boxes")
    result = evaluate_oscr(records, args.scorer, known_gt, unknown_gt,
                           denominator=args.denominator, level=args.level)

    out_dir = Path(args.out) if args.out else Path(args.scores).parent / "oscr"
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "oscr.json", result)
    write_csv(out_dir / "oscr_curve.csv", result["curve"])
    plot_oscr(out_dir / "oscr.png", result)
    if "image" in result:
        write_csv(out_dir / "oscr_image_curve.csv", result["image"]["curve"])

    print(f"[完成] OSCR={result['oscr']:.4f}  "
          f"pAUC@FPR10={result.get('pauc_fpr_10')}  "
          f"CCR@FPR5={result.get('ccr_at_fpr_5pct')}")
    print(f"[输出] {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

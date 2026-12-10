"""拒识样本的专家复核工具：抽样、标注表、一致性分析。

论文里“转人工”不能只是一句成本假设，至少要回答三个问题：

1. 被拒识的样本里，究竟有多少是真未知？（拒识精确率）
2. 多位植保人员对同一批图的判断一致吗？（Cohen / Fleiss kappa）
3. 复核一张图要多久、每千次拒识要花多少人工？（工作量）

本模块提供三个子命令：

- ``sample``：从 ``scores.csv`` 按 tau 抽出被拒识的图，生成盲标 CSV（不暴露 GT）；
- ``simulate``：用 GT 自动填充标注，仅用于跑通分析与测试，不能当专家结论；
- ``analyze``：读标注结果，输出拒识精确率（Wilson CI）、kappa、复核工时。

用法::

    # 1) 抽样
    python training/research/expert_review.py sample \
        --scores research_out/eval/S1_s42/scores.csv \
        --scorer fusion --tau 0.741169 --n 300 \
        --out research_out/expert/review_sheet.csv

    # 2) 专家填写 label/reviewer/seconds 后
    python training/research/expert_review.py analyze \
        --sheet research_out/expert/review_sheet.csv \
        --out research_out/expert/analysis

label 取值：``unknown`` / ``known`` / ``uncertain``。
"""
from __future__ import annotations

import argparse
import csv
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, Sequence

from risk_model import (BoxRecord, canonical_class, load_scores, write_csv, write_json)

LABELS = ("unknown", "known", "uncertain")


# ============================================================
# 基础统计
# ============================================================
def wilson_interval(success: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """二项比例的 Wilson 置信区间。"""
    if total <= 0:
        return (0.0, 1.0)
    p = success / total
    denom = 1.0 + z * z / total
    centre = p + z * z / (2.0 * total)
    margin = z * math.sqrt(p * (1 - p) / total + z * z / (4.0 * total * total))
    return (max(0.0, (centre - margin) / denom), min(1.0, (centre + margin) / denom))


def cohen_kappa(a: Sequence[str], b: Sequence[str]) -> float | None:
    """两位评分者的 Cohen's kappa；只统计双方都非空的条目。"""
    pairs = [(x, y) for x, y in zip(a, b) if x and y]
    if len(pairs) < 2:
        return None
    n = len(pairs)
    po = sum(1 for x, y in pairs if x == y) / n
    ca, cb = Counter(x for x, _ in pairs), Counter(y for _, y in pairs)
    pe = sum((ca[label] / n) * (cb[label] / n) for label in set(ca) | set(cb))
    if pe >= 1.0:
        return 1.0
    return (po - pe) / (1.0 - pe)


def fleiss_kappa(ratings: Iterable[Sequence[str]]) -> float | None:
    """Fleiss' kappa；允许每条目评分人数不同，少于 2 人的条目跳过。"""
    items = [list(r) for r in ratings if len([v for v in r if v]) >= 2]
    if not items:
        return None
    labels = sorted({v for item in items for v in item if v})
    if not labels:
        return None
    p_items: list[float] = []
    total_by_label = Counter()
    total_ratings = 0
    for item in items:
        values = [v for v in item if v]
        m = len(values)
        counts = Counter(values)
        p_items.append((sum(c * c for c in counts.values()) - m) / (m * (m - 1)))
        total_by_label.update(counts)
        total_ratings += m
    p_bar = sum(p_items) / len(p_items)
    p_e = sum((total_by_label[label] / total_ratings) ** 2 for label in labels)
    if p_e >= 1.0:
        return 1.0
    return (p_bar - p_e) / (1.0 - p_e)


def _normalize_label(value: object) -> str:
    text = str(value or "").strip().lower()
    if text in {"unknown", "u", "未知", "新病害", "其他"}:
        return "unknown"
    if text in {"known", "k", "已知", "已知病害"}:
        return "known"
    if text in {"uncertain", "?", "不确定", "存疑"}:
        return "uncertain"
    return ""


# ============================================================
# 抽样
# ============================================================
def sample_rejected(records: Sequence[BoxRecord], tau: float, scorer: str,
                    n: int, seed: int = 42) -> list[dict]:
    """每个被拒识的图取“最可疑框”，随机抽 n 张；不写入 GT 以免专家被引导。"""
    by_image: dict[str, BoxRecord] = {}
    for r in records:
        score = r.score(scorer)
        if score is None or score <= tau:
            continue
        current = by_image.get(r.image)
        if current is None or (r.score(scorer) or -math.inf) > (current.score(scorer) or -math.inf):
            by_image[r.image] = r
    items = list(by_image.values())
    random.Random(seed).shuffle(items)
    chosen = items[:max(0, int(n))]
    return [{
        "review_id": f"R{i + 1:04d}",
        "image": r.image,
        "pred_class": r.pred_class,
        "score": round(float(r.score(scorer)), 6),
        "conf": round(r.conf, 4),
        "label": "",
        "reviewer": "",
        "seconds": "",
        "notes": "",
    } for i, r in enumerate(chosen)]


def simulate_sheet(records: Sequence[BoxRecord], tau: float, scorer: str,
                   n: int, seed: int = 42, noise: float = 0.1,
                   reviewers: int = 2) -> list[dict]:
    """用 GT 生成两位“模拟专家”的盲标结果，仅供流程测试。"""
    sampled = sample_rejected(records, tau, scorer, n, seed)
    by_image = {r.image: r for r in records if r.score(scorer) is not None}
    rng = random.Random(seed + 1)
    rows: list[dict] = []
    for item in sampled:
        record = by_image.get(item["image"])
        truth = "unknown" if (record and record.is_unknown) else "known"
        for k in range(max(2, reviewers)):
            label = truth
            if rng.random() < noise:
                label = rng.choice([x for x in LABELS if x != truth])
            rows.append({
                **{key: value for key, value in item.items() if key != "label"},
                "label": label,
                "reviewer": f"expert_{k + 1}",
                "seconds": round(rng.uniform(20, 90), 1),
            })
    return rows


# ============================================================
# 分析
# ============================================================
def read_sheet(path: str | Path) -> list[dict]:
    sheet = Path(path)
    if not sheet.is_file():
        raise FileNotFoundError(f"标注表不存在：{sheet}")
    rows: list[dict] = []
    with open(sheet, "r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            label = _normalize_label(row.get("label"))
            if not label:
                continue
            rows.append({
                "review_id": str(row.get("review_id", "")).strip(),
                "image": str(row.get("image", "")).strip(),
                "pred_class": canonical_class(row.get("pred_class")),
                "score": float(row.get("score") or 0.0),
                "label": label,
                "reviewer": str(row.get("reviewer", "")).strip() or "anonymous",
                "seconds": float(row.get("seconds") or 0.0),
            })
    return rows


def analyze_sheet(rows: Sequence[dict]) -> dict:
    if not rows:
        raise ValueError("标注表为空或没有有效 label")
    labels = Counter(row["label"] for row in rows)
    decided = [row for row in rows if row["label"] in {"unknown", "known"}]
    n_unknown = sum(1 for row in decided if row["label"] == "unknown")
    low, high = wilson_interval(n_unknown, len(decided))
    reviewers = sorted({row["reviewer"] for row in rows})
    by_reviewer: dict[str, dict[str, str]] = defaultdict(dict)
    for row in rows:
        by_reviewer[row["reviewer"]].setdefault(row["image"], row["label"])

    kappas: list[float] = []
    for i in range(len(reviewers)):
        for j in range(i + 1, len(reviewers)):
            a, b = by_reviewer[reviewers[i]], by_reviewer[reviewers[j]]
            common = sorted(set(a) & set(b))
            kappa = cohen_kappa([a[img] for img in common], [b[img] for img in common])
            if kappa is not None:
                kappas.append(kappa)

    images = sorted({row["image"] for row in rows})
    fleiss = fleiss_kappa([[by_reviewer[rev].get(img, "") for rev in reviewers] for img in images])
    times = [row["seconds"] for row in rows if row["seconds"] > 0]
    avg_seconds = sum(times) / len(times) if times else None

    # 每个预测类别被专家确认为 unknown 的比例：哪类最容易被误判成“已知”？
    by_class: dict[str, Counter] = defaultdict(Counter)
    for row in decided:
        by_class[row["pred_class"]][row["label"]] += 1
    class_rows = [{
        "pred_class": name,
        "unknown": counts.get("unknown", 0),
        "known": counts.get("known", 0),
        "unknown_share": round(counts.get("unknown", 0) / max(1, sum(counts.values())), 4),
    } for name, counts in sorted(by_class.items())]

    return {
        "n_ratings": len(rows),
        "n_images": len(images),
        "n_reviewers": len(reviewers),
        "reviewers": reviewers,
        "label_counts": dict(labels),
        "n_decided": len(decided),
        "rejection_precision": round(n_unknown / len(decided), 4) if decided else None,
        "rejection_precision_ci": [round(low, 4), round(high, 4)],
        "cohen_kappa_mean": round(sum(kappas) / len(kappas), 4) if kappas else None,
        "cohen_kappa_min": round(min(kappas), 4) if kappas else None,
        "cohen_kappa_max": round(max(kappas), 4) if kappas else None,
        "n_pairs": len(kappas),
        "fleiss_kappa": round(fleiss, 4) if fleiss is not None else None,
        "avg_review_seconds": round(avg_seconds, 2) if avg_seconds is not None else None,
        "median_review_seconds": (round(sorted(times)[len(times) // 2], 2) if times else None),
        "review_minutes_per_1000": (round(avg_seconds * 1000 / 60.0, 1)
                                    if avg_seconds is not None else None),
        "by_pred_class": class_rows,
    }


def build_markdown(result: dict) -> str:
    lines = [
        "# 专家复核分析",
        "",
        f"- 评分条数：{result['n_ratings']}；图片数：{result['n_images']}；"
        f"专家数：{result['n_reviewers']}",
        f"- 类别分布：{result['label_counts']}",
        "",
        "## 1. 拒识精确率",
        "",
        f"- 在 {result['n_decided']} 条明确判断中，未知占 "
        f"{result['rejection_precision']:.1%}，"
        f"Wilson 95% CI [{result['rejection_precision_ci'][0]:.1%}, "
        f"{result['rejection_precision_ci'][1]:.1%}]",
        "",
        "## 2. 一致性",
        "",
        f"- Cohen's kappa：均值 {result['cohen_kappa_mean']}，"
        f"范围 [{result['cohen_kappa_min']}, {result['cohen_kappa_max']}]，"
        f"{result['n_pairs']} 对",
        f"- Fleiss' kappa：{result['fleiss_kappa']}",
        "",
        "## 3. 复核工作量",
        "",
        f"- 平均 {result['avg_review_seconds']} 秒/张，"
        f"中位数 {result['median_review_seconds']} 秒；"
        f"每千次拒识约 {result['review_minutes_per_1000']} 分钟",
        "",
        "## 4. 各预测类别的拒识纯度",
        "",
        "| 预测类别 | 专家判未知 | 专家判已知 | 未知占比 |",
        "|---|---:|---:|---:|",
    ]
    for row in result["by_pred_class"]:
        lines.append(f"| {row['pred_class']} | {row['unknown']} | {row['known']} | "
                     f"{row['unknown_share']:.1%} |")
    lines += [
        "",
        "## 口径",
        "",
        "- `simulate` 生成的标注只用于流程测试，不能作为论文中的专家结论。",
        "- kappa 低于 0.4 说明“已知/未知”的边界本身存在争议，"
        "论文应讨论标注指南而不是只报一个数字。",
        "- 拒识精确率高不代表风险低：还要结合各预测类别的施药代价看。",
        "",
    ]
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="拒识样本专家复核：抽样 / 模拟 / 分析")
    sub = parser.add_subparsers(dest="command", required=True)

    sample = sub.add_parser("sample", help="从 scores.csv 抽被拒识的图生成盲标表")
    sample.add_argument("--scores", required=True)
    sample.add_argument("--scorer", default="fusion")
    sample.add_argument("--tau", type=float, required=True)
    sample.add_argument("--n", type=int, default=300)
    sample.add_argument("--seed", type=int, default=42)
    sample.add_argument("--out", required=True)

    simulate = sub.add_parser("simulate", help="用 GT 生成模拟标注（仅测试流程）")
    simulate.add_argument("--scores", required=True)
    simulate.add_argument("--scorer", default="fusion")
    simulate.add_argument("--tau", type=float, required=True)
    simulate.add_argument("--n", type=int, default=300)
    simulate.add_argument("--noise", type=float, default=0.1)
    simulate.add_argument("--reviewers", type=int, default=2)
    simulate.add_argument("--seed", type=int, default=42)
    simulate.add_argument("--out", required=True)

    analyze = sub.add_parser("analyze", help="分析专家标注表")
    analyze.add_argument("--sheet", required=True)
    analyze.add_argument("--out", required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command in {"sample", "simulate"}:
        records = load_scores(args.scores, scorer=args.scorer)
        if args.command == "sample":
            rows = sample_rejected(records, args.tau, args.scorer, args.n, args.seed)
        else:
            rows = simulate_sheet(records, args.tau, args.scorer, args.n,
                                  args.seed, args.noise, args.reviewers)
        write_csv(Path(args.out), rows)
        print(f"[完成] 写出 {len(rows)} 行 -> {args.out}")
        return 0

    rows = read_sheet(args.sheet)
    result = analyze_sheet(rows)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "expert_review.json", result)
    write_csv(out_dir / "by_pred_class.csv", result["by_pred_class"])
    (out_dir / "expert_review.md").write_text(build_markdown(result), encoding="utf-8")
    print(f"[完成] 拒识精确率={result['rejection_precision']}  "
          f"kappa={result['cohen_kappa_mean']}  "
          f"平均复核={result['avg_review_seconds']}s")
    print(f"[输出] {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

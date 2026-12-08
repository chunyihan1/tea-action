"""绘制已知/未知打分分布对比图（论文 Introduction 的动机图，图 2）。

输入是 open_set_eval.py 产出的 scores.csv（可传多份，按 run 合并）：
    source, image, class, gt_class, conf, anchor_iou, msp, entropy, energy,
    mahalanobis, proto, fusion, rejected_calib, rejected_cost

输出：
    score_distribution.png   每个打分器一格：已知框（蓝）与未知框（红）的分布
    score_separation.csv     每个打分器的均值/中位数/重叠度（粗略 AUROC）

用法：
    python training/research/plot_score_distribution.py ^
        --scores research_out/eval/S1_s42/scores.csv ^
        --out-dir research_out/figures

多 run 合并：
    python training/research/plot_score_distribution.py ^
        --pattern "research_out/eval/S1_s*/scores.csv" --out-dir research_out/figures
"""
from __future__ import annotations

import argparse
import csv
import glob
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# 中文标签（Windows 自带字体）
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

DEFAULT_SCORERS = ["msp", "entropy", "energy", "mahalanobis", "proto", "fusion"]
SCORER_CN = {
    "msp": "MSP（最大 softmax 概率）",
    "entropy": "Entropy（预测熵）",
    "energy": "Energy（自由能）",
    "mahalanobis": "Mahalanobis（马氏距离）",
    "proto": "Prototype（原型余弦）",
    "fusion": "Fusion（融合）",
}


def read_scores(paths: list[Path], scorers: list[str]) -> dict[str, dict[str, list[float]]]:
    """读入多份 scores.csv，返回 {打分器: {"known": [...], "unknown": [...]}}。"""
    data = {s: {"known": [], "unknown": []} for s in scorers}
    for path in paths:
        with open(path, encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                source = (row.get("source") or "").strip().lower()
                if source not in ("known", "unknown"):
                    continue
                for s in scorers:
                    raw = row.get(s)
                    if raw in (None, ""):
                        continue
                    try:
                        value = float(raw)
                    except ValueError:
                        continue
                    if math.isnan(value):
                        continue
                    data[s][source].append(value)
    return data


def auroc_quick(known: list[float], unknown: list[float]) -> float | None:
    """用秩统计算 AUROC（未知分数越高越好），无 sklearn 依赖。"""
    if not known or not unknown:
        return None
    all_scores = np.array(known + unknown, dtype=float)
    order = np.argsort(all_scores, kind="mergesort")
    ranks = np.empty(len(all_scores), dtype=float)
    ranks[order] = np.arange(1, len(all_scores) + 1)
    # 处理并列：取平均秩
    sorted_scores = all_scores[order]
    i = 0
    while i < len(sorted_scores):
        j = i
        while j + 1 < len(sorted_scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    n_known, n_unknown = len(known), len(unknown)
    # 所有打分器都是"越高越未知"，因此 AUC = P(未知分数 > 已知分数)，
    # 用未知样本的秩和计算（未知样本排在数组后半部）。
    rank_sum_unknown = float(ranks[n_known:].sum())
    return float((rank_sum_unknown - n_unknown * (n_unknown + 1) / 2) / (n_known * n_unknown))


def plot(data: dict[str, dict[str, list[float]]], out_png: Path, title: str) -> list[dict]:
    rows = []
    panels = [(s, data[s]) for s in data if data[s]["known"] and data[s]["unknown"]]
    if not panels:
        raise SystemExit("[错误] scores.csv 里没有可用的已知/未知分数，检查 source 列是否为 known/unknown")

    ncols = min(3, len(panels))
    nrows = int(math.ceil(len(panels) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.4 * ncols, 3.4 * nrows), squeeze=False)
    for ax, (scorer, group) in zip(axes.flat, panels):
        known = np.array(group["known"], dtype=float)
        unknown = np.array(group["unknown"], dtype=float)
        lo = float(min(known.min(), unknown.min()))
        hi = float(max(known.max(), unknown.max()))
        bins = np.linspace(lo, hi, 60)
        ax.hist(known, bins=bins, alpha=0.55, label=f"已知类（n={len(known)}）", color="#2b6cb0")
        ax.hist(unknown, bins=bins, alpha=0.55, label=f"未知类（n={len(unknown)}）", color="#c53030")
        ax.set_title(SCORER_CN.get(scorer, scorer), fontsize=11)
        ax.set_xlabel("未知度分数（越大越未知）")
        ax.set_ylabel("框数")
        ax.legend(fontsize=8)
        au = auroc_quick(list(known), list(unknown))
        rows.append({
            "scorer": scorer,
            "n_known": len(known),
            "n_unknown": len(unknown),
            "mean_known": round(float(known.mean()), 4),
            "mean_unknown": round(float(unknown.mean()), 4),
            "median_known": round(float(np.median(known)), 4),
            "median_unknown": round(float(np.median(unknown)), 4),
            "auroc": round(au, 4) if au is not None else "",
        })
    for ax in axes.flat[len(panels):]:
        ax.axis("off")
    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=160)
    plt.close(fig)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="已知/未知打分分布对比图（论文图 2）")
    ap.add_argument("--scores", nargs="*", default=[], help="一份或多份 scores.csv")
    ap.add_argument("--pattern", default=None, help="通配符，如 research_out/eval/S1_s*/scores.csv")
    ap.add_argument("--out-dir", default="research_out/figures", help="输出目录")
    ap.add_argument("--scorers", default=",".join(DEFAULT_SCORERS), help="逗号分隔的打分器名")
    ap.add_argument("--title", default=None, help="图标题，默认自动")
    args = ap.parse_args()

    paths = [Path(p) for p in args.scores]
    if args.pattern:
        paths += [Path(p) for p in sorted(glob.glob(args.pattern))]
    paths = [p for p in paths if p.is_file()]
    if not paths:
        raise SystemExit("[错误] 未找到 scores.csv，请检查 --scores / --pattern")

    scorers = [s.strip() for s in args.scorers.split(",") if s.strip()]
    data = read_scores(paths, scorers)
    tag = paths[0].parent.name if len(paths) == 1 else f"合并 {len(paths)} 个 run"
    title = args.title or f"已知类与未知类的未知度分数分布（{tag}）"

    out_dir = Path(args.out_dir)
    out_png = out_dir / f"score_distribution_{tag.replace(' ', '_')}.png"
    rows = plot(data, out_png, title)

    out_csv = out_dir / f"score_separation_{tag.replace(' ', '_')}.csv"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"[完成] 图：{out_png}")
    print(f"[完成] 表：{out_csv}")
    for r in rows:
        print(f"  {r['scorer']:<12} AUROC≈{r['auroc']}  "
              f"已知均值={r['mean_known']}  未知均值={r['mean_unknown']}")


if __name__ == "__main__":
    main()

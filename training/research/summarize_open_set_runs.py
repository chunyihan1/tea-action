"""汇总 figshare 开放集实验的多种子结果（闭集 + 拒识），输出 markdown 表。

用法::

    python training/research/summarize_open_set_runs.py
    python training/research/summarize_open_set_runs.py --out docs/custom.md

数据来源（全部自动发现，不手填数字）：
  research_out/runs_figshare/<S1|S5>_s<seed>[_tag]/results.csv   逐 epoch 指标
  research_out/eval_ext/<run>/metrics.json                       含 openmax/knn 的评估（优先）
  research_out/eval_figshare/<run>/metrics.json                  早期 6 打分器评估（回退）

run 名约定：``<划分>_s<seed>`` 为基线（yolov8s）；``_n`` / ``_m`` 为模型家族对比；
``_rerun`` 为早停重跑。tag 会作为"模型"列输出，聚合时按 (划分, 模型) 分组。
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import time
from pathlib import Path

BASE = Path(__file__).resolve().parents[2]
RUNS = BASE / "research_out" / "runs_figshare"
EVAL_DIRS = [BASE / "research_out" / "eval_ext",
             BASE / "research_out" / "eval_figshare"]
RUN_RE = re.compile(r"^(S\d+)_s(\d+)(?:_([A-Za-z0-9]+))?$")
SCORERS = ["msp", "entropy", "energy", "mahalanobis", "proto", "fusion",
           "openmax", "knn"]


def read_best(run_dir: Path) -> dict | None:
    csv_path = run_dir / "results.csv"
    if not csv_path.is_file():
        return None
    with csv_path.open("r", encoding="utf-8", errors="replace") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        return None
    best = max(rows, key=lambda r: float(r["metrics/mAP50-95(B)"]))
    return {
        "best_epoch": int(float(best["epoch"])),
        "epochs_run": int(float(rows[-1]["epoch"])),
        "P": float(best["metrics/precision(B)"]),
        "R": float(best["metrics/recall(B)"]),
        "mAP50": float(best["metrics/mAP50(B)"]),
        "mAP5095": float(best["metrics/mAP50-95(B)"]),
        "time_s": float(rows[-1]["time"]),
    }


def is_running(run_dir: Path, minutes: float = 10.0) -> bool:
    """results.csv 近 minutes 分钟内有更新 → 该 run 仍在训练，不得计入汇总。"""
    p = run_dir / "results.csv"
    if not p.is_file():
        return False
    return (time.time() - p.stat().st_mtime) < minutes * 60


def read_eval(run: str) -> dict | None:
    for root in EVAL_DIRS:
        p = root / run / "metrics.json"
        if not p.is_file():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        out = {s: d["rq2"][s] for s in SCORERS if s in d.get("rq2", {})}
        calib = d.get("rejection", {}).get("fusion", {}).get("calib", {})
        out["_calib"] = calib
        out["_data"] = d.get("data", {})
        out["_source"] = root.name
        return out
    return None


def mean_std(vals: list[float]) -> tuple[float, float]:
    n = len(vals)
    if n == 0:
        return float("nan"), float("nan")
    m = sum(vals) / n
    if n == 1:
        return m, 0.0
    var = sum((v - m) ** 2 for v in vals) / (n - 1)
    return m, math.sqrt(var)


def fmt(m: float, s: float) -> str:
    return f"{m:.4f} ± {s:.4f}"


def model_label(tag: str) -> str:
    return tag or "s"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="汇总开放集实验结果")
    ap.add_argument("--out", default=str(BASE / "research_out" / "summary_open_set_figshare.md"))
    args = ap.parse_args(argv)

    runs: list[tuple[str, int, str, str]] = []
    for d in sorted(RUNS.glob("*")):
        m = RUN_RE.match(d.name)
        if m and d.is_dir():
            runs.append((m.group(1), int(m.group(2)), m.group(3) or "", d.name))
    if not runs:
        print("[错误] 未找到 run 目录")
        return 2

    closed, evald = {}, {}
    skipped: list[str] = []
    for split, seed, tag, name in runs:
        if is_running(RUNS / name) or "partial" in name:
            skipped.append(name)
            continue
        b = read_best(RUNS / name)
        if not b or b["epochs_run"] < 5:      # 残缺 run（如 partial/中断）整体排除
            skipped.append(name)
            continue
        closed[name] = (split, seed, tag, b)
        e = read_eval(name)
        if e:
            evald[name] = (split, seed, tag, e)

    groups = sorted({(s, t) for s, _, t, _ in closed.values()})

    lines: list[str] = []
    lines.append("# figshare 开放集实验结果（自动汇总）\n")
    lines.append(f"- 发现 run：{len(closed)} 个；有评估结果：{len(evald)} 个")
    if skipped:
        lines.append(f"- 跳过（仍在训练，结果不稳定）：{', '.join(skipped)}")
    lines.append(f"- 划分 × 模型：{', '.join(f'{s}/{model_label(t)}' for s, t in groups)}\n")

    lines.append("## 1. 闭集性能（best.pt 所在 epoch）\n")
    lines.append("| run | 划分 | 模型 | seed | best epoch | 实际 epoch | P | R | mAP@0.5 | mAP@0.5:0.95 |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for name, (split, seed, tag, b) in sorted(closed.items()):
        lines.append(
            f"| {name} | {split} | {model_label(tag)} | {seed} | {b['best_epoch']} | "
            f"{b['epochs_run']} | {b['P']:.4f} | {b['R']:.4f} | "
            f"{b['mAP50']:.4f} | {b['mAP5095']:.4f} |"
        )

    lines.append("\n## 2. 闭集 mean ± std（按 划分 × 模型 聚合种子）\n")
    lines.append("| 划分 | 模型 | n | P | R | mAP@0.5 | mAP@0.5:0.95 |")
    lines.append("|---|---|---|---|---|---|---|")
    for split, tag in groups:
        group = [b for (s, _, t, b) in closed.values() if s == split and t == tag]
        cells = [fmt(*mean_std([g[key] for g in group]))
                 for key in ("P", "R", "mAP50", "mAP5095")]
        lines.append(f"| {split} | {model_label(tag)} | {len(group)} | " + " | ".join(cells) + " |")

    if evald:
        lines.append("\n## 3. 开放集 AUROC（逐 run）\n")
        lines.append("| run | 划分 | 模型 | seed | " + " | ".join(SCORERS) + " |")
        lines.append("|---|---|---|---|" + "---|" * len(SCORERS))
        for name, (split, seed, tag, e) in sorted(evald.items()):
            cells = [f"{e[s]['auroc']:.4f}" if s in e else "-" for s in SCORERS]
            lines.append(f"| {name} | {split} | {model_label(tag)} | {seed} | "
                         + " | ".join(cells) + " |")

        lines.append("\n## 4. AUROC mean ± std（按 划分 × 模型 聚合种子）\n")
        lines.append("| 划分 | 模型 | n | " + " | ".join(SCORERS) + " |")
        lines.append("|---|---|---|" + "---|" * len(SCORERS))
        ev_groups = sorted({(s, t) for s, _, t, _ in evald.values()})
        for split, tag in ev_groups:
            group = [e for (s, _, t, e) in evald.values() if s == split and t == tag]
            cells = []
            for sc in SCORERS:
                vals = [g[sc]["auroc"] for g in group if sc in g]
                cells.append(fmt(*mean_std(vals)) if vals else "-")
            lines.append(f"| {split} | {model_label(tag)} | {len(group)} | "
                         + " | ".join(cells) + " |")

        lines.append("\n## 5. FPR@95TPR（fusion）\n")
        lines.append("| run | 划分 | 模型 | seed | FPR@95TPR | AUPR |")
        lines.append("|---|---|---|---|---|---|")
        for name, (split, seed, tag, e) in sorted(evald.items()):
            if "fusion" in e:
                f = e["fusion"]
                lines.append(f"| {name} | {split} | {model_label(tag)} | {seed} | "
                             f"{f['fpr_at_95tpr']:.4f} | {f['auprc']:.4f} |")

        lines.append("\n## 6. calib τ 决策工作点（fusion，C_mis:C_ref=10:1）\n")
        lines.append("| run | 划分 | 模型 | seed | 未知召回 | 误诊率 | 已知误拒率 |")
        lines.append("|---|---|---|---|---|---|---|")
        for name, (split, seed, tag, e) in sorted(evald.items()):
            c = e.get("_calib") or {}
            if c:
                lines.append(
                    f"| {name} | {split} | {model_label(tag)} | {seed} | "
                    f"{c.get('unknown_recall', float('nan')):.4f} | "
                    f"{c.get('misdiagnosis_rate', float('nan')):.4f} | "
                    f"{c.get('known_false_rejection_rate', float('nan')):.4f} |"
                )

    text = "\n".join(lines) + "\n"
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(text)
    print(f"[输出] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

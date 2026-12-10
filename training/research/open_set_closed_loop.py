"""拒识闭环仿真：把开放集分数接到“是否施药”的决策链上。

论文标题里的 “reduce pesticide misapplication risk” 不能只靠 AUROC 支撑，
必须回答：加了拒识之后，每千帧少喷了多少次错药、多打扰了多少次人工。
本模块复用 ``open_set_eval.py`` 的 ``scores.csv`` 与 ``src/agent/decision.py``
的规则口径（连续 2 轮检出、conf≥0.5、30 分钟冷却、雨天/大风联锁这里不模拟
天气，只保留与检测相关的部分），对同一批图做离线回放。

策略：
- ``closed_set``：不拒识，检测到就打（现状基线）；
- ``reject_hold``：score > tau 直接不作业并告警；
- ``reject_review``：转人工，专家确认为已知后按原规则作业；
- ``oracle``：只对已知帧作业，作为“完美拒识”的上界。

注意（论文必须写进 limitations）：
1. 回放单位是“已检出的图”，不是真实视频流；帧间相关性、运动模糊未建模。
2. ``scores.csv`` 的 known 行都是 TP，因此已知帧上的施药默认正确；检测器
   在已知图上的误报不在本文件里，需另用 error_analysis 统计。
3. 未知帧一旦被接受，任何化学作业都记为“错喷”，这是保守口径。

用法::

    python training/research/open_set_closed_loop.py \
        --scores research_out/eval/S1_s42/scores.csv \
        --scorer fusion --tau 0.741169 \
        --cost-matrix training/research/cost_matrix.example.json \
        --out research_out/closed_loop/S1_s42
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from risk_model import (BoxRecord, CostModel, load_cost_matrix, load_scores,
                        select_threshold_crc, write_csv, write_json)


@dataclass
class Frame:
    image: str
    boxes: list[BoxRecord]

    @property
    def is_unknown(self) -> bool:
        return any(b.is_unknown for b in self.boxes)

    def max_score(self, scorer: str) -> float | None:
        values = [b.score(scorer) for b in self.boxes if b.score(scorer) is not None]
        return max(values) if values else None

    def top_box(self, conf_thr: float) -> BoxRecord | None:
        pool = [b for b in self.boxes if b.conf >= conf_thr]
        return max(pool, key=lambda b: b.conf) if pool else None


def build_frames(records: Sequence[BoxRecord]) -> list[Frame]:
    """按图片首次出现顺序组帧，保证多次运行结果一致。"""
    order: list[str] = []
    buckets: dict[str, list[BoxRecord]] = {}
    for r in records:
        if r.image not in buckets:
            buckets[r.image] = []
            order.append(r.image)
        buckets[r.image].append(r)
    return [Frame(image=name, boxes=buckets[name]) for name in order]


@dataclass
class PolicyConfig:
    policy: str = "closed_set"
    tau: float = float("inf")
    scorer: str = "fusion"
    conf_thr: float = 0.5
    consecutive: int = 2
    interval_sec: float = 5.0
    cooldown_min: float = 30.0
    review_sec: float = 120.0
    review_accuracy: float = 1.0
    seed: int = 42


def run_policy(frames: Sequence[Frame], cfg: PolicyConfig, model: CostModel) -> dict:
    import random

    rng = random.Random(cfg.seed)
    cooldown_frames = max(1, int(round(cfg.cooldown_min * 60.0 / max(1e-6, cfg.interval_sec))))

    hits: dict[str, int] = {}
    last_spray = -10**9
    sprays: list[dict] = []
    referrals = 0
    known_referrals = 0
    review_cost = 0.0
    review_seconds = 0.0
    false_hold_known = 0
    suppressed = 0
    accepted_unknown = 0

    for index, frame in enumerate(frames):
        top = frame.top_box(cfg.conf_thr)
        if top is None:
            hits.clear()
            continue

        # 完美拒识上界：已知帧照常，未知帧一律不作业
        if cfg.policy == "oracle" and frame.is_unknown:
            referrals += 1
            hits.clear()
            continue

        score = frame.max_score(cfg.scorer)
        rejected = (cfg.policy in {"reject_hold", "reject_review"}
                    and score is not None and score > cfg.tau)
        if rejected:
            referrals += 1
            known_referrals += int(not frame.is_unknown)
            review_seconds += cfg.review_sec
            if cfg.policy == "reject_hold":
                hits.clear()
                continue
            # 转人工：未知 -> 专家确认为未知，继续不作业；已知 -> 以 review_accuracy
            # 的概率确认检测结论，再走原规则。复核时延未建模，只计工作量与成本。
            review_cost += model.review_cost
            if frame.is_unknown:
                hits.clear()
                continue
            if rng.random() > cfg.review_accuracy:
                false_hold_known += 1
                hits.clear()
                continue

        cls = top.pred_class
        if cls == "Healthy":
            hits.clear()
            continue

        hits[cls] = hits.get(cls, 0) + 1
        if hits[cls] < max(1, cfg.consecutive):
            continue
        if index - last_spray < cooldown_frames:
            suppressed += 1
            hits.clear()
            continue

        if frame.is_unknown:
            wrong = True
            accepted_unknown += 1
        else:
            # known 行是 TP，预测类即真值类；动作一致则视为正确施药
            wrong = model.action(cls) != model.action(top.pred_class)
        sprays.append({
            "frame": index,
            "image": frame.image,
            "pred_class": cls,
            "action": model.action(cls),
            "cost": model.cost(cls) if wrong else 0.0,
            "wrong": bool(wrong),
            "frame_unknown": bool(frame.is_unknown),
        })
        hits.clear()
        last_spray = index

    wrong_sprays = sum(1 for s in sprays if s["wrong"])
    correct_sprays = len(sprays) - wrong_sprays
    wrong_cost = sum(s["cost"] for s in sprays if s["wrong"])
    expected_cost = wrong_cost + review_cost
    n_unknown_frames = sum(1 for f in frames if f.is_unknown)
    n_known_frames = len(frames) - n_unknown_frames

    return {
        "policy": cfg.policy,
        "tau": round(float(cfg.tau), 6),
        "frames": len(frames),
        "known_frames": n_known_frames,
        "unknown_frames": n_unknown_frames,
        "sprays": len(sprays),
        "wrong_sprays": wrong_sprays,
        "correct_sprays": correct_sprays,
        "referrals": referrals,
        "known_referrals": known_referrals,
        "accepted_unknown_frames": accepted_unknown,
        "false_hold_known": false_hold_known,
        "cooldown_suppressed": suppressed,
        "review_cost": round(review_cost, 4),
        "review_minutes": round(review_seconds / 60.0, 2),
        "wrong_spray_cost": round(wrong_cost, 4),
        "expected_cost": round(expected_cost, 4),
        "wrong_sprays_per_1000_frames": round(wrong_sprays / max(1, len(frames)) * 1000, 2),
        "wrong_sprays_per_1000_unknown": (round(wrong_sprays / n_unknown_frames * 1000, 2)
                                          if n_unknown_frames else None),
        "spray_rate_known": round(correct_sprays / n_known_frames, 4) if n_known_frames else None,
        "spray_log": sprays,
    }


def summarize(rows: Sequence[dict]) -> str:
    lines = [
        "# 拒识闭环仿真",
        "",
        "| 策略 | 帧数 | 施药 | 错喷 | 正确施药 | 转人工 | 错喷/千帧 | 每千未知帧错喷 | 期望代价 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['policy']} | {row['frames']} | {row['sprays']} | "
            f"{row['wrong_sprays']} | {row['correct_sprays']} | {row['referrals']} | "
            f"{row['wrong_sprays_per_1000_frames']} | "
            f"{row['wrong_sprays_per_1000_unknown'] if row['wrong_sprays_per_1000_unknown'] is not None else '-'} | "
            f"{row['expected_cost']} |"
        )
    base = next((r for r in rows if r["policy"] == "closed_set"), None)
    if base and base["wrong_sprays"] > 0:
        lines += ["", "## 相对闭集基线的错喷下降", ""]
        for row in rows:
            if row["policy"] == "closed_set":
                continue
            drop = 1.0 - row["wrong_sprays"] / base["wrong_sprays"]
            lines.append(f"- {row['policy']}：{drop:.1%}")
    lines += [
        "",
        "## 口径",
        "",
        "- 帧 = `scores.csv` 中的一张已检出图片，默认重复 3 轮以模拟短视频片段；"
        "连续检出口径与 `src/agent/decision.py` 一致（默认 2 轮、conf≥0.5、30 分钟冷却）。",
        "- 未知帧被接受后任何化学作业都记为错喷；known 行是 TP，已知帧默认施药正确。",
        "- 人工复核成本按 `review_cost` 计入，复核准确率由 `--review-accuracy` 控制。",
        "",
    ]
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="开放集拒识的闭环施药仿真")
    parser.add_argument("--scores", required=True)
    parser.add_argument("--scorer", default="fusion",
                        choices=["msp", "entropy", "energy", "mahalanobis", "proto", "fusion"])
    parser.add_argument("--tau", type=float, default=None,
                        help="拒识阈值；缺省时用风险模型在 eval 上选（仅调试）")
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--delta", type=float, default=0.05)
    parser.add_argument("--cost-matrix", default="")
    parser.add_argument("--policies", default="closed_set,reject_hold,reject_review,oracle")
    parser.add_argument("--conf", type=float, default=0.5)
    parser.add_argument("--consecutive", type=int, default=2)
    parser.add_argument("--repeat-frames", type=int, default=3,
                        help="每张图重复的决策轮数，用于模拟短视频片段；"
                             "scores.csv 是抽样图，不重复则连续命中规则几乎不触发")
    parser.add_argument("--interval-sec", type=float, default=5.0)
    parser.add_argument("--cooldown-min", type=float, default=30.0)
    parser.add_argument("--review-sec", type=float, default=120.0)
    parser.add_argument("--review-accuracy", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    records = load_scores(args.scores, scorer=args.scorer)
    frames = build_frames(records)
    if not frames:
        print("[错误] 没有可用帧", file=sys.stderr)
        return 2
    repeat = max(1, int(args.repeat_frames))
    if repeat > 1:
        frames = [frame for frame in frames for _ in range(repeat)]
    model: CostModel = load_cost_matrix(args.cost_matrix or None)

    tau = args.tau
    if tau is None:
        selection = select_threshold_crc(records, args.scorer, model,
                                         args.alpha, args.delta)
        tau = float(selection["tau"])
        print(f"[提示] 未指定 --tau，使用 eval 选出的 {tau:.6f}"
              "（in-sample，仅供调试）", file=sys.stderr)

    policies = [p.strip() for p in str(args.policies).split(",") if p.strip()]
    rows: list[dict] = []
    for policy in policies:
        cfg = PolicyConfig(policy=policy, tau=float(tau), scorer=args.scorer,
                           conf_thr=args.conf, consecutive=args.consecutive,
                           interval_sec=args.interval_sec, cooldown_min=args.cooldown_min,
                           review_sec=args.review_sec, review_accuracy=args.review_accuracy,
                           seed=args.seed)
        rows.append(run_policy(frames, cfg, model))

    out_dir = Path(args.out) if args.out else Path(args.scores).parent / "closed_loop"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_rows = [{k: v for k, v in row.items() if k != "spray_log"} for row in rows]
    write_json(out_dir / "closed_loop.json", {
        "input": str(Path(args.scores)),
        "scorer": args.scorer,
        "tau": tau,
        "policies": summary_rows,
    })
    write_csv(out_dir / "closed_loop.csv", summary_rows)
    for row in rows:
        write_csv(out_dir / f"spray_log_{row['policy']}.csv", row["spray_log"])
    (out_dir / "closed_loop.md").write_text(summarize(rows), encoding="utf-8")

    base = next((r for r in rows if r["policy"] == "closed_set"), None)
    for row in rows:
        print(f"[{row['policy']}] sprays={row['sprays']} wrong={row['wrong_sprays']} "
              f"referrals={row['referrals']} cost={row['expected_cost']}")
    if base and base["wrong_sprays"]:
        hold = next((r for r in rows if r["policy"] == "reject_hold"), None)
        if hold:
            print(f"[对比] reject_hold 错喷下降 "
                  f"{1 - hold['wrong_sprays'] / base['wrong_sprays']:.1%}")
    print(f"[输出] {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

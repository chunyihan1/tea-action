"""未来风险曲线（时序引擎）：把气象预报滚动成未来 N 天的 R(t) 序列。

与 `suitability.peak_suitability` 的分工：
  - `peak_*` 只压缩成"未来 3 天一个峰值"，用于回答"今天该不该报"；
  - 本模块逐日滚动，产出 R(t) 曲线，回答"风险何时起来、能提前几天预警"。

滚动口径（论文取数必须写清楚）：
  第 t 天的风险取 `[t, t+window)` 内的适宜度峰值——即"从 t 起未来 window 天
  是否具备发病条件"，再与当前视觉证据 V 融合。V 在预测期内保持不变
  （等价于"未处置、症状不自然消退"的保守假设）。
  因此曲线天然带有 1~window-1 天的"前置量"，但这不是模型预测能力，
  只是滑窗效应——真正的提前量必须用历史台账评估（见 backtest.py）。

全部函数纯计算、不联网；气象数据由调用方传入。
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from alert import LEVEL_ORDER, base_level      # noqa: E402
from fusion import fuse                        # noqa: E402
from suitability import daily_suitability, peak_suitability  # noqa: E402

OUT = Path(__file__).resolve().parent / "reports"


def _peak_at(rows: list[dict], i: int, window: int) -> dict:
    """第 i 天起 window 天内的适宜度峰值（不足 window 天时用剩余天数）。"""
    sub = rows[i:i + window]
    dis = max(r["disease_suit"] for r in sub)
    pest = max(r["pest_suit"] for r in sub)
    # 峰值日期：取该窗口内病害/虫害各自最大值的较大者所在日
    best = max(sub, key=lambda r: max(r["disease_suit"], r["pest_suit"]))
    return {
        "disease_peak": round(dis, 4),
        "pest_peak": round(pest, 4),
        "peak_date": best["date"],
        "peak_driver": [],
        "trend": 0.0,          # 趋势只在整体序列上算一次，见 peak_suitability
    }


def risk_series(rows: list[dict], visual: dict, window: int = 3,
                days: int | None = None) -> list[dict]:
    """逐日滚动生成 R(t) 序列。rows 为 `daily_suitability` 的输出。"""
    if days is not None:
        rows = rows[:days]
    out = []
    for i, row in enumerate(rows):
        peak = _peak_at(rows, i, window)
        fused = fuse(visual, peak)
        out.append({
            "date": row["date"],
            "lead_days": i,
            "suitability": fused["suitability"],
            "risk": fused["risk"],
            "level": base_level(fused["risk"]),
            "mode": fused["mode"],
            "kind": fused["kind"],
            "r_confirm": fused["r_confirm"],
            "r_floor": fused["r_floor"],
            "r_prevent": fused["r_prevent"],
            "peak_date": peak["peak_date"],
        })
    return out


def first_crossing(series: list[dict], level: str = "橙色") -> dict | None:
    """首次达到指定等级（含更高等级）的那一天。level 为 蓝/黄/橙/红。"""
    if level not in LEVEL_ORDER:
        raise ValueError(f"未知等级 {level}，可选：{LEVEL_ORDER}")
    target = LEVEL_ORDER.index(level)
    for row in series:
        if LEVEL_ORDER.index(row["level"]) >= target:
            return {"date": row["date"], "lead_days": row["lead_days"],
                    "level": row["level"], "risk": row["risk"]}
    return None


def summarize(series: list[dict]) -> dict:
    """曲线摘要：峰值、首个橙/红预警日、等级变化点。"""
    if not series:
        return {"peak": None, "first_orange": None, "first_red": None, "transitions": []}
    peak = max(series, key=lambda r: r["risk"])
    transitions = [r for i, r in enumerate(series)
                   if i > 0 and r["level"] != series[i - 1]["level"]]
    return {
        "peak": {"date": peak["date"], "risk": peak["risk"], "level": peak["level"]},
        "first_orange": first_crossing(series, "橙色"),
        "first_red": first_crossing(series, "红色"),
        "transitions": transitions,
    }


def visual_from_v(v: float, driver: str | None = None, n_images: int | None = None) -> dict:
    """构造视觉层输入。n_images 默认按"是否有目视证据"推断：V>0 视为有图。"""
    if n_images is None:
        n_images = 1 if v > 0 else 0
    return {"visual_risk": float(v), "dominant_driver": driver,
            "n_images": n_images, "reject_ratio": 0.0, "median_msp": 0.8}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="未来 N 天风险曲线 R(t)")
    ap.add_argument("--plot", default="P02")
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--window", type=int, default=3, help="适宜度滚动峰值窗口（默认 3）")
    ap.add_argument("--visual-risk", type=float, default=0.0, help="视觉风险 V（默认 0=无图）")
    ap.add_argument("--driver", default=None, help="主导驱动源（如 anthracnose / red_spider）")
    ap.add_argument("--images", default=None, help="逗号分隔图片，给了就跑真实检测覆盖 V")
    ap.add_argument("--limit", type=int, default=5)
    args = ap.parse_args(argv)

    from config import PLOTS
    from weather import fetch_forecast

    if args.plot not in PLOTS:
        raise SystemExit(f"未知地块 {args.plot}，可选：{list(PLOTS)}")
    plot = PLOTS[args.plot]

    visual = visual_from_v(args.visual_risk, args.driver or None)
    if args.images:
        from visual_risk import plot_visual_risk
        from pipeline import collect_images
        visual = plot_visual_risk(collect_images(args.images, args.limit))

    forecast = fetch_forecast(plot["lat"], plot["lon"], days=args.days)
    rows = daily_suitability(forecast)
    series = risk_series(rows, visual, window=args.window, days=args.days)
    info = summarize(series)

    print(f"[{args.plot}] {plot['name']}  气象来源={forecast['source']}  "
          f"V={visual['visual_risk']:.2f} mode={'confirm' if visual['n_images'] > 0 else 'prevent'}")
    print(f"{'日期':<12}{'S':>6}{'R':>7}   等级    峰值日")
    for r in series:
        print(f"{r['date']:<12}{r['suitability']:>6.2f}{r['risk']:>7.3f}   {r['level']:<4}  {r['peak_date']}")

    if info["first_orange"]:
        print(f"\n首个橙警：{info['first_orange']['date']}（提前 {info['first_orange']['lead_days']} 天）")
    else:
        print("\n未来窗口内无橙警及以上")
    if info["first_red"]:
        print(f"首个红警：{info['first_red']['date']}（提前 {info['first_red']['lead_days']} 天）")
    print(f"峰值：{info['peak']['date']} R={info['peak']['risk']:.3f} ({info['peak']['level']})")

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"horizon_{args.plot}_{date.today().isoformat()}.json"
    path.write_text(json.dumps({
        "plot": args.plot, "weather_source": forecast["source"],
        "window": args.window, "visual": visual,
        "series": series, "summary": info,
        "note": "滑窗峰值自带 1~window-1 天前置量，非预测能力；真实提前量见 backtest.py",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[输出] {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

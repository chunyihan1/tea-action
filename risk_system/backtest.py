"""历史回溯评估：把"提前量/命中率/空报率"从口号变成可复现的数字。

流程：
  1. 取历史观测（Open-Meteo archive）→ 逐日适宜度 → 滚动 R(t)（与 horizon.py 同口径）；
  2. 读发病台账 CSV（人工记录的真实事件日）；
  3. 对每个事件日 e，检查 [e-lead_max, e] 内是否出现过 ≥ 阈值的预警：
       - 出现 → 命中，提前量 = e - 首次预警日
       - 未出现 → 漏报
  4. 非事件窗口的预警日记为空报，给出 FAR 与"每周预警天数"。

诚实性声明（论文必须写）：
  - 这里是 **nowcast 回溯**：用当日实测气象算 R，不含天气预报误差；
    因此得到的提前量是"气象条件先成熟、症状后显现"的自然间隔，不是预报模型的功劳；
  - 台账粒度是"日"，不含空间信息，单点评估不能推广到整片茶园；
  - 无台账时本脚本只生成模板，不伪造事件。

台账 CSV 格式（UTF-8，逗号分隔，列名不区分大小写）：
    date,event,severity,note
    2026-07-03,1,3,褐斑连片
    2026-07-04,0,,
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from horizon import risk_series, visual_from_v      # noqa: E402
from suitability import daily_suitability           # noqa: E402

OUT = Path(__file__).resolve().parent / "reports"
TRUE_TOKENS = {"1", "true", "yes", "y", "是", "有", "发生"}


def load_ledger(path: Path, plot_id: str | None = None) -> list[dict]:
    """读取台账，返回 [{date, event, severity, note}]；event=1 表示当日确证发病。"""
    rows = []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        for rec in csv.DictReader(f):
            low = {str(k).strip().lower(): (v or "").strip() for k, v in rec.items()}
            day = low.get("date") or low.get("日期")
            if not day:
                continue
            tag = low.get("plot") or low.get("地块") or ""
            if plot_id and tag and tag != plot_id:
                continue
            raw = (low.get("event") or low.get("事件") or low.get("occurred") or "").lower()
            sev_raw = low.get("severity") or low.get("严重度") or ""
            try:
                severity = float(sev_raw) if sev_raw else 0.0
            except ValueError:
                severity = 0.0
            event = 1 if (raw in TRUE_TOKENS or severity > 0) else 0
            rows.append({"date": day, "event": event, "severity": severity,
                         "note": low.get("note") or low.get("备注") or ""})
    rows.sort(key=lambda r: r["date"])
    return rows


def evaluate(series: list[dict], ledger: list[dict], threshold: str = "橙色",
             lead_max: int = 7) -> dict:
    """对齐台账，算命中率 / 提前量 / 空报率。"""
    from alert import LEVEL_ORDER
    target = LEVEL_ORDER.index(threshold)
    by_date = {r["date"]: r for r in series}
    warn_days = [r["date"] for r in series if LEVEL_ORDER.index(r["level"]) >= target]
    warn_set = set(warn_days)

    events = [r["date"] for r in ledger if r["event"] == 1]
    hits, leads, misses, matched_warn = [], [], [], set()
    for e in events:
        e_d = date.fromisoformat(e)
        lo = (e_d - timedelta(days=lead_max)).isoformat()
        window = [d for d in warn_days if lo <= d <= e]
        if window:
            first = min(window)
            hits.append(e)
            leads.append((e_d - date.fromisoformat(first)).days)
            matched_warn.update(window)
        else:
            misses.append(e)

    far_days = sorted(warn_set - matched_warn)
    return {
        "threshold": threshold,
        "lead_max": lead_max,
        "n_days": len(series),
        "n_events": len(events),
        "hits": len(hits),
        "misses": misses,
        "pod": round(len(hits) / len(events), 4) if events else None,
        "leads": leads,
        "lead_mean": round(sum(leads) / len(leads), 2) if leads else None,
        "lead_median": sorted(leads)[len(leads) // 2] if leads else None,
        "n_warn_days": len(warn_days),
        "warn_day_ratio": round(len(warn_days) / len(series), 4) if series else None,
        "false_alarm_days": far_days,
        "far": round(len(far_days) / len(warn_days), 4) if warn_days else None,
        "event_series": [{"date": e, "risk": by_date[e]["risk"] if e in by_date else None}
                         for e in events],
    }


def write_template(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_file():
        path.write_text(
            "date,event,severity,note\n"
            f"{date.today().isoformat()},0,,在此记录：event=1 表示当日确证发病/虫害\n",
            encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="历史回溯：命中率 / 提前量 / 空报率")
    ap.add_argument("--plot", default="P02")
    ap.add_argument("--ledger", default=None, help="台账 CSV 路径；缺省则只生成模板")
    ap.add_argument("--days", type=int, default=90, help="回溯天数（默认 90）")
    ap.add_argument("--window", type=int, default=3)
    ap.add_argument("--threshold", default="橙色", choices=["黄色", "橙色", "红色"])
    ap.add_argument("--lead-max", type=int, default=7, help="允许的最大提前量（天）")
    ap.add_argument("--visual-risk", type=float, default=0.0)
    ap.add_argument("--driver", default=None)
    args = ap.parse_args(argv)

    from config import PLOTS
    from weather import WeatherError, fetch_history

    if args.plot not in PLOTS:
        raise SystemExit(f"未知地块 {args.plot}，可选：{list(PLOTS)}")
    plot = PLOTS[args.plot]

    ledger_path = Path(args.ledger) if args.ledger else OUT / f"ledger_{args.plot}.csv"
    if not ledger_path.is_file():
        if args.ledger is not None:
            print(f"[错误] 台账不存在：{ledger_path}")
            return 1
        tpl = write_template(ledger_path)
        print(f"[提示] 台账不存在，已生成模板：{tpl}")
        print("       按模板填入真实事件日后重跑本脚本；无台账不做评估（不伪造数据）。")
        return 0

    ledger = load_ledger(ledger_path, args.plot)
    if not ledger:
        print(f"[提示] 台账 {ledger_path} 无有效行（需 date,event 两列）。")
        return 0
    if not any(r["event"] == 1 for r in ledger):
        print(f"[提示] 台账 {ledger_path} 里没有任何 event=1 的事件日，无法计算命中率与提前量。")
        return 0

    try:
        hist = fetch_history(plot["lat"], plot["lon"], past_days=args.days)
    except WeatherError as exc:
        print(f"[错误] 历史气象不可用：{exc}")
        return 1

    rows = daily_suitability(hist)
    visual = visual_from_v(args.visual_risk, args.driver)
    series = risk_series(rows, visual, window=args.window)
    res = evaluate(series, ledger, threshold=args.threshold, lead_max=args.lead_max)

    print(f"[{args.plot}] 回溯 {len(series)} 天（{series[0]['date']} ~ {series[-1]['date']}）  "
          f"气象来源={hist['source']}  阈值={args.threshold}")
    print(f"事件 {res['n_events']} 个，命中 {res['hits']}，漏报 {len(res['misses'])}，"
          f"POD={res['pod']}")
    if res["leads"]:
        print(f"提前量：均值 {res['lead_mean']} 天，中位 {res['lead_median']} 天，分布 {res['leads']}")
    print(f"预警日 {res['n_warn_days']}/{res['n_days']}（{res['warn_day_ratio']:.1%}），"
          f"空报日 {len(res['false_alarm_days'])}，FAR={res['far']}")
    if res["misses"]:
        print(f"漏报日：{res['misses']}")

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"backtest_{args.plot}_{date.today().isoformat()}.json"
    path.write_text(json.dumps({
        "plot": args.plot, "weather_source": hist["source"],
        "ledger": str(ledger_path), "window": args.window, "visual": visual,
        "metrics": res,
        "caveat": "nowcast 回溯（用实测气象），不含预报误差；台账为日粒度，不含空间信息",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[输出] {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

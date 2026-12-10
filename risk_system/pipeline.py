"""端到端流水线：地块气象 → 适宜度 → 视觉检测 → 融合 → 预警 → 处置。

用法::

    # 用示例地块 + 数据集样图
    python risk_system/pipeline.py --plot P02 --images training/datasets/figshare/images/test --limit 5

    # 指定具体图片与输出目录
    python risk_system/pipeline.py --plot P02 --images a.jpg,b.jpg --out risk_system/reports

产出：<out>/<plot>_<日期>.md 与同名 .json（全部中间量，便于复核与论文取数）。
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from alert import classify                              # noqa: E402
from decision import decide                             # noqa: E402
from fusion import fuse                                 # noqa: E402
from horizon import risk_series, summarize as summarize_horizon  # noqa: E402
from suitability import daily_suitability, peak_suitability  # noqa: E402
from visual_risk import plot_visual_risk                # noqa: E402
from weather import WeatherError, fetch_forecast, fetch_history  # noqa: E402


def collect_images(spec: str, limit: int = 5) -> list[Path]:
    """支持目录 / 逗号分隔的文件列表。"""
    parts = [p.strip() for p in spec.split(",") if p.strip()]
    files: list[Path] = []
    for part in parts:
        p = Path(part)
        if p.is_dir():
            exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
            files.extend(sorted(f for f in p.iterdir() if f.suffix.lower() in exts))
        elif p.is_file():
            files.append(p)
    if limit and len(files) > limit:
        files = files[:limit]
    return files


def run(plot_id: str, images: list[Path], device: str = "cpu",
        days: int = 7, with_history: bool = True) -> dict:
    """执行一次完整分析，返回结构化结果（不落盘）。"""
    from config import PLOTS

    if plot_id not in PLOTS:
        raise KeyError(f"未知地块 {plot_id}，可选：{list(PLOTS)}")
    plot = PLOTS[plot_id]
    now = datetime.now()

    wx_error = None
    try:
        forecast = fetch_forecast(plot["lat"], plot["lon"], days=days)
    except WeatherError as exc:
        raise SystemExit(f"[错误] 气象数据不可用：{exc}") from exc

    rows = daily_suitability(forecast)
    peak = peak_suitability(rows, window=3)

    history = None
    if with_history:
        try:
            history = fetch_history(plot["lat"], plot["lon"], past_days=7)
        except WeatherError:
            history = None

    visual = plot_visual_risk(images, device=device) if images else {
        "images": [], "n_images": 0, "visual_risk": 0.0,
        "dominant_driver": None, "reject_ratio": 0.0, "median_msp": 0.0,
    }
    fused = fuse(visual, peak)
    alert = classify(fused)
    action = decide(alert, visual)
    # 风险曲线：把预报逐日滚动成 R(t)，回答"风险何时起来、能提前几天"
    series = risk_series(rows, visual, window=3, days=days)
    horizon_info = {"series": series, "summary": summarize_horizon(series)}

    return {
        "generated_at": now.isoformat(timespec="seconds"),
        "plot": {"id": plot_id, **plot},
        "weather": {
            "source": forecast["source"],
            "daily": rows,
            "peak": peak,
            "history_days": len(history["daily"]["time"]) if history else 0,
        },
        "visual": visual,
        "fusion": fused,
        "horizon": horizon_info,
        "alert": alert,
        "decision": action,
        "limits": [
            "地块经纬度为茶叶主产区示例点，正式使用须替换为真实地块坐标",
            "检测模型为 figshare 6 类 known 模型（S1_s42），不含 Leaf rust 与 disease 泛化类",
            "拒识判据用 top1 置信度均值（MSP 简化代理），论文结论应改用融合打分器",
            "适宜度阈值为文献通用区间，未做本地区标定，结论应附敏感性分析",
        ],
        "wx_error": wx_error,
    }


def to_markdown(r: dict) -> str:
    p = r["plot"]
    lines = [
        f"# 茶园风险预警报告 · {p['id']} {p['name']}",
        "",
        f"- 生成时间：{r['generated_at']}",
        f"- 坐标：{p['lat']:.3f}N, {p['lon']:.3f}E（海拔 {p['elevation_m']} m，{p['tea_variety']}，{p['area_mu']} 亩）",
        f"- 气象来源：`{r['weather']['source']}`（Open-Meteo，预报 {len(r['weather']['daily'])} 天）",
        "",
        "## 1. 预警结论",
        "",
        f"| 预警等级 | 风险分 | 模式 | 处置动作 | SLA |",
        f"|---|---|---|---|---|",
        f"| **{r['alert']['level']}（{r['alert']['urgency']}）** | {r['alert']['risk']:.3f} | "
        f"{'有症状融合' if r['fusion']['mode'] == 'confirm' else '纯气象预防'} | "
        f"{ {'direct': '自动出结论', 'review': '人工复核', 'expert': '转植保专家'}[r['decision']['action']] } | "
        f"{r['decision']['sla_hours']} h |",
        "",
        "**判定依据：**",
    ]
    for why in r["alert"]["reasons"] + r["decision"]["reasons"]:
        lines.append(f"- {why}")

    lines += ["", "## 2. 融合分解", "",
              "| 项 | 值 |", "|---|---|",
              f"| 视觉风险 V | {r['fusion']['visual_risk']:.3f} |",
              f"| 气象适宜度 S | {r['fusion']['suitability']:.3f} |",
              f"| 主导驱动源 | {r['fusion']['driver'] or '无'} |",
              f"| R_confirm = V^{r['fusion']['weights']['visual']} · S^{r['fusion']['weights']['weather']} | {r['fusion']['r_confirm']:.3f} |",
              f"| R_prevent = S × {r['fusion']['weights']['prevent']} | {r['fusion']['r_prevent']:.3f} |",
              f"| R_floor = V × {r['fusion']['weights']['floor']} | {r['fusion']['r_floor']:.3f} |",
              f"| 最终 R | **{r['fusion']['risk']:.3f}** |",
              f"| 气象趋势（后半-前半） | {r['fusion']['trend']:+.3f} |",
              ""]

    lines += ["## 3. 未来气象与适宜度", "",
              "| 日期 | 均温 ℃ | 均湿 % | 高湿时长 h | 降雨 mm | 病害适宜度 | 虫害适宜度 |",
              "|---|---|---|---|---|---|---|"]
    for row in r["weather"]["daily"]:
        lines.append(f"| {row['date']} | {row['t_mean']} | {row['rh_mean']} | {row['wet_hours']} | "
                     f"{row['precip_sum']} | {row['disease_suit']:.2f} | {row['pest_suit']:.2f} |")
    peak = r["weather"]["peak"]
    lines += ["", f"峰值：{peak['peak_date']}，病害 {peak['disease_peak']:.2f} / 虫害 {peak['pest_peak']:.2f}，"
                  f"主导：{'、'.join(peak['peak_driver']) if peak['peak_driver'] else '无'}", ""]

    lines += ["## 4. 未来风险曲线 R(t)", "",
              "滚动口径：第 t 天取 [t, t+3) 的适宜度峰值与当前视觉证据融合；"
              "V 在预测期内保持不变（未处置假设）。", "",
              "| 日期 | 距今天数 | S | R | 等级 | 适宜度峰值日 |",
              "|---|---|---|---|---|---|"]
    for row in r.get("horizon", {}).get("series", []):
        lines.append(f"| {row['date']} | {row['lead_days']} | {row['suitability']:.2f} | "
                     f"{row['risk']:.3f} | {row['level']} | {row['peak_date']} |")
    hs = r.get("horizon", {}).get("summary", {})
    if hs:
        lines.append("")
        if hs.get("first_orange"):
            fo = hs["first_orange"]
            lines.append(f"- 首个橙警：**{fo['date']}**（提前 {fo['lead_days']} 天，R={fo['risk']:.3f}）")
        else:
            lines.append("- 预测窗口内无橙警及以上")
        if hs.get("first_red"):
            fr = hs["first_red"]
            lines.append(f"- 首个红警：**{fr['date']}**（提前 {fr['lead_days']} 天，R={fr['risk']:.3f}）")
        if hs.get("peak"):
            pk = hs["peak"]
            lines.append(f"- 峰值：{pk['date']} R={pk['risk']:.3f}（{pk['level']}）")
    lines.append("")

    lines += ["## 5. 视觉检测明细", ""]
    if r["visual"]["n_images"] == 0:
        lines.append("_本次未提供图像，仅做气象侧评估。_")
    else:
        lines += ["| 图片 | V | MSP | 拒识 | 主导类别 | 有效框 |", "|---|---|---|---|---|---|"]
        for d in r["visual"]["images"]:
            lines.append(f"| {Path(d['image']).name} | {d['visual_risk']:.3f} | {d['msp']:.3f} | "
                         f"{'是' if d['rejected'] else '否'} | {d['dominant_class'] or '-'} | {d['n_boxes']} |")
        lines.append(f"\n聚合：{r['visual']['n_images']} 张，地块视觉风险 V={r['visual']['visual_risk']:.3f}，"
                     f"拒识比例 {r['visual']['reject_ratio']:.2f}")

    lines += ["", "## 6. 处置建议", "", f"> {r['decision']['text']}", "",
              "## 7. 局限与使用说明", ""]
    for lim in r["limits"]:
        lines.append(f"- {lim}")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="茶园多模态风险预警流水线")
    ap.add_argument("--plot", default="P02", help="地块编号，见 config.PLOTS")
    ap.add_argument("--images", default="", help="图片目录或逗号分隔文件列表；留空则只做气象评估")
    ap.add_argument("--limit", type=int, default=5, help="最多使用多少张图")
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--device", default="cpu", help="cpu 或 0")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "reports"))
    args = ap.parse_args(argv)

    images = collect_images(args.images, args.limit) if args.images else []
    result = run(args.plot, images, device=args.device, days=args.days)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    md_path = out_dir / f"{args.plot}_{stamp}.md"
    json_path = out_dir / f"{args.plot}_{stamp}.json"
    md_path.write_text(to_markdown(result), encoding="utf-8")
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[预警] {args.plot} 等级={result['alert']['level']} R={result['alert']['risk']:.3f} "
          f"动作={result['decision']['action']} V={result['fusion']['visual_risk']:.3f} "
          f"S={result['fusion']['suitability']:.3f}")
    print(f"[输出] {md_path}")
    print(f"[输出] {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

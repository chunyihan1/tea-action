"""生成论文用图（英文标签，避免中文字体缺失）：

  fig1_fusion_heatmap.png   V×S 融合敏感性热图（11×11），叠加四级预警阈值线
  fig2_suitability_trend.png 未来 7 天病害/虫害适宜度与温度湿度趋势

用法：python risk_system/make_figures.py --plot P02
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import PREVENT_FACTOR, SYMPTOM_FLOOR, W_VISUAL, W_WEATHER  # noqa: E402
from horizon import risk_series, visual_from_v  # noqa: E402
from suitability import daily_suitability  # noqa: E402
from weather import fetch_forecast  # noqa: E402

OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(parents=True, exist_ok=True)

W_V, W_S, PREVENT, FLOOR = W_VISUAL, W_WEATHER, PREVENT_FACTOR, SYMPTOM_FLOOR


def fusion_heatmap() -> Path:
    v = np.linspace(0, 1, 11)
    s = np.linspace(0, 1, 11)
    V, S = np.meshgrid(v, s)
    with np.errstate(invalid="ignore"):
        Rc = np.where((V > 0) & (S > 0), (V ** W_V) * (S ** W_S), 0.0)
    # V>0（有图）：confirm 与症状下限取大，气候不宜也不会清零
    R_confirm = np.where(V > 0, np.maximum(Rc, V * FLOOR), 0.0)
    # V=0（无图/全拒识）：只能走纯气象预防通道
    R_prevent = np.where(V > 0, 0.0, S * PREVENT)
    R = np.maximum(R_confirm, R_prevent)

    fig, ax = plt.subplots(figsize=(6.2, 5.0), dpi=200)
    im = ax.imshow(R, origin="lower", extent=[0, 1, 0, 1], cmap="RdYlGn_r", vmin=0, vmax=1, aspect="auto")
    cs = ax.contour(V, S, R, levels=[0.25, 0.45, 0.70], colors="k", linewidths=1.0,
                    linestyles=["--", "-.", ":"])
    ax.clabel(cs, fmt={0.25: "0.25", 0.45: "0.45", 0.70: "0.70"}, fontsize=8)
    ax.set_xlabel("Visual risk V (symptom evidence)")
    ax.set_ylabel("Weather suitability S (occurrence condition)")
    ax.set_title(f"R = max(V^{W_V}·S^{W_S}, {FLOOR}·V) if V>0;  R = {PREVENT}·S if V=0")
    fig.colorbar(im, ax=ax, label="Risk score R")
    path = OUT / "fig1_fusion_heatmap.png"
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def suitability_trend(lat: float, lon: float, title: str) -> Path:
    w = fetch_forecast(lat, lon, days=7)
    rows = daily_suitability(w)
    days = [r["date"][5:] for r in rows]
    dis = [r["disease_suit"] for r in rows]
    pest = [r["pest_suit"] for r in rows]
    t = [r["t_mean"] for r in rows]
    rh = [r["rh_mean"] for r in rows]

    fig, ax1 = plt.subplots(figsize=(7.2, 4.2), dpi=200)
    ax1.plot(days, dis, "-o", color="#c0392b", label="Disease suitability")
    ax1.plot(days, pest, "-s", color="#2471a3", label="Pest suitability")
    ax1.set_ylim(0, 1.05)
    ax1.set_ylabel("Suitability (0-1)")
    ax1.legend(loc="upper left", fontsize=8)
    ax1.grid(alpha=0.3)

    ax2 = ax1.twinx()
    ax2.plot(days, t, "--", color="#7f8c8d", label="Mean temp (C)")
    ax2.plot(days, rh, ":", color="#16a085", label="Mean RH (%)")
    ax2.set_ylim(0, 100)
    ax2.set_ylabel("Temp (C) / RH (%)")
    ax2.legend(loc="upper right", fontsize=8)

    ax1.set_title(title)
    fig.autofmt_xdate(rotation=30)
    path = OUT / "fig2_suitability_trend.png"
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def risk_horizon_curve(lat: float, lon: float, title: str,
                      visual_v: float = 0.0) -> Path:
    """未来 N 天 R(t) 曲线 + 四级阈值线（论文图 3）。"""
    w = fetch_forecast(lat, lon, days=7)
    rows = daily_suitability(w)
    series = risk_series(rows, visual_from_v(visual_v))
    days = [r["date"][5:] for r in series]
    R = [r["risk"] for r in series]
    S = [r["suitability"] for r in series]

    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=200)
    ax.bar(days, S, color="#2471a3", alpha=0.22, label="Suitability S (window peak)")
    ax.plot(days, R, "-o", color="#c0392b", lw=1.8, label="Fused risk R(t)")
    for y, c, ls, name in [(0.70, "#c0392b", ":", "red 0.70"),
                           (0.45, "#e67e22", "-.", "orange 0.45"),
                           (0.25, "#f1c40f", "--", "yellow 0.25")]:
        ax.axhline(y, color=c, ls=ls, lw=1.0)
        ax.text(len(days) - 0.55, y + 0.015, name, color=c, fontsize=7, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Risk / Suitability")
    ax.set_title(f"{title}  (V={visual_v:.2f}, mode={'confirm' if visual_v > 0 else 'prevent'})")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(alpha=0.25)
    fig.autofmt_xdate(rotation=30)
    path = OUT / "fig3_risk_horizon.png"
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def main(argv: list[str] | None = None) -> int:
    from config import PLOTS

    ap = argparse.ArgumentParser()
    ap.add_argument("--plot", default="P02")
    ap.add_argument("--visual-risk", type=float, default=0.0,
                    help="风险曲线用的视觉风险 V（默认 0=无图，走纯气象预防）")
    args = ap.parse_args(argv)
    p = PLOTS[args.plot]

    p1 = fusion_heatmap()
    p2 = suitability_trend(p["lat"], p["lon"], f"Weather suitability, plot {args.plot}")
    p3 = risk_horizon_curve(p["lat"], p["lon"], f"Risk horizon, plot {args.plot}",
                            visual_v=args.visual_risk)
    print(f"[输出] {p1}")
    print(f"[输出] {p2}")
    print(f"[输出] {p3}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

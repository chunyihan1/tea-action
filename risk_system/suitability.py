"""气象适宜度模型：把温湿度/降雨映射为各病虫害的"发生适宜度"（0–1）。

依据（教材/植保手册通用阈值，此处显式写成参数以便替换与引用）：
  茶饼病（Exobasidium vexans）     适宜 15–20 ℃，相对湿度 ≥ 85%，需连续高湿 ≥ 8 h
  炭疽病/云纹叶枯（Colletotrichum） 适宜 22–28 ℃，相对湿度 ≥ 80%
  白斑病/白星病                    适宜 18–24 ℃，相对湿度 ≥ 80%
  叶锈病                           适宜 20–26 ℃，相对湿度 ≥ 80%
  叶螨（红蜘蛛，虫害）              适宜 26–32 ℃ 且偏干燥（RH < 55% 最适）——与病害反向
  茶蚊盲蝽（虫害）                  适宜 20–28 ℃，RH 70–85% 中等湿度

注意：叶螨与病害对湿度的响应**方向相反**，这正是多模态融合的价值点：
单看气象时"干燥高温"会同时压低病害分、抬高虫害分，融合结果与直觉一致。
"""
from __future__ import annotations

from dataclasses import dataclass, field


def trapz(x: float | None, lo_ok: float, lo_opt: float, hi_opt: float, hi_ok: float) -> float:
    """梯形隶属度：x∈[lo_opt, hi_opt] → 1；两侧线性衰减到 0。"""
    if x is None:
        return 0.0
    if lo_opt <= x <= hi_opt:
        return 1.0
    if lo_ok <= x < lo_opt:
        return (x - lo_ok) / (lo_opt - lo_ok) if lo_opt > lo_ok else 0.0
    if hi_opt < x <= hi_ok:
        return (hi_ok - x) / (hi_ok - hi_opt) if hi_ok > hi_opt else 0.0
    return 0.0


def ramp(x: float | None, lo: float, hi: float) -> float:
    """x ≤ lo → 0；x ≥ hi → 1；中间线性。"""
    if x is None:
        return 0.0
    if x <= lo:
        return 0.0
    if x >= hi:
        return 1.0
    return (x - lo) / (hi - lo)


def ramp_down(x: float | None, hi_start: float, lo_end: float) -> float:
    """x ≥ hi_start → 0；x ≤ lo_end → 1；中间线性（用于"越干越适宜"）。"""
    if x is None:
        return 0.0
    if x >= hi_start:
        return 0.0
    if x <= lo_end:
        return 1.0
    return (hi_start - x) / (hi_start - lo_end)


@dataclass
class DriverSpec:
    key: str
    label: str
    kind: str            # disease | pest
    t_ok: tuple[float, float]
    t_opt: tuple[float, float]
    rh_mode: str         # high | low | mid
    rh_params: tuple[float, ...]
    wet_hours_gate: float = 0.0   # 需要连续高湿小时数才给满分（0=不设门槛）
    note: str = ""


DRIVERS: dict[str, DriverSpec] = {
    "blister_blight": DriverSpec("blister_blight", "茶饼病", "disease",
                                 t_ok=(10, 25), t_opt=(15, 20),
                                 rh_mode="high", rh_params=(75, 90), wet_hours_gate=8,
                                 note="低温高湿型，连续高湿≥8h才显著"),
    "anthracnose": DriverSpec("anthracnose", "炭疽病/云纹叶枯", "disease",
                              t_ok=(18, 32), t_opt=(22, 28),
                              rh_mode="high", rh_params=(70, 85)),
    "white_spot": DriverSpec("white_spot", "白斑病/白星病", "disease",
                             t_ok=(13, 28), t_opt=(18, 24),
                             rh_mode="high", rh_params=(70, 85)),
    "leaf_rust": DriverSpec("leaf_rust", "叶锈病", "disease",
                            t_ok=(15, 30), t_opt=(20, 26),
                            rh_mode="high", rh_params=(70, 85)),
    "red_spider": DriverSpec("red_spider", "叶螨（红蜘蛛）", "pest",
                             t_ok=(20, 35), t_opt=(26, 32),
                             rh_mode="low", rh_params=(80, 55),
                             note="干热型，与病害湿度响应相反"),
    "mosquito_bug": DriverSpec("mosquito_bug", "茶蚊盲蝽", "pest",
                               t_ok=(15, 32), t_opt=(20, 28),
                               rh_mode="mid", rh_params=(60, 70, 85, 95)),
}


def _rh_factor(spec: DriverSpec, rh: float | None) -> float:
    if spec.rh_mode == "high":
        lo, hi = spec.rh_params
        return ramp(rh, lo, hi)
    if spec.rh_mode == "low":
        hi_start, lo_end = spec.rh_params
        return ramp_down(rh, hi_start, lo_end)
    # mid：梯形，过高过低都打折
    lo_ok, lo_opt, hi_opt, hi_ok = spec.rh_params
    return trapz(rh, lo_ok, lo_opt, hi_opt, hi_ok)


def score_day(spec: DriverSpec, t_mean: float | None, rh_mean: float | None,
              wet_hours: float | None, precip_sum: float | None) -> dict:
    """单日单驱动适宜度。返回 0–1 与分解，便于解释。"""
    t_s = trapz(t_mean, spec.t_ok[0], spec.t_opt[0], spec.t_opt[1], spec.t_ok[1])
    rh_s = _rh_factor(spec, rh_mean)
    wet_s = 1.0
    if spec.wet_hours_gate > 0:
        wet_s = ramp(wet_hours, spec.wet_hours_gate * 0.5, spec.wet_hours_gate)
    # 降雨只作为高湿的辅证，权重很低，避免"下雨即高分"
    rain_s = ramp(precip_sum, 0.0, 10.0)
    suit = t_s * rh_s * (0.85 * wet_s + 0.15 * rain_s)
    return {
        "suit": round(min(max(suit, 0.0), 1.0), 4),
        "t_factor": round(t_s, 3),
        "rh_factor": round(rh_s, 3),
        "wet_factor": round(wet_s, 3),
        "rain_factor": round(rain_s, 3),
    }


def daily_suitability(weather: dict) -> list[dict]:
    """逐日 × 逐驱动的适宜度矩阵。"""
    d = weather["daily"]
    out = []
    for i, day in enumerate(d["time"]):
        row = {
            "date": day,
            "t_mean": d["t_mean"][i],
            "rh_mean": d["rh_mean"][i],
            "wet_hours": d["wet_hours"][i],
            "precip_sum": d["precip_sum"][i],
            "drivers": {},
        }
        for key, spec in DRIVERS.items():
            row["drivers"][key] = score_day(
                spec, d["t_mean"][i], d["rh_mean"][i], d["wet_hours"][i], d["precip_sum"][i])
        # 分组取最大值：病害看最适宜的病害，虫害同理
        dis = [v["suit"] for k, v in row["drivers"].items() if DRIVERS[k].kind == "disease"]
        pest = [v["suit"] for k, v in row["drivers"].items() if DRIVERS[k].kind == "pest"]
        row["disease_suit"] = round(max(dis) if dis else 0.0, 4)
        row["pest_suit"] = round(max(pest) if pest else 0.0, 4)
        out.append(row)
    return out


def peak_suitability(rows: list[dict], window: int = 3) -> dict:
    """未来 window 天的峰值适宜度 + 峰值出现在哪天 + 趋势（后半段均值 - 前半段均值）。"""
    if not rows:
        return {"disease_peak": 0.0, "pest_peak": 0.0, "peak_date": None, "trend": 0.0}
    sub = rows[:window]
    dis = [r["disease_suit"] for r in sub]
    pest = [r["pest_suit"] for r in sub]
    peak_dis = max(dis)
    peak_pest = max(pest)
    idx = dis.index(peak_dis) if peak_dis >= peak_pest else pest.index(peak_pest)
    if len(rows) >= 4:
        first = sum(r["disease_suit"] for r in rows[:len(rows) // 2]) / (len(rows) // 2)
        second = sum(r["disease_suit"] for r in rows[len(rows) // 2:]) / (len(rows) - len(rows) // 2)
        trend = round(second - first, 4)
    else:
        trend = 0.0
    return {
        "disease_peak": round(peak_dis, 4),
        "pest_peak": round(peak_pest, 4),
        "peak_date": sub[idx]["date"],
        "peak_driver": _driver_names(sub[idx], peak_dis >= peak_pest),
        "trend": trend,
    }


def _driver_names(row: dict, disease: bool) -> list[str]:
    kind = "disease" if disease else "pest"
    pairs = [(k, v["suit"]) for k, v in row["drivers"].items() if DRIVERS[k].kind == kind]
    pairs.sort(key=lambda kv: kv[1], reverse=True)
    return [f"{DRIVERS[k].label}({s:.2f})" for k, s in pairs[:3] if s > 0.05]


if __name__ == "__main__":  # 自检
    from config import PLOTS
    from weather import fetch_forecast, summarize_daily

    p = PLOTS["P02"]
    w = fetch_forecast(p["lat"], p["lon"], days=7)
    rows = daily_suitability(w)
    for r in rows:
        print(f"{r['date']} T={r['t_mean']} RH={r['rh_mean']} wet={r['wet_hours']}h "
              f"病={r['disease_suit']:.2f} 虫={r['pest_suit']:.2f}")
    print("峰值:", peak_suitability(rows))

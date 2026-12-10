"""气象数据层：Open-Meteo（免注册、免 API Key）的预报 + 历史归档。

产出统一的"逐小时 + 逐日"结构，供适宜度模型使用：
  hourly: time[], temperature_2m[], relative_humidity_2m[], precipitation[]
  daily : time[], t_max[], t_min[], t_mean[], rh_mean[], rh_min[], precip_sum[]

离线回退：网络失败时读本地缓存；缓存也没有就明确报错（绝不静默造数）。
"""
from __future__ import annotations

import json
import math
import time
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta
from pathlib import Path

from config import CACHE_DIR

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
HOURLY_VARS = ["temperature_2m", "relative_humidity_2m", "precipitation"]
DAILY_VARS = ["temperature_2m_max", "temperature_2m_min", "precipitation_sum"]
TIMEOUT = 25


class WeatherError(RuntimeError):
    pass


def _cache_path(kind: str, lat: float, lon: float, key: str) -> Path:
    return CACHE_DIR / f"{kind}_{lat:.3f}_{lon:.3f}_{key}.json"


def _http_json(url: str, params: dict) -> dict:
    full = url + "?" + urllib.parse.urlencode(params, safe=",")
    req = urllib.request.Request(full, headers={"User-Agent": "tea-risk-system/1.0"})
    with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_forecast(lat: float, lon: float, days: int = 7, use_cache: bool = True) -> dict:
    """未来 N 天逐小时 + 逐日气象。失败时回退当日缓存。"""
    key = f"d{days}_{date.today().isoformat()}"
    cache = _cache_path("fc", lat, lon, key)
    payload = None
    if use_cache and cache.is_file():
        payload = json.loads(cache.read_text(encoding="utf-8"))
        payload["_source"] = "cache"
    if payload is None:
        params = {
            "latitude": f"{lat:.4f}",
            "longitude": f"{lon:.4f}",
            "hourly": ",".join(HOURLY_VARS),
            "daily": ",".join(DAILY_VARS),
            "forecast_days": days,
            "timezone": "Asia/Shanghai",
        }
        try:
            payload = _http_json(FORECAST_URL, params)
            payload["_source"] = "open-meteo"
            cache.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        except Exception as exc:  # noqa: BLE001
            if cache.is_file():
                payload = json.loads(cache.read_text(encoding="utf-8"))
                payload["_source"] = "cache(fallback)"
            else:
                raise WeatherError(f"预报获取失败且无缓存：{exc}") from exc
    return _normalize(payload, "forecast")


def fetch_history(lat: float, lon: float, past_days: int = 7, use_cache: bool = True) -> dict:
    """过去 N 天逐日聚合（用于"当前已累积多少适宜条件"）。"""
    end = date.today() - timedelta(days=1)
    start = end - timedelta(days=past_days - 1)
    key = f"{start.isoformat()}_{end.isoformat()}"
    cache = _cache_path("hist", lat, lon, key)
    payload = None
    if use_cache and cache.is_file():
        payload = json.loads(cache.read_text(encoding="utf-8"))
        payload["_source"] = "cache"
    if payload is None:
        params = {
            "latitude": f"{lat:.4f}",
            "longitude": f"{lon:.4f}",
            "start_date": start.isoformat(),
            "end_date": end.isoformat(),
            "hourly": "relative_humidity_2m,temperature_2m,precipitation",
            "daily": ",".join(DAILY_VARS),
            "timezone": "Asia/Shanghai",
        }
        try:
            payload = _http_json(ARCHIVE_URL, params)
            payload["_source"] = "open-meteo-archive"
            cache.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        except Exception as exc:  # noqa: BLE001
            if cache.is_file():
                payload = json.loads(cache.read_text(encoding="utf-8"))
                payload["_source"] = "cache(fallback)"
            else:
                raise WeatherError(f"历史获取失败且无缓存：{exc}") from exc
    return _normalize(payload, "history")


def _normalize(raw: dict, kind: str) -> dict:
    h = raw.get("hourly", {})
    d = raw.get("daily", {})
    hourly = {
        "time": h.get("time", []),
        "temp": [None if v is None else float(v) for v in h.get("temperature_2m", [])],
        "rh": [None if v is None else float(v) for v in h.get("relative_humidity_2m", [])],
        "precip": [None if v is None else float(v) for v in h.get("precipitation", [])],
    }
    daily = {
        "time": d.get("time", []),
        "t_max": [None if v is None else float(v) for v in d.get("temperature_2m_max", [])],
        "t_min": [None if v is None else float(v) for v in d.get("temperature_2m_min", [])],
        "precip_sum": [None if v is None else float(v) for v in d.get("precipitation_sum", [])],
    }
    # 逐日均值与"连续高湿小时数"从逐小时序列聚合
    rh_mean, rh_min, wet_hours = [], [], []
    if hourly["time"]:
        by_day: dict[str, list[float]] = {}
        wet_by_day: dict[str, int] = {}
        for t, rh in zip(hourly["time"], hourly["rh"]):
            day = t[:10]
            if rh is None:
                continue
            by_day.setdefault(day, []).append(rh)
            if rh >= 85.0:
                wet_by_day[day] = wet_by_day.get(day, 0) + 1
        for day in daily["time"]:
            vals = by_day.get(day, [])
            rh_mean.append(round(sum(vals) / len(vals), 1) if vals else None)
            rh_min.append(min(vals) if vals else None)
            wet_hours.append(wet_by_day.get(day, 0))
    else:
        rh_mean = [None] * len(daily["time"])
        rh_min = [None] * len(daily["time"])
        wet_hours = [0] * len(daily["time"])

    daily["t_mean"] = [
        None if (a is None or b is None) else round((a + b) / 2, 1)
        for a, b in zip(daily["t_max"], daily["t_min"])
    ]
    daily["rh_mean"] = rh_mean
    daily["rh_min"] = rh_min
    daily["wet_hours"] = wet_hours
    return {"kind": kind, "source": raw.get("_source", "unknown"), "hourly": hourly, "daily": daily}


def summarize_daily(w: dict) -> list[dict]:
    """把 daily 结构转成便于打印/入库的行。"""
    d = w["daily"]
    rows = []
    for i, day in enumerate(d["time"]):
        rows.append({
            "date": day,
            "t_mean": d["t_mean"][i],
            "t_max": d["t_max"][i],
            "rh_mean": d["rh_mean"][i],
            "wet_hours": d["wet_hours"][i],
            "precip_sum": d["precip_sum"][i],
        })
    return rows


if __name__ == "__main__":  # 自检：打印示例地块未来 7 天
    from config import PLOTS

    for pid, p in PLOTS.items():
        fc = fetch_forecast(p["lat"], p["lon"], days=7)
        print(f"[{pid}] {p['name']}  source={fc['source']}")
        for row in summarize_daily(fc):
            print("   ", row)

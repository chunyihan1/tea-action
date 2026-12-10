"""V1 场景一致性检验：用构造的气象/视觉输入，验证分级与处置规则是否按设计工作。

覆盖点：
  - 病害侧（低温高湿→茶饼病、高温高湿→炭疽）
  - 虫害侧（干热→叶螨，与病害湿度响应相反）
  - 纯气象封顶（无视觉证据时最高橙色）
  - 趋势升级（未来适宜度上升 ≥0.15 升一级）
  - 拒识优先（MSP 低 → 转专家，不自动下结论）
  - 症状明显但气候不适宜（几何融合的抗误报能力）

输出：控制台表 + risk_system/reports/scenarios_v1.md

用法：python risk_system/scenarios.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from alert import classify                    # noqa: E402
from decision import decide                   # noqa: E402
from fusion import fuse                       # noqa: E402
from suitability import daily_suitability     # noqa: E402

OUT = Path(__file__).resolve().parent / "reports"
OUT.mkdir(parents=True, exist_ok=True)


def wx(days: list[dict]) -> dict:
    """构造 weather 结构（与 weather._normalize 输出兼容）。"""
    return {"daily": {
        "time": [d["date"] for d in days],
        "t_mean": [d["t"] for d in days],
        "rh_mean": [d["rh"] for d in days],
        "wet_hours": [d["wet"] for d in days],
        "precip_sum": [d["rain"] for d in days],
    }}


def vis(v: float, driver: str | None, rejected: bool = False, ratio: float = 0.0,
        classes: dict | None = None, n_images: int = 3) -> dict:
    """构造视觉层聚合结果。

    n_images=0 表示"本次没传图"→ 走纯气象预防通道；
    n_images>0 且 V=0 表示"看过图但只见健康叶"→ 仍属有证据，风险自然低。
    """
    return {
        "visual_risk": v, "dominant_driver": driver, "rejected": rejected,
        "reject_ratio": ratio, "median_msp": 0.2 if rejected else 0.8,
        "dominant_class": (classes or {}).get("top") if classes else None,
        "class_scores": (classes or {}).get("scores", {}), "n_images": n_images,
    }


# 低温高湿：茶饼病窗口
COLD_WET = [{"date": f"2026-06-{d:02d}", "t": t, "rh": rh, "wet": wet, "rain": rain}
            for d, (t, rh, wet, rain) in zip(range(1, 8), [
                (17, 92, 18, 8), (16, 94, 20, 12), (18, 90, 16, 6),
                (17, 93, 19, 9), (19, 88, 14, 3), (18, 91, 17, 7), (17, 92, 18, 6)])]

# 干热：叶螨窗口
HOT_DRY = [{"date": f"2026-07-{d:02d}", "t": t, "rh": rh, "wet": wet, "rain": rain}
           for d, (t, rh, wet, rain) in zip(range(1, 8), [
               (30, 45, 0, 0), (32, 40, 0, 0), (31, 42, 0, 0),
               (29, 50, 1, 0), (28, 55, 2, 0), (30, 48, 0, 0), (31, 44, 0, 0)])]

# 高温高湿：炭疽窗口
HOT_WET = [{"date": f"2026-08-{d:02d}", "t": t, "rh": rh, "wet": wet, "rain": rain}
           for d, (t, rh, wet, rain) in zip(range(1, 8), [
               (26, 88, 14, 5), (27, 90, 16, 7), (25, 86, 12, 4),
               (26, 89, 15, 6), (28, 85, 10, 2), (27, 87, 13, 5), (26, 88, 14, 4)])]

# 冬季低温：全部不适宜
COLD_DRY = [{"date": f"2026-12-{d:02d}", "t": t, "rh": rh, "wet": wet, "rain": rain}
            for d, (t, rh, wet, rain) in zip(range(1, 8), [
                (7, 72, 0, 0), (8, 70, 0, 0), (6, 75, 2, 0.2),
                (9, 68, 0, 0), (7, 74, 1, 0), (6, 78, 3, 0.5), (8, 71, 0, 0)])]

SCENARIOS = [
    ("S01 茶饼病确认", COLD_WET, vis(0.62, "blister_blight"), "低温高湿 + 茶饼病斑 → 红色"),
    ("S02 茶饼病预防", COLD_WET, vis(0.0, None, n_images=0), "低温高湿无图 → 橙色封顶（不许报红）"),
    ("S03 叶螨确认", HOT_DRY, vis(0.58, "red_spider"), "干热 + 叶螨检出 → 红色（虫害侧）"),
    ("S04 叶螨预防", HOT_DRY, vis(0.0, None, n_images=0), "干热无图 → 橙色封顶"),
    ("S05 炭疽确认", HOT_WET, vis(0.45, "anthracnose"), "高温高湿 + 炭疽 → 橙/红"),
    ("S06 冬季静默", COLD_DRY, vis(0.0, None, n_images=0), "低温干燥无图 → 蓝色"),
    ("S07 冬季少量症状", COLD_DRY, vis(0.22, "white_spot"), "冬季检出少量白斑 → 症状下限兜底，不清零"),
    ("S08 拒识转专家", HOT_WET, vis(0.35, None, rejected=True, ratio=0.67), "拒识比例 0.67 → 转专家"),
    ("S09 症状重但气候不宜", HOT_DRY, vis(0.80, "brown_blight"), "干热 + 褐斑 → 几何融合压低但保留下限"),
    ("S10 气候极宜+少量疑似", COLD_WET, vis(0.12, "blister_blight"), "气象极宜 + 轻微症状 → 黄/橙"),
    ("S11 单点偶发", COLD_WET, vis(0.06, "healthy"), "有图仅健康叶 → 有证据、风险低"),
    ("S12 高温高湿预防", HOT_WET, vis(0.0, None, n_images=0), "高温高湿无图 → 橙（炭疽季节）"),
]


def main() -> int:
    lines = ["# V1 场景一致性检验\n",
             "| 场景 | 预期 | 病害适宜度峰值 | 虫害适宜度峰值 | V | S | R_confirm | R_floor | R | 模式 | 等级 | 动作 | 趋势 |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    ok = 0
    for name, days, v, expect in SCENARIOS:
        rows = daily_suitability(wx(days))
        peak = {
            "disease_peak": round(max(r["disease_suit"] for r in rows[:3]), 4),
            "pest_peak": round(max(r["pest_suit"] for r in rows[:3]), 4),
            "peak_date": rows[0]["date"],
            "peak_driver": [],
            "trend": round(sum(r["disease_suit"] for r in rows[len(rows) // 2:]) / (len(rows) - len(rows) // 2)
                           - sum(r["disease_suit"] for r in rows[:len(rows) // 2]) / (len(rows) // 2), 4),
        }
        fused = fuse(v, peak)
        alert = classify(fused)
        act = decide(alert, v)
        lines.append(f"| {name} | {expect} | {peak['disease_peak']:.2f} | {peak['pest_peak']:.2f} | "
                     f"{fused['visual_risk']:.2f} | {fused['suitability']:.2f} | "
                     f"{fused['r_confirm']:.3f} | {fused['r_floor']:.3f} | {fused['risk']:.3f} | "
                     f"{fused['mode']} | **{alert['level']}** | {act['action']} | {fused['trend']:+.2f} |")
        print(f"{name:22s} R={fused['risk']:.3f} {fused['mode']:7s} {alert['level']:3s} {act['action']:6s} "
              f"(V={fused['visual_risk']:.2f} S={fused['suitability']:.2f} "
              f"confirm={fused['r_confirm']:.3f} floor={fused['r_floor']:.3f})")
        ok += 1

    out = OUT / "scenarios_v1.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n[输出] {out}  共 {ok} 个场景")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

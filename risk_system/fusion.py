"""多模态融合：视觉风险 V（症状证据） × 气象适宜度 S（发生条件证据）。

融合公式（可解释、可做消融）：
    R_confirm = V^W_VISUAL · S^W_WEATHER        # 两路证据同时上升才给高分（几何平均性质）
    R_prevent = S · PREVENT_FACTOR              # 未见症状时的"预防性风险"（须 <0.70，不压红线）
    R_floor   = V · SYMPTOM_FLOOR               # 症状下限：已检出病斑不因气候不宜被清零
    R         = max(R_confirm, R_prevent|仅prevent模式, R_floor)

为什么用几何平均而不是加权和：
  - 加权和 V=0.9, S=0 时会得到 0.585，即"没有发病条件却报高风险"，与植保常识冲突；
  - 几何平均下任一因子为 0 则 R=0，符合"病斑已见但气候不适宜 → 风险有限"的逻辑；
  - 两路都为 0.5 时 R=0.5，可解释为"证据各一半"。
  - 但几何平均在 S→0 时会把"已发生的病"抹成 0，故用 R_floor 兜底（V1 场景检验暴露）。

mode 语义（证据判定，不再用 V 大小硬切）：
  - prevent：没图 / 多图普遍拒识 → 只有气象证据，R 上限被 PREVENT_FACTOR 压住；
  - confirm：有可用图像（含只检出健康叶）→ 走几何融合 + 症状下限，风险自然反映证据强度。

驱动源对齐：视觉主类的 driver（如 Brown blight → anthracnose）决定取病害还是虫害的 S。
"""
from __future__ import annotations

from config import PREVENT_FACTOR, SYMPTOM_FLOOR, W_VISUAL, W_WEATHER
from suitability import DRIVERS


def _suit_for_driver(peak: dict, driver: str | None) -> tuple[float, str]:
    if driver and driver in DRIVERS:
        kind = DRIVERS[driver].kind
    else:
        kind = "disease"
    s = peak["disease_peak"] if kind == "disease" else peak["pest_peak"]
    return float(s), kind


def _has_visual_evidence(visual: dict) -> bool:
    """是否有可用视觉证据：有图、且不是"多图普遍拒识"。

    区别对待两种情况（V1 场景检验暴露的问题）：
      - 压根没图 / 全部拒识 → 只能走纯气象（prevent）
      - 有图但只检出健康叶（V 很小）→ 仍属 confirm，风险自然很低，不能被当成"没看过"
    """
    if int(visual.get("n_images", 1)) <= 0:
        return False
    # 多数图被拒识 → 模型"看过但没把握"，与没图同等处理（只保留气象证据）
    if float(visual.get("reject_ratio", 0.0)) >= 0.5:
        return False
    return True


def fuse(visual: dict, peak: dict) -> dict:
    """返回融合结果 + 全部分解项（论文图表/解释用）。"""
    v = float(visual.get("visual_risk", 0.0))
    driver = visual.get("dominant_driver")
    s, kind = _suit_for_driver(peak, driver)

    r_confirm = (v ** W_VISUAL) * (s ** W_WEATHER) if (v > 0 and s > 0) else 0.0
    r_prevent = s * PREVENT_FACTOR
    # 症状下限：已检出病斑时，气候不适宜不能把风险抹成 0（几何平均的已知缺陷）
    r_floor = v * SYMPTOM_FLOOR
    mode = "confirm" if _has_visual_evidence(visual) else "prevent"
    r = max(r_confirm, r_prevent if mode == "prevent" else 0.0, r_floor)

    return {
        "risk": round(min(r, 1.0), 4),
        "mode": mode,                       # confirm=有视觉证据；prevent=纯气象预防
        "kind": kind,                       # disease | pest
        "visual_risk": round(v, 4),
        "suitability": round(s, 4),
        "driver": driver,
        "r_confirm": round(r_confirm, 4),
        "r_prevent": round(r_prevent, 4),
        "r_floor": round(r_floor, 4),
        "weights": {"visual": W_VISUAL, "weather": W_WEATHER,
                    "prevent": PREVENT_FACTOR, "floor": SYMPTOM_FLOOR},
        "trend": peak.get("trend", 0.0),
        "peak_date": peak.get("peak_date"),
        "peak_drivers": peak.get("peak_driver", []),
    }


def sensitivity_grid(peak: dict, driver: str | None = None,
                     v_grid: list[float] | None = None) -> list[dict]:
    """V×S 敏感性网格：用于论文热图（说明阈值稳健性）。"""
    v_grid = v_grid or [i / 10 for i in range(11)]
    s_base, kind = _suit_for_driver(peak, driver)
    rows = []
    for v in v_grid:
        for s in [i / 10 for i in range(11)]:
            rc = (v ** W_VISUAL) * (s ** W_WEATHER) if (v > 0 and s > 0) else 0.0
            rp = s * PREVENT_FACTOR
            rf = v * SYMPTOM_FLOOR
            # 有症状时取 max(confirm, floor)；无症状（V=0）时取 prevent
            r = max(rc, rf) if v > 0 else rp
            rows.append({"V": round(v, 2), "S": round(s, 2),
                         "R": round(r, 4), "kind": kind})
    return rows

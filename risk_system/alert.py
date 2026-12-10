"""预警分级：风险分 → 四级预警 + 趋势升级 + 纯气象封顶。

规则（写死在这里，便于论文复现与敏感性分析）：
  1. 基础等级按 R 的阈值划分（红 ≥0.70 / 橙 ≥0.45 / 黄 ≥0.25 / 蓝 <0.25）；
  2. 趋势升级：未来 48h 适宜度较前半段上升 ≥ TREND_UPGRADE，则升一级（最高到红）；
  3. **纯气象封顶**：没有视觉症状证据（mode=prevent）时最高只到橙色——
     避免"天气看着合适就报红色"，这是本系统与"只看气象"方案的关键差异；
  4. 拒识明显（rejected）时等级不降，但处置动作强制转人工（见 decision.py）。
"""
from __future__ import annotations

from config import ALERT_LEVELS, TREND_UPGRADE

LEVEL_ORDER = ["蓝色", "黄色", "橙色", "红色"]
LEVEL_URGENCY = {"蓝色": "关注", "黄色": "预警", "橙色": "警报", "红色": "紧急"}


def base_level(risk: float) -> str:
    for threshold, name, _ in ALERT_LEVELS:
        if risk >= threshold:
            return name
    return "蓝色"


def _upgrade(level: str) -> str:
    i = LEVEL_ORDER.index(level)
    return LEVEL_ORDER[min(i + 1, len(LEVEL_ORDER) - 1)]


def classify(fusion: dict) -> dict:
    risk = float(fusion["risk"])
    level = base_level(risk)
    reasons = [f"融合风险 R={risk:.2f} → 基础等级 {level}"]

    trend = float(fusion.get("trend") or 0.0)
    if trend >= TREND_UPGRADE:
        new_level = _upgrade(level)
        if new_level != level:
            reasons.append(f"未来气象适宜度上升 {trend:+.2f}（≥{TREND_UPGRADE}）→ 升为 {new_level}")
            level = new_level

    if fusion.get("mode") == "prevent" and LEVEL_ORDER.index(level) > LEVEL_ORDER.index("橙色"):
        reasons.append("无视觉症状证据（纯气象），等级封顶为橙色")
        level = "橙色"

    return {
        "level": level,
        "urgency": LEVEL_URGENCY[level],
        "risk": risk,
        "mode": fusion.get("mode"),
        "reasons": reasons,
        "is_ceiling_applied": fusion.get("mode") == "prevent" and level == "橙色",
    }


if __name__ == "__main__":  # 自检
    for mode, r, trend in [("confirm", 0.82, 0.0), ("prevent", 0.88, 0.0),
                           ("confirm", 0.30, 0.20), ("confirm", 0.12, 0.0)]:
        f = {"risk": r, "mode": mode, "trend": trend}
        out = classify(f)
        print(mode, r, trend, "→", out["level"], out["urgency"], "|", out["reasons"][-1])

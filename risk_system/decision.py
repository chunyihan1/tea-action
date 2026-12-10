"""决策层：预警等级 + 拒识状态 + 代价比 → 处置动作。

输出三类动作（不含任何农药品种与剂量，规避用药合规风险）：
  direct  自动出结论（进常规台账）
  review  进人工复核队列（按 SLA 时限）
  expert  直接转植保专家（模型无法判断时不许自动下结论）

代价敏感：误判代价 C_mis 相对复核代价 C_ref 越高，自动直出的门槛越严——
用 R_direct = R_base / (1 + log10(C_mis/C_ref)) 实现，C_mis:C_ref=1 时 R_direct=0.25，
10:1 时降到 0.167（更倾向复核），与 open_set_eval 的代价比口径对齐。
"""
from __future__ import annotations

import math

from config import ACTION_TEXT, COST_MIS, COST_REF

LEVEL_ORDER = ["蓝色", "黄色", "橙色", "红色"]


def _direct_threshold(cost_mis: float, cost_ref: float, base: float = 0.25) -> float:
    ratio = max(cost_mis / max(cost_ref, 1e-6), 1.0)
    return base / (1.0 + math.log10(ratio))


def decide(alert: dict, visual: dict, cost_mis: float = COST_MIS,
           cost_ref: float = COST_REF) -> dict:
    level = alert["level"]
    risk = alert["risk"]
    rejected = bool(visual.get("rejected"))
    reject_ratio = float(visual.get("reject_ratio", 1.0 if rejected else 0.0))
    r_direct = _direct_threshold(cost_mis, cost_ref)

    reasons: list[str] = []

    # 1) 拒识优先：模型明确"没见过"时不得自动出结论
    if rejected or reject_ratio >= 0.5:
        reasons.append(f"拒识触发（reject_ratio={reject_ratio:.2f}，τ=0.45）→ 转专家确认")
        return {
            "action": "expert",
            "sla_hours": 6,
            "auto_conclusion": False,
            "reasons": reasons,
            "text": ACTION_TEXT[level],
            "r_direct_threshold": round(r_direct, 4),
        }

    # 2) 等级驱动的复核强度
    if level == "红色":
        reasons.append("红色预警：必须人工确诊后处置")
        return {
            "action": "review", "sla_hours": 6, "auto_conclusion": False,
            "reasons": reasons, "text": ACTION_TEXT[level],
            "r_direct_threshold": round(r_direct, 4),
        }
    if level == "橙色":
        reasons.append("橙色预警：24h 内人工复核")
        return {
            "action": "review", "sla_hours": 24, "auto_conclusion": False,
            "reasons": reasons, "text": ACTION_TEXT[level],
            "r_direct_threshold": round(r_direct, 4),
        }

    # 3) 黄/蓝：看风险是否低于代价敏感门槛
    if risk < r_direct:
        reasons.append(f"R={risk:.3f} < 代价敏感直出门槛 {r_direct:.3f}（C_mis:C_ref={cost_mis:g}:{cost_ref:g}）→ 直接出结论")
        return {
            "action": "direct", "sla_hours": 0, "auto_conclusion": True,
            "reasons": reasons, "text": ACTION_TEXT[level],
            "r_direct_threshold": round(r_direct, 4),
        }

    reasons.append(f"R={risk:.3f} ≥ 直出门槛 {r_direct:.3f} → 进低优先复核队列")
    return {
        "action": "review", "sla_hours": 72, "auto_conclusion": False,
        "reasons": reasons, "text": ACTION_TEXT[level],
        "r_direct_threshold": round(r_direct, 4),
    }

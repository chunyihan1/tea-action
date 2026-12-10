"""路线 B：多模态茶园风险预警配置。

设计原则：
1. 所有阈值集中在���文件，禁止散落在业务代码里（论文可复现要求）；
2. 阈值来源写进注释（文献 / 本项目实测），不接受"凭经验"；
3. 危害权重只用于"视觉风险分"的相对大小，不代表经济阈值。
"""
from __future__ import annotations

from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
CACHE_DIR = BASE / "risk_system" / "data" / "weather_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- 地块（示例）
# 说明：figshare 数据集未公开采集地经纬度，这里用茶叶主产区代表点做气象接入演示。
# 正式部署时换成真实地块坐标（每块地一条记录即可）。
PLOTS = {
    "P01": {
        "name": "西湖龙井产区示例地块",
        "lat": 30.22,
        "lon": 120.13,
        "elevation_m": 60,
        "tea_variety": "龙井 43",
        "area_mu": 12.0,
    },
    "P02": {
        "name": "安溪铁观音产区示例地块",
        "lat": 25.06,
        "lon": 118.19,
        "elevation_m": 480,
        "tea_variety": "铁观音",
        "area_mu": 8.5,
    },
}

# ---------------------------------------------------------------- 视觉层
MODEL_PATH = "research_out/runs_figshare/S1_s42/weights/best.pt"  # 6 类 known 模型（不含 Leaf rust）
IMGSZ = 640
CONF_FLOOR = 0.25          # 低于此置信度的框不参与风险累加（与 open_set_eval 默认一致）
REJECT_TAU = 0.45          # 拒识阈值：来自本项目开放集评估的 calib τ（C_mis:C_ref=10:1 量级）

# 类别危害权重（0 = 无害；仅表示"检出该类对风险分的贡献强度"）
CLASS_SEVERITY = {
    "Black rot": 0.85,
    "Brown blight": 0.80,
    "Leaf rust": 0.75,
    "Red Spider": 0.70,          # 虫害：叶螨
    "Tea Mosquito bug": 0.75,    # 虫害：茶蚊盲蝽
    "White spot": 0.70,
    "Healthy": 0.0,
}

# 类别 → 气象驱动源（决定用哪条适宜度曲线）
CLASS_TO_DRIVER = {
    "Black rot": "anthracnose",
    "Brown blight": "anthracnose",
    "Leaf rust": "leaf_rust",
    "White spot": "white_spot",
    "Red Spider": "red_spider",
    "Tea Mosquito bug": "mosquito_bug",
}

# ---------------------------------------------------------------- 融合层
# R = V^w_v * S^w_s + 趋势项；权重体现"已见症状优先于气象先验"
W_VISUAL = 0.65
W_WEATHER = 0.35
PREVENT_FACTOR = 0.65      # 未见症状时，纯气象风险打折（避免空报；须 <0.70 保证不触及红色线）
SYMPTOM_FLOOR = 0.55       # 已检出症状时的风险下限系数：已发生的事实不因气候不宜而清零

# ---------------------------------------------------------------- 预警分级
ALERT_LEVELS = [
    (0.70, "红色", "紧急"),
    (0.45, "橙色", "警报"),
    (0.25, "黄色", "预警"),
    (0.00, "蓝色", "关注"),
]

TREND_WINDOW_H = 48        # 未来 48h 适宜度趋势窗口
TREND_UPGRADE = 0.15       # 适宜度上升超过该值则升一级

# ---------------------------------------------------------------- 决策层
# 代价比：与 open_set_eval 的 cost ratio 口径一致（误判代价 : 复核代价）
COST_MIS = 10.0
COST_REF = 1.0

# 非化学处置优先（合规：不输出农药品种与剂量）
ACTION_TEXT = {
    "红色": "立即人工确诊并上报；优先农业措施（清沟排水、疏枝通风、摘除病叶并带出园区），必要时由植保员按当地登记用药方案处置。",
    "橙色": "24 小时内人工复核；加密巡园至每日一次，重点查新梢与叶背，提前准备农业防治措施。",
    "黄色": "3 日内复核；维持常规巡园，关注气象变化。",
    "蓝色": "无需处置，纳入常规监测。",
}

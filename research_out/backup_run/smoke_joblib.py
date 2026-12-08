"""两份 joblib（ml_risk / bandit）在项目代码下的可用性冒烟测试。

不改项目里的模型文件：直接从备份路径加载，用项目自身的特征构造函数喂真实输入。
"""
import sys
import joblib

sys.path.insert(0, r"D:\tea-action")

BACKUP = r"D:\tea-action-backup\models"

# ---------- 1. ml_risk：8 维天气特征 -> 三档风险概率 ----------
from src.ml_risk import RiskClassifier, build_daily_features  # noqa: E402

obj = joblib.load(BACKUP + r"\ml_risk.joblib")
pipe, feat_names = obj["model"], obj["feature_names"]
print("== ml_risk.joblib ==")
print("feature_names:", feat_names)
print("classes_:", getattr(pipe, "classes_", None))

rc = RiskClassifier()
rc._model = pipe

garden = {"altitude_m": 1200, "variety": "福鼎大白"}
cases = [
    ("高温高湿多雨", {"fxDate": "2026-07-15", "tempMax": 31, "tempMin": 23, "humidity": 92,
                  "precip": 18.5, "windScaleDay": 2}),
    ("低温干燥", {"fxDate": "2026-01-20", "tempMax": 8, "tempMin": 1, "humidity": 55,
              "precip": 0, "windScaleDay": 3}),
    ("温和多云", {"fxDate": "2026-04-10", "tempMax": 22, "tempMin": 14, "humidity": 75,
              "precip": 2.0, "windScaleDay": 2}),
]
for label, daily in cases:
    feat = build_daily_features(daily, garden)
    proba = rc.predict(feat)
    top = max(proba, key=proba.get)
    print(f"  {label}: 特征{len(feat)}维 -> {({k: round(v, 3) for k, v in proba.items()})} 判定={top}")

# ---------- 2. bandit：10 维 context -> 推荐动作 ----------
from src.bandit import LinUCB, build_context  # noqa: E402

bc = joblib.load(BACKUP + r"\bandit.joblib")
print("\n== bandit.joblib ==")
print("arms:", bc["arms"], "dim:", bc["dim"], "历史更新次数:", sum(bc["counts"].values()))

model = LinUCB()
model.load_from = None
model.arms = bc["arms"]
model.alpha = bc["alpha"]
model.lamb = bc["lamb"]
model._dim = bc["dim"]
model._A = bc["A"]
model._b = bc["b"]
model._counts = bc["counts"]

now = {"temp": 31, "humidity": 92, "precip": 18.5, "windScale": 2}
g = {"altitude_m": 1200, "variety": "福鼎大白"}
proba = rc.predict(build_daily_features(cases[0][1], garden))
ctx = build_context(now, g, proba)
print("context 维度:", len(ctx))
for label, (now_i, garden_i, daily_i) in {
    "高温高湿多雨(31C/92%/18.5mm)": ({"temp": 31, "humidity": 92, "precip": 18.5, "windScale": 2}, garden, cases[0][1]),
    "低温干燥(8C/55%/0mm)": ({"temp": 8, "humidity": 55, "precip": 0, "windScale": 3}, garden, cases[1][1]),
    "温和多云(22C/75%/2mm)": ({"temp": 22, "humidity": 75, "precip": 2.0, "windScale": 2}, garden, cases[2][1]),
}.items():
    p = rc.predict(build_daily_features(daily_i, garden_i))
    c = build_context(now_i, garden_i, p)
    print(f"  {label} -> 推荐: {model.recommend(c)}")
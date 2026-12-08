"""对 ml_risk.joblib 做温湿度网格扫描，检查高风险概率是否随不利气象单调上升。

农学常识：茶树叶部病害（云纹叶枯、炭疽等）在高温高湿下风险升高；
低温干燥当天风险应偏低。若扫描结果与常识反向或无规律，说明该模型不可用。
"""
import sys
import joblib

sys.path.insert(0, r"D:\tea-action")
from src.ml_risk import RiskClassifier, build_daily_features  # noqa: E402

obj = joblib.load(r"D:\tea-action-backup\models\ml_risk.joblib")
rc = RiskClassifier()
rc._model = obj["model"]

garden = {"altitude_m": 1200, "variety": "福鼎大白"}
print("temp_max humidity -> p_low p_medium p_high  (判定)")
for t in (10, 15, 20, 25, 30, 35):
    for h in (55, 70, 85, 95):
        daily = {"fxDate": "2026-07-15", "tempMax": t, "tempMin": t - 8,
                 "humidity": h, "precip": 0.0, "windScaleDay": 2}
        p = rc.predict(build_daily_features(daily, garden))
        top = max(p, key=p.get)
        print(f"{t:>3}C {h:>3}% -> {p['low']:.3f} {p['medium']:.3f} {p['high']:.3f}  ({top})")

# 单调性检查：固定湿度 85%，看 p_high 随温度的变化
print("\n--- 固定 humidity=85, 温度升到高发区，p_high 应上升 ---")
seq = []
for t in range(10, 36, 5):
    daily = {"fxDate": "2026-07-15", "tempMax": t, "tempMin": t - 8,
             "humidity": 85, "precip": 0.0, "windScaleDay": 2}
    seq.append(round(rc.predict(build_daily_features(daily, garden))["high"], 3))
print("p_high:", seq, "单调不降:", all(b >= a for a, b in zip(seq, seq[1:])))

print("\n--- 固定 temp=25, 湿度升高，p_high 应上升 ---")
seq = []
for h in (50, 60, 70, 80, 90, 95):
    daily = {"fxDate": "2026-07-15", "tempMax": 25, "tempMin": 17,
             "humidity": h, "precip": 0.0, "windScaleDay": 2}
    seq.append(round(rc.predict(build_daily_features(daily, garden))["high"], 3))
print("p_high:", seq, "单调不降:", all(b >= a for a, b in zip(seq, seq[1:])))
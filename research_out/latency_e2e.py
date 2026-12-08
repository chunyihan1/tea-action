import glob, time, statistics, sys
from ultralytics import YOLO
import cv2

model = YOLO("data/models/tea_yolo.pt")
files = glob.glob("training/datasets/tea_leaf_disease/tea_disease_dataset/valid/images/*.jpg")[:50]
print(f"images={len(files)}")
for label, dev in (("CPU", "cpu"), ("GPU", "0")):
    times = []
    for f in files:
        t0 = time.perf_counter()
        img = cv2.imread(f)
        img = cv2.resize(img, (640, 640))
        model.predict(img, imgsz=640, conf=0.35, device=dev, verbose=False)
        times.append((time.perf_counter() - t0) * 1000)
    s = sorted(times)
    rest = times[1:]
    s2 = sorted(rest)
    print(f"{label}: n={len(times)} mean={statistics.mean(times):.2f}ms "
          f"median={statistics.median(times):.2f}ms p95={s[int(len(s)*0.95)-1]:.2f}ms "
          f"first={times[0]:.2f}ms")
    print(f"{label}（去掉首帧预热，n={len(rest)}）: mean={statistics.mean(rest):.2f}ms "
          f"median={statistics.median(rest):.2f}ms p95={s2[int(len(s2)*0.95)-1]:.2f}ms")

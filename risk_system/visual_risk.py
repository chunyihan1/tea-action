"""视觉风险层：YOLO 检测 → 单地块视觉风险分 V + 拒识标志。

口径（与项目开放集评估保持一致）：
  - 置信度低于 CONF_FLOOR 的框不计入风险（与 open_set_eval 的 conf=0.25 对齐）；
  - 拒识判据用 top1 置信度均值（MSP 的简化代理）对比 REJECT_TAU；
    正式论文里应替换为 open_set_eval 的 fusion 打分器（此处保持轻量、可解释）；
  - 视觉风险 V = 1 - Π(1 - 单框风险)，单框风险 = 危害权重 × 置信度 × 面积占比^0.5（截断到 1）。
"""
from __future__ import annotations

import math
from pathlib import Path

from config import (CLASS_SEVERITY, CLASS_TO_DRIVER, CONF_FLOOR, IMGSZ, MODEL_PATH,
                    REJECT_TAU, BASE)

_MODEL = None


def _load_model():
    global _MODEL
    if _MODEL is None:
        from ultralytics import YOLO
        path = BASE / MODEL_PATH if not Path(MODEL_PATH).is_absolute() else Path(MODEL_PATH)
        if not path.is_file():
            raise FileNotFoundError(f"检测权重不存在：{path}")
        _MODEL = YOLO(str(path))
    return _MODEL


def detect(image_path: str | Path, device: str = "cpu", conf: float = 0.05) -> dict:
    """对单图做检测，返回原始框信息（conf 取较低值，便于后续按 CONF_FLOOR 过滤与统计）。"""
    model = _load_model()
    res = model.predict(source=str(image_path), imgsz=IMGSZ, conf=conf,
                        device=device, verbose=False)[0]
    boxes = []
    h, w = res.orig_shape[:2]
    names = res.names
    for b in res.boxes:
        cls_id = int(b.cls.item())
        c = float(b.conf.item())
        x1, y1, x2, y2 = [float(v) for v in b.xyxy[0].tolist()]
        area_ratio = max(0.0, min((x2 - x1) * (y2 - y1) / float(w * h), 1.0))
        cls_name = names.get(cls_id, str(cls_id))
        boxes.append({
            "class": cls_name,
            "conf": round(c, 4),
            "area_ratio": round(area_ratio, 4),
            "severity": CLASS_SEVERITY.get(cls_name, 0.5),
            "driver": CLASS_TO_DRIVER.get(cls_name, "anthracnose"),
        })
    return {"image": str(image_path), "width": w, "height": h, "boxes": boxes}


def image_risk(det: dict) -> dict:
    """单图 → 视觉风险分、主导驱动源、拒识标志。"""
    usable = [b for b in det["boxes"] if b["conf"] >= CONF_FLOOR]
    if not usable:
        return {
            "image": det["image"], "visual_risk": 0.0, "msp": 0.0, "rejected": True,
            "dominant_class": None, "dominant_driver": None, "class_scores": {},
            "n_boxes": 0, "note": "无有效检出（低于 conf 下限）",
        }

    # 单框风险：危害权重 × 置信度 × min(1, sqrt(面积占比 × 4))
    # sqrt 与 ×4 是"面积压缩"：病斑常只占叶面一小块，线性面积会过度压低头部风险
    per_box = []
    for b in usable:
        area_gain = min(1.0, math.sqrt(b["area_ratio"] * 4.0))
        r = b["severity"] * b["conf"] * area_gain
        per_box.append((r, b))

    # 同类别合并：1-Π(1-r)
    class_scores: dict[str, float] = {}
    class_driver: dict[str, str] = {}
    for r, b in per_box:
        class_scores[b["class"]] = class_scores.get(b["class"], 0.0) + r
        class_driver[b["class"]] = b["driver"]
    class_scores = {k: round(1 - math.exp(-v), 4) for k, v in class_scores.items()}  # 饱和化，避免 >1

    visual_risk = 1.0
    for v in class_scores.values():
        visual_risk *= (1.0 - v)
    visual_risk = round(1.0 - visual_risk, 4)

    top_conf = max(b["conf"] for b in usable)
    msp = round(sum(b["conf"] for b in usable) / len(usable), 4)
    dominant_class = max(class_scores.items(), key=lambda kv: kv[1])[0]
    return {
        "image": det["image"],
        "visual_risk": visual_risk,
        "msp": msp,
        "top_conf": round(top_conf, 4),
        "rejected": bool(msp < REJECT_TAU),
        "dominant_class": dominant_class,
        "dominant_driver": class_driver.get(dominant_class),
        "class_scores": dict(sorted(class_scores.items(), key=lambda kv: kv[1], reverse=True)),
        "n_boxes": len(usable),
    }


def plot_visual_risk(image_paths: list[str | Path], device: str = "cpu") -> dict:
    """多图（同地块）聚合：取最严重的若干张代表整体。"""
    details = []
    for p in image_paths:
        det = detect(p, device=device)
        details.append(image_risk(det))
    if not details:
        return {"images": [], "visual_risk": 0.0, "dominant_driver": None,
                "reject_ratio": 0.0, "n_images": 0}
    # 聚合策略：前 3 张最大风险的"概率 OR"，抑制单图偶发
    ordered = sorted(details, key=lambda d: d["visual_risk"], reverse=True)
    top = ordered[:3]
    v = 1.0
    for d in top:
        v *= (1.0 - d["visual_risk"])
    reject_ratio = sum(1 for d in details if d["rejected"]) / len(details)
    drivers = [d["dominant_driver"] for d in top if d["dominant_driver"]]
    dominant_driver = max(set(drivers), key=drivers.count) if drivers else None
    return {
        "images": details,
        "n_images": len(details),
        "visual_risk": round(1.0 - v, 4),
        "dominant_class": top[0]["dominant_class"],
        "dominant_driver": dominant_driver,
        "reject_ratio": round(reject_ratio, 4),
        "median_msp": round(sorted(d["msp"] for d in details)[len(details) // 2], 4),
    }


if __name__ == "__main__":  # 自检
    import sys
    from pathlib import Path as _P

    args = sys.argv[1:]
    if not args:
        base = _P("..") / "training" / "datasets" / "figshare" / "images" / "test"
        args = [str(p) for p in sorted(base.glob("*.jpg"))[:5]]
    for a in args:
        r = image_risk(detect(a))
        print(f"{_P(a).name}: V={r['visual_risk']:.3f} msp={r['msp']:.3f} "
              f"rejected={r['rejected']} dominant={r['dominant_class']} boxes={r['n_boxes']}")

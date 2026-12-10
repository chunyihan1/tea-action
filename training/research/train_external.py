"""在外部/自定义 YOLO 划分上训练检测器（供开放集 known 侧使用）。

与 ``training/train_yolo.py`` 的区别：不绑定 figshare 固定路径，直接吃
``data_known.yaml``，用于 Roboflow 外部数据、LOCO 划分或复现实验。

用法::

    python training/research/train_external.py \
        --data research_out/open_set/EXT_train/data_known.yaml \
        --model yolov8s.pt --epochs 60 --imgsz 640 --batch 8 \
        --project research_out/runs_ext --name ext_4cls
"""
from __future__ import annotations

import argparse
import os
import sys

# Windows 下 torch/numpy 可能重复链接 OpenMP，必须在 import torch 前设置
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="通用 YOLO 训练入口")
    parser.add_argument("--data", required=True, help="data_known.yaml 路径")
    parser.add_argument("--model", default="yolov8s.pt")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--project", default="research_out/runs_ext")
    parser.add_argument("--name", default="ext")
    parser.add_argument("--resume", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not os.path.isfile(args.data):
        print(f"[错误] data yaml 不存在：{args.data}", file=sys.stderr)
        return 2
    from ultralytics import YOLO

    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        patience=args.patience,
        seed=args.seed,
        project=args.project,
        name=args.name,
        exist_ok=True,
        resume=args.resume,
        amp=True,
        plots=True,
        cache=False,
        verbose=True,
    )
    best = getattr(model.trainer, "best", None)
    print(f"[完成] best={best}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

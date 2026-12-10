"""把 HuggingFace 镜像的 figshare 茶叶数据集 parquet 转成 YOLO 目录。

HuggingFace 上的 ``Project-AgML/tea_leaf_disease_pest_detection`` 与 figshare
32253357 是同一份 9591 张、8 类、YOLO 框标注的数据，官方划分为
train 7260 / valid 784 / test 1547。本脚本把它还原成训练脚本可直接吃的结构：

    <out>/
      images/{train,valid,test}/*.jpg
      labels/{train,valid,test}/*.txt
      data.yaml

注意：parquet 里的 bbox 是 **绝对像素 [x, y, w, h]**，不是 YOLO 的归一化
[cx, cy, w, h]；这里负责转换。

用法::

    python training/research/convert_figshare_parquet.py \
        --parquet training/datasets/figshare/tea.parquet \
        --out training/datasets/figshare
"""
from __future__ import annotations

import argparse
import io
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Sequence

import pyarrow.parquet as pq
import yaml
from PIL import Image

NAMES = [
    "Black rot of tea",
    "Brown blight of tea",
    "Leaf rust of tea",
    "Red Spider infested tea leaf",
    "Tea Mosquito bug infested leaf",
    "Tea leaf",
    "White spot of tea",
    "disease",
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="figshare parquet -> YOLO 目录")
    parser.add_argument("--parquet", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--batch-size", type=int, default=200)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    src = Path(args.parquet)
    out = Path(args.out).resolve()
    if not src.is_file():
        print(f"[错误] parquet 不存在：{src}", file=sys.stderr)
        return 2

    for split in ("train", "valid", "test"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)

    pf = pq.ParquetFile(src)
    counts: Counter = Counter()
    skipped = Counter()
    written = 0
    for batch in pf.iter_batches(batch_size=args.batch_size,
                                 columns=["image", "objects", "split"]):
        rows = batch.to_pylist()
        for row in rows:
            split = str(row.get("split") or "").strip()
            if split not in {"train", "valid", "test"}:
                skipped["bad_split"] += 1
                continue
            image = row.get("image") or {}
            data = image.get("bytes")
            if not data:
                skipped["no_image"] += 1
                continue
            try:
                with Image.open(io.BytesIO(data)) as im:
                    width, height = im.size
                    suffix = Path(image.get("path") or "x.jpg").suffix.lower() or ".jpg"
            except Exception:
                skipped["bad_image"] += 1
                continue
            objects = row.get("objects") or {}
            boxes = objects.get("bbox") or []
            cats = objects.get("categories") or []
            lines = []
            for box, cid in zip(boxes, cats):
                if len(box) != 4:
                    skipped["bad_box"] += 1
                    continue
                x, y, w, h = (float(v) for v in box)
                if w <= 0 or h <= 0:
                    skipped["bad_box"] += 1
                    continue
                cx = (x + w / 2.0) / width
                cy = (y + h / 2.0) / height
                nw = w / width
                nh = h / height
                # 裁剪到图像内，避免个别标注越界
                cx = min(1.0, max(0.0, cx))
                cy = min(1.0, max(0.0, cy))
                nw = min(1.0, max(0.0, nw))
                nh = min(1.0, max(0.0, nh))
                lines.append(f"{int(cid)} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
            if not lines:
                skipped["empty"] += 1
                continue
            name = f"{split}_{written:05d}{suffix}"
            (out / "images" / split / name).write_bytes(data)
            (out / "labels" / split / f"{Path(name).stem}.txt").write_text(
                "\n".join(lines) + "\n", encoding="utf-8")
            counts[split] += 1
            written += 1
            if written % 1000 == 0:
                print(f"  已写 {written} 张……")

    data_yaml = {
        "path": out.as_posix(),
        "train": "images/train",
        "val": "images/valid",
        "test": "images/test",
        "names": {i: name for i, name in enumerate(NAMES)},
    }
    (out / "data.yaml").write_text(
        yaml.safe_dump(data_yaml, allow_unicode=True, sort_keys=False), encoding="utf-8")
    summary = {"parquet": str(src), "out": str(out), "counts": dict(counts),
               "skipped": dict(skipped)}
    (out / "convert_manifest.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[完成] {dict(counts)}，跳过 {dict(skipped)}")
    print(f"[输出] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

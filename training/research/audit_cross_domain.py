"""跨数据集近重复（泄漏）审计：用 pHash 比对本地训练集与外部域数据集。

判定口径：外部域每张图与训练集所有图的最小 Hamming 距离 ≤ 阈值，即视为"与训练集近重复"。
若泄漏率高（例如 >10%），说明外部域数据被训练集覆盖，跨域结论不可用。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_dataset import find_near_duplicates, image_hash_and_size  # noqa: E402

IMG_SUFFIX = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def collect(root: Path) -> list[Path]:
    files: list[Path] = []
    for split in ("train", "valid", "test"):
        d = root / split / "images"
        if d.is_dir():
            files += [p for p in sorted(d.iterdir()) if p.suffix.lower() in IMG_SUFFIX]
    if not files:  # 兜底：直接扫 root/images
        d = root / "images"
        if d.is_dir():
            files = [p for p in sorted(d.iterdir()) if p.suffix.lower() in IMG_SUFFIX]
    return files


def hash_all(files: list[Path], method: str) -> np.ndarray:
    hashes: list[int] = []
    t0 = time.time()
    for i, p in enumerate(files, 1):
        try:
            h, _w, _h = image_hash_and_size(p, method=method)
        except Exception:
            h = 0
        hashes.append(h)
        if i % 500 == 0:
            print(f"  hashed {i}/{len(files)} ({time.time() - t0:.0f}s)", flush=True)
    return np.asarray(hashes, dtype=np.uint64)


def main() -> None:
    ap = argparse.ArgumentParser(description="跨数据集 phash 近重复审计")
    ap.add_argument("--train-root", required=True, help="本地训练集根目录（含 train/images）")
    ap.add_argument("--ext-root", required=True, help="外部域数据集根目录（含 train|valid|test/images）")
    ap.add_argument("--hash", choices=("phash", "dhash"), default="phash")
    ap.add_argument("--threshold", type=int, default=8, help="Hamming 阈值，默认 8")
    ap.add_argument("--out", default="research_out/domain", help="输出目录")
    args = ap.parse_args()

    train_files = collect(Path(args.train_root))
    ext_files = collect(Path(args.ext_root))
    if not train_files or not ext_files:
        raise SystemExit(f"图片数不足：train={len(train_files)} ext={len(ext_files)}")

    print(f"[信息] train={len(train_files)} 张，ext={len(ext_files)} 张，hash={args.hash}", flush=True)
    th = hash_all(train_files, args.hash)
    eh = hash_all(ext_files, args.hash)
    res = find_near_duplicates(th, eh, args.threshold)
    res["train_images"] = len(train_files)
    res["ext_images"] = len(ext_files)
    res["threshold"] = args.threshold
    res["hash"] = args.hash
    res["train_root"] = str(Path(args.train_root).resolve())
    res["ext_root"] = str(Path(args.ext_root).resolve())

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "cross_domain_leak.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    names = [f.as_posix() for f in ext_files]
    pairs = [{"ext": names[p["valid_index"]], "train": str(train_files[p["train_index"]]), "distance": p["distance"]}
             for p in res["top_pairs"]]
    (out_dir / "cross_domain_leak_top_pairs.json").write_text(
        json.dumps(pairs, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"[结果] 外部域 {res['ext_images']} 张中，{res['valid_images_matched']} 张与训练集近重复"
          f"（泄漏率 {res['leak_rate'] * 100:.1f}%，平均最小距离 {res['mean_min_distance']}）")


if __name__ == "__main__":
    main()

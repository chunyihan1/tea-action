"""把外部 YOLO 数据集（如 Roboflow 导出 zip）接入开放集流程。

用途：按**类别角色**切分外部数据，而不是整包当未知：

- ``known``  ：模型已经认识的类（跨域测试或训练）；
- ``unknown``：模型没见过的类（真未知评估）。

同时处理三个坑：
1. Roboflow 每张源图有多个增强副本，必须按源图 stem 分组，禁止跨 split；
2. 忽略官方 train/valid/test（存在跨 split 同源图），统一重新切分；
3. 混合图（同图同时含 known 与 unknown 框）默认丢弃。

用法::

    # 评估模式：known=共享类，unknown=真新类；known 再劈成 calib/eval
    python training/research/import_external_yolo.py \
        --zip "D:/.../Tea Leaf Diseases.v1i.yolov8.zip" \
        --out research_out/open_set/EXT_zip --mode eval \
        --known "Brown Blight,Healthy,Helopeltis" \
        --unknown "Gray Blight,Red Leaf Spot"

    # 训练模式：known 用于训练/验证，unknown 只用于评估
    python training/research/import_external_yolo.py \
        --zip "D:/.../Tea Leaf Diseases.v1i.yolov8.zip" \
        --out research_out/open_set/EXT_train --mode train \
        --known "Algal Leaf Spot,Brown Blight,Healthy,Helopeltis" \
        --unknown "Gray Blight,Red Leaf Spot"
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Sequence

import yaml

# 外部名 -> 项目统一短名；Helopeltis 是茶盲蝽属，映射到 Tea Mosquito bug
ALIASES = {
    "brown blight": "Brown blight",
    "healthy": "Healthy",
    "helopeltis": "Tea Mosquito bug",
    "algal leaf spot": "Algal Leaf Spot",
    "gray blight": "Gray Blight",
    "red leaf spot": "Red Leaf Spot",
}


def canon(name: str) -> str:
    key = " ".join(str(name).lower().replace("_", " ").replace("-", " ").split())
    return ALIASES.get(key, str(name).strip())


def _names_from_yaml(raw: dict) -> list[str]:
    names = raw.get("names")
    if isinstance(names, dict):
        return [str(names[k]) for k in sorted(names, key=lambda x: int(x))]
    if isinstance(names, list):
        return [str(n) for n in names]
    raise ValueError("data.yaml 缺少 names 字段")


def _label_path(image_name: str) -> str:
    path = Path(image_name)
    # zip 内路径固定用 '/'；Windows 的 Path 会拼成 '\'，必须转回 posix
    return (path.parent.parent / "labels" / f"{path.stem}.txt").as_posix()


def _read_classes(z: zipfile.ZipFile, label_name: str) -> list[int]:
    try:
        text = z.read(label_name).decode("utf-8", errors="replace")
    except KeyError:
        return []
    out = []
    for line in text.splitlines():
        parts = line.split()
        if parts and parts[0].lstrip("-").isdigit():
            out.append(int(parts[0]))
    return out


def _remap_label(data: bytes, mapping: dict[int, int]) -> bytes:
    lines = []
    for line in data.decode("utf-8", errors="replace").splitlines():
        parts = line.split()
        if not parts or not parts[0].lstrip("-").isdigit():
            continue
        old = int(parts[0])
        if old not in mapping:
            continue
        lines.append(" ".join([str(mapping[old]), *parts[1:]]))
    return ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")


def _safe_stem(name: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(name).stem)
    return stem[:80]


def _dest_name(image_name: str, prefix: str) -> str:
    digest = hashlib.md5(image_name.encode("utf-8")).hexdigest()[:6]
    return f"{prefix}_{_safe_stem(image_name)}_{digest}{Path(image_name).suffix.lower()}"


def _write_yaml(path: Path, root: Path, names: list[str], with_train: bool) -> None:
    payload = {
        "path": root.as_posix(),
        "val": "images/val",
        "names": {i: name for i, name in enumerate(names)},
    }
    if with_train:
        payload["train"] = "images/train"
    path.write_text(yaml.safe_dump(payload, allow_unicode=True, sort_keys=False),
                    encoding="utf-8")


def _write_list(path: Path, entries: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(entries) + ("\n" if entries else ""), encoding="utf-8")


def _write_image(z: zipfile.ZipFile, image_name: str, label_name: str,
                 image_dir: Path, label_dir: Path, prefix: str,
                 mapping: dict[int, int]) -> str | None:
    label_data = _remap_label(z.read(label_name), mapping)
    if not label_data.strip():
        return None
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    dest = _dest_name(image_name, prefix)
    (image_dir / dest).write_bytes(z.read(image_name))
    (label_dir / f"{Path(dest).stem}.txt").write_bytes(label_data)
    return dest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="外部 YOLO 数据集 -> 开放集 known/unknown")
    parser.add_argument("--zip", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--mode", default="eval", choices=["eval", "train"])
    parser.add_argument("--known", default="Brown Blight,Healthy,Helopeltis")
    parser.add_argument("--unknown", default="Gray Blight,Red Leaf Spot")
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--calib-ratio", type=float, default=0.5,
                        help="eval 模式下 known 的校准占比")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    zip_path = Path(args.zip)
    if not zip_path.is_file():
        print(f"[错误] zip 不存在：{zip_path}", file=sys.stderr)
        return 2
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    known_names = [canon(x) for x in args.known.split(",") if x.strip()]
    unknown_names = [canon(x) for x in args.unknown.split(",") if x.strip()]
    if set(known_names) & set(unknown_names):
        print("[错误] known 与 unknown 有重叠类别", file=sys.stderr)
        return 2

    with zipfile.ZipFile(zip_path) as z:
        yamls = [n for n in z.namelist() if n.lower().endswith("data.yaml")]
        if not yamls:
            print("[错误] zip 里没有 data.yaml", file=sys.stderr)
            return 2
        raw = yaml.safe_load(z.read(yamls[0]).decode("utf-8", errors="replace"))
        names = _names_from_yaml(raw)
        id_to_name = {i: canon(n) for i, n in enumerate(names)}
        name_to_id = {v: k for k, v in id_to_name.items()}
        for name in known_names + unknown_names:
            if name not in name_to_id:
                print(f"[错误] 数据集没有类别 {name}；可用：{sorted(name_to_id)}",
                      file=sys.stderr)
                return 2

        known_ids = {name_to_id[n] for n in known_names}
        unknown_ids = {name_to_id[n] for n in unknown_names}
        known_index = {n: i for i, n in enumerate(known_names)}
        unknown_index = {n: i for i, n in enumerate(unknown_names)}

        def role(classes: list[int]) -> str | None:
            unique = set(classes)
            if not unique:
                return None
            if unique <= known_ids:
                return "known"
            if unique <= unknown_ids:
                return "unknown"
            return None

        groups: dict[tuple, list[tuple[str, str]]] = defaultdict(list)
        skipped = Counter()
        for name in z.namelist():
            if "/images/" not in name or Path(name).suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            label_name = _label_path(name)
            classes = _read_classes(z, label_name)
            if not classes:
                skipped["empty_label"] += 1
                continue
            r = role(classes)
            if r is None:
                skipped["mixed_or_other"] += 1
                continue
            stem = Path(name).stem.split(".rf.")[0]
            groups[(r, tuple(sorted(set(classes))), stem)].append((name, label_name))

        # 每组保留一张（评估不能重复计增强副本）；文件最大者通常细节最完整
        best = {key: max(pairs, key=lambda p: len(z.read(p[0])))
                for key, pairs in groups.items()}

        # 同一张图被标成不同类别/不同角色（known vs unknown）时，直接丢弃：
        # 这类冲突无论留哪边都会污染评估。
        by_hash: dict[str, list[tuple]] = defaultdict(list)
        for key, (image_name, _label) in best.items():
            by_hash[hashlib.md5(z.read(image_name)).hexdigest()].append(key)
        bad: set[tuple] = set()
        for keys in by_hash.values():
            if len({(k[0], k[1]) for k in keys}) > 1:
                bad.update(keys)
        if bad:
            skipped["hash_conflict"] = len(bad)
            best = {k: v for k, v in best.items() if k not in bad}
            groups = {k: v for k, v in groups.items() if k not in bad}

        if args.mode == "eval":
            summary = _write_eval(z, out, best, groups, known_names, unknown_names,
                                  known_index, unknown_index, id_to_name, args)
        else:
            summary = _write_train(z, out, groups, known_names, unknown_names,
                                   known_index, unknown_index, id_to_name, args)
        summary["skipped"] = dict(skipped)
        (out / "manifest.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[完成] {json.dumps(summary, ensure_ascii=False)}")
        print(f"[输出] {out}")
    return 0


def _mapping_for(classes: Iterable[int], known_index: dict[str, int],
                 id_to_name: dict[int, str]) -> dict[int, int]:
    return {cid: known_index[id_to_name[cid]] for cid in classes}


def _write_eval(z, out: Path, best: dict, groups: dict,
                known_names: list[str], unknown_names: list[str],
                known_index: dict[str, int], unknown_index: dict[str, int],
                id_to_name: dict[int, str], args) -> dict:
    known_groups = {k: v for k, v in best.items() if k[0] == "known"}
    unknown_groups = {k: v for k, v in best.items() if k[0] == "unknown"}

    # known 按主类别分层，组级 50/50 分 calib/eval
    by_class: dict[str, list[tuple]] = defaultdict(list)
    for key in known_groups:
        by_class[id_to_name[key[1][0]]].append(key)
    calib_keys: set[tuple] = set()
    for name, keys in by_class.items():
        keys = list(keys)
        random.Random(f"{args.seed}:{name}").shuffle(keys)
        n = max(1, int(round(len(keys) * args.calib_ratio)))
        calib_keys.update(keys[:n])

    calib_entries, eval_entries = [], []
    for key, (image_name, label_name) in known_groups.items():
        classes = key[1]
        mapping = _mapping_for(classes, known_index, id_to_name)
        prefix = f"k{known_index[id_to_name[classes[0]]]}"
        dest = _write_image(z, image_name, label_name,
                            out / "known" / "images" / "val",
                            out / "known" / "labels" / "val",
                            prefix, mapping)
        if dest is None:
            continue
        rel = f"known/images/val/{dest}"
        (calib_entries if key in calib_keys else eval_entries).append(rel)

    for key, (image_name, label_name) in unknown_groups.items():
        cid = key[1][0]
        name = id_to_name[cid]
        _write_image(z, image_name, label_name,
                     out / "unknown" / "images" / "val",
                     out / "unknown" / "labels" / "val",
                     f"u{unknown_index[name]}", {cid: unknown_index[name]})

    _write_yaml(out / "data_known.yaml", out / "known", known_names, with_train=False)
    _write_yaml(out / "data_unknown.yaml", out / "unknown", unknown_names, with_train=False)
    _write_list(out / "known" / "eval_split" / "calib.txt", calib_entries)
    _write_list(out / "known" / "eval_split" / "eval.txt", eval_entries)
    return {
        "zip": str(args.zip),
        "mode": "eval",
        "known_names": known_names,
        "unknown_names": unknown_names,
        "known_images": len(calib_entries) + len(eval_entries),
        "unknown_images": len(unknown_groups),
        "known_calib": len(calib_entries),
        "known_eval": len(eval_entries),
    }


def _write_train(z, out: Path, groups: dict,
                 known_names: list[str], unknown_names: list[str],
                 known_index: dict[str, int], unknown_index: dict[str, int],
                 id_to_name: dict[int, str], args) -> dict:
    counts = Counter()
    for key, pairs in groups.items():
        role, classes, stem = key
        if role == "known":
            mapping = _mapping_for(classes, known_index, id_to_name)
            prefix = f"k{known_index[id_to_name[classes[0]]]}"
            # 同一源图的所有增强副本绑到同一侧，避免跨 split 泄漏
            is_val = random.Random(f"{args.seed}:{classes}:{stem}").random() < args.val_ratio
            for image_name, label_name in pairs:
                dest = _write_image(
                    z, image_name, label_name,
                    out / "known" / "images" / ("val" if is_val else "train"),
                    out / "known" / "labels" / ("val" if is_val else "train"),
                    prefix, mapping)
                if dest:
                    counts["val" if is_val else "train"] += 1
        else:
            # 未知侧只保留每张源图一张，避免增强副本放大指标
            image_name, label_name = max(pairs, key=lambda p: len(z.read(p[0])))
            cid = classes[0]
            name = id_to_name[cid]
            _write_image(z, image_name, label_name,
                         out / "unknown" / "images" / "val",
                         out / "unknown" / "labels" / "val",
                         f"u{unknown_index[name]}", {cid: unknown_index[name]})
            counts["unknown"] += 1

    _write_yaml(out / "data_known.yaml", out / "known", known_names, with_train=True)
    _write_yaml(out / "data_unknown.yaml", out / "unknown", unknown_names, with_train=False)
    return {
        "zip": str(args.zip),
        "mode": "train",
        "known_names": known_names,
        "unknown_names": unknown_names,
        "known_train": counts["train"],
        "known_val": counts["val"],
        "unknown_images": counts["unknown"],
    }


if __name__ == "__main__":
    raise SystemExit(main())

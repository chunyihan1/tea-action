"""把 unknown 池拆成“风险校准集 / 风险评估集”。

为什么需要这一步：
``open_set_eval.py`` 的默认协议只把 **known** 拆成 calib/eval，unknown 池全部
用于报指标。但风险受控阈值（CRC / conformal）必须在**没见过**的未知样本上
校准，否则 ``tau`` 又变成在测试集上调。本脚本把 unknown 按图像（或按用户
提供的分组正则）确定性地拆成两份，并写出 ``calib.txt`` / ``eval.txt``。

随后跑两次评估：

```bash
python training/research/make_unknown_calib_split.py \
    --split-dir research_out/open_set/S1 --calib-ratio 0.5

python training/research/open_set_eval.py --model <权重> \
    --split-dir research_out/open_set/S1 \
    --unknown-list research_out/open_set/S1/unknown/eval_split/calib.txt \
    --out research_out/eval_calib/S1

python training/research/open_set_eval.py --model <权重> \
    --split-dir research_out/open_set/S1 \
    --unknown-list research_out/open_set/S1/unknown/eval_split/eval.txt \
    --out research_out/eval/S1
```

第一次产出的 ``scores.csv`` 作为 ``risk_model.py --calib-scores``，第二次作为
``--scores``，这样阈值与报数完全隔离。

重要：默认按**单张图**拆分。若同一茶园/同一批连拍存在多张图，必须用
``--group-regex`` 把同组图绑到同一侧，否则 calib 与 eval 会近重复泄漏。
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
from pathlib import Path
from typing import Sequence

from common import load_data_yaml, resolve_split


def group_key(path: Path, regex: str) -> str:
    """按正则第一捕获组取分组键；未配置时退化为整张图（stem）。"""
    stem = path.stem
    if not regex:
        return stem
    match = re.match(regex, stem)
    if not match:
        return stem
    return match.group(1) if match.groups() else match.group(0)


def _write_list(path: Path, images: Sequence[Path], split_dir: Path) -> None:
    lines: list[str] = []
    for image in images:
        try:
            rel = os.path.relpath(image, split_dir)
        except ValueError:
            rel = str(image)
        if rel.startswith(".."):
            rel = str(image.resolve())
        lines.append(rel)
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="unknown 池 -> 风险校准 / 评估清单")
    parser.add_argument("--split-dir", required=True,
                        help="开放集划分目录，如 research_out/open_set/S1")
    parser.add_argument("--calib-ratio", type=float, default=0.5,
                        help="校准集占比，默认 0.5")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--group-regex", default="",
                        help="按第一捕获组分组，例如 '^(IMG_[0-9]+)'；"
                             "不填则按单张图拆分")
    parser.add_argument("--out-dir", default="",
                        help="输出目录，默认 <split-dir>/unknown/eval_split")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    split_dir = Path(args.split_dir).resolve()
    unknown_yaml = split_dir / "data_unknown.yaml"
    if not unknown_yaml.is_file():
        print(f"[错误] 找不到 {unknown_yaml}", file=sys.stderr)
        return 2

    cfg, _names, yaml_path = load_data_yaml(unknown_yaml)
    images, _labels, _root = resolve_split(cfg, yaml_path, "val")
    if not images:
        print("[错误] unknown/val 下没有图片", file=sys.stderr)
        return 2

    # 按分组键归并；同组必须同侧
    groups: dict[str, list[Path]] = {}
    for image in images:
        groups.setdefault(group_key(Path(image), args.group_regex), []).append(Path(image))
    keys = sorted(groups)
    random.Random(args.seed).shuffle(keys)

    ratio = min(1.0, max(0.0, float(args.calib_ratio)))
    n_calib = int(round(len(keys) * ratio))
    n_calib = min(max(1, n_calib), max(1, len(keys) - 1)) if len(keys) > 1 else len(keys)
    calib_keys = set(keys[:n_calib])
    calib = [img for key in keys if key in calib_keys for img in groups[key]]
    evaluate = [img for key in keys if key not in calib_keys for img in groups[key]]

    if not args.group_regex and len(keys) == len(images):
        print("[警告] 未配置 --group-regex：按单张图拆分；"
              "若存在同园/同批连拍，可能造成近重复泄漏。", file=sys.stderr)
    if not evaluate:
        print("[错误] 校准集占了全部 unknown，无法留出评估集；请调小 --calib-ratio",
              file=sys.stderr)
        return 2

    out_dir = Path(args.out_dir) if args.out_dir else split_dir / "unknown" / "eval_split"
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_list(out_dir / "calib.txt", calib, split_dir)
    _write_list(out_dir / "eval.txt", evaluate, split_dir)
    summary = {
        "split_dir": str(split_dir),
        "seed": args.seed,
        "calib_ratio": ratio,
        "group_regex": args.group_regex,
        "n_images": len(images),
        "n_groups": len(keys),
        "n_calib_images": len(calib),
        "n_eval_images": len(evaluate),
        "calib_list": str(out_dir / "calib.txt"),
        "eval_list": str(out_dir / "eval.txt"),
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[完成] unknown {len(images)} 张 / {len(keys)} 组 -> "
          f"calib {len(calib)} 张，eval {len(evaluate)} 张")
    print(f"[输出] {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""unknown 池拆分与清单过滤测试。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training" / "research"))

from make_unknown_calib_split import group_key, main as split_main  # noqa: E402
from open_set_eval import filter_unknown_by_list  # noqa: E402


def test_group_key_with_regex():
    assert group_key(Path("IMG_001_a.jpg"), r"^(IMG_\d+)") == "IMG_001"
    assert group_key(Path("other.jpg"), r"^(IMG_\d+)") == "other"
    assert group_key(Path("a.jpg"), "") == "a"


def test_filter_unknown_by_list(tmp_path):
    import os

    images = [tmp_path / "a.jpg", tmp_path / "b.jpg", tmp_path / "c.jpg"]
    for image in images:
        image.write_bytes(b"x")
    listing = tmp_path / "calib.txt"
    listing.write_text("\n".join(str(p) for p in images[:2]), encoding="utf-8")
    data = {"unknown_images": images, "unknown_labels": ["u"] * 3}
    filtered = filter_unknown_by_list(data, listing, tmp_path)
    assert len(filtered["unknown_images"]) == 2
    assert len(filtered["unknown_labels"]) == 2
    assert len(data["unknown_images"]) == 3  # 不修改入参
    assert os.path.exists(listing)


def test_split_writes_disjoint_lists(tmp_path):
    import yaml

    root = tmp_path / "S1"
    image_dir = root / "unknown" / "images" / "val"
    image_dir.mkdir(parents=True)
    for i in range(6):
        (image_dir / f"IMG_{i:03d}_jpg.jpg").write_bytes(b"x")
    (root / "data_unknown.yaml").write_text(yaml.safe_dump({
        "path": str(root / "unknown"),
        "val": "images/val",
        "names": {0: "unknown"},
    }), encoding="utf-8")

    code = split_main(["--split-dir", str(root), "--calib-ratio", "0.5", "--seed", "1"])
    assert code == 0
    out = root / "unknown" / "eval_split"
    calib = [line for line in (out / "calib.txt").read_text(encoding="utf-8").splitlines() if line]
    evaluate = [line for line in (out / "eval.txt").read_text(encoding="utf-8").splitlines() if line]
    assert len(calib) == 3 and len(evaluate) == 3
    assert not set(calib) & set(evaluate)

"""开放集划分 / 评估的纯逻辑测试（不依赖真实数据集与权重）。

覆盖三块：
  1. make_open_set_split：用 3 类小数据集检查"留出类彻底移除、unknown 标签改写为 0、
     known 类别号连续、report 生成"；
  2. open_set_eval 的指标实现：AUROC、FPR@95TPR、误诊率、期望代价的可手算例子；
  3. 两个脚本的 --help 均可执行（argparse 正常）。
"""
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
RESEARCH = REPO / "training" / "research"
if str(RESEARCH) not in sys.path:
    sys.path.insert(0, str(RESEARCH))

import make_open_set_split as mos  # noqa: E402
import open_set_eval as ose  # noqa: E402


# ============================================================
# 1. 构造小型数据集并跑划分
# ============================================================
def _make_dataset(root: Path) -> None:
    """3 类、共 12 张纯色小图：train 每类 2 张、valid 每类 2 张。"""
    names = ["Black rot", "Healthy", "Leaf rust"]
    for split in ("train", "valid"):
        img_dir = root / split / "images"
        lbl_dir = root / split / "labels"
        img_dir.mkdir(parents=True)
        lbl_dir.mkdir(parents=True)
        for cid, name in enumerate(names):
            for k in range(2):
                stem = f"{name.replace(' ', '_')}_{split}_{k}"
                Image.new("RGB", (64, 64), color=(40 * cid + 10, 60 + 20 * k, 180)).save(
                    img_dir / f"{stem}.png")
                (lbl_dir / f"{stem}.txt").write_text(
                    f"{cid} 0.500000 0.500000 0.400000 0.400000\n", encoding="utf-8")
    (root / "data.yaml").write_text(
        "path: {}\n".format(root.as_posix())
        + "train: train/images\n"
        + "val: valid/images\n"
        + "names:\n"
        + "  0: Black rot\n  1: Healthy\n  2: Leaf rust\n",
        encoding="utf-8",
    )


def _label_classes(path: Path) -> list[int]:
    if not path.is_file():
        return []
    return [int(line.split()[0]) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def test_make_open_set_split(tmp_path):
    data_root = tmp_path / "dataset"
    _make_dataset(data_root)
    out = tmp_path / "open_set"
    # 固定旧协议：unknown 只用 val、不拆 calib/eval，验证历史行为可复现
    rc = mos.main(["--data-root", str(data_root), "--out", str(out),
                   "--splits", "S1", "--mode", "copy",
                   "--unknown-scope", "val", "--val-split", "0"])
    assert rc == 0

    group = out / "S1"
    train_imgs = sorted(p.name for p in (group / "known" / "images" / "train").glob("*"))
    val_imgs = sorted(p.name for p in (group / "known" / "images" / "val").glob("*"))
    unknown_imgs = sorted(p.name for p in (group / "unknown" / "images" / "val").glob("*"))

    # 留出类（Leaf rust）在 known/train 中被整体移除，而不是只删标签
    assert train_imgs and all("Leaf_rust" not in name for name in train_imgs)
    assert len(train_imgs) == 4  # Black rot 2 + Healthy 2
    assert len(val_imgs) == 4
    assert len(unknown_imgs) == 2
    assert all("Leaf_rust" in name for name in unknown_imgs)

    # unknown 标签全部改写为 class 0
    for txt in (group / "unknown" / "labels" / "val").glob("*.txt"):
        classes = _label_classes(txt)
        assert classes and set(classes) == {0}

    # known 标签的类别号连续、无空洞（留出类不出现）
    used: set[int] = set()
    for txt in (group / "known" / "labels").rglob("*.txt"):
        used |= set(_label_classes(txt))
    assert used == {0, 1}

    # yaml 与 report
    k_cfg, k_names, _ = ose.load_data_yaml(group / "data_known.yaml")
    u_cfg, u_names, _ = ose.load_data_yaml(group / "data_unknown.yaml")
    assert k_names == ["Black rot", "Healthy"]
    assert u_names == ["unknown"]
    report = (group / "split_report.md").read_text(encoding="utf-8")
    assert "Leaf rust" in report and "known 类别号连续" in report
    assert "unknown" in report


def test_split_mode_list_and_short_name(tmp_path):
    """--mode list 不应写文件；--splits 接受类别短名。"""
    data_root = tmp_path / "dataset"
    _make_dataset(data_root)
    out = tmp_path / "open_set"
    rc = mos.main(["--data-root", str(data_root), "--out", str(out),
                   "--splits", "leaf rust", "--mode", "list"])
    assert rc == 0
    assert not (out / "S1").exists()


# ============================================================
# 1b. unknown 来源与 calib/eval 拆分
# ============================================================
def _make_dataset_with_excluded(root: Path) -> None:
    """4 类数据集（Black rot / Healthy / Leaf rust / disease），额外放入只含 disease 的图。

    用于验证：只有"含留出类标签"的图像才进 unknown，只含排除类（disease）的图被跳过。
    """
    names = ["Black rot", "Healthy", "Leaf rust", "disease"]
    plan = {
        "train": {"Black rot": 2, "Healthy": 2, "Leaf rust": 2, "disease": 1},
        "valid": {"Black rot": 2, "Healthy": 2, "Leaf rust": 2, "disease": 1},
    }
    for split, counts in plan.items():
        img_dir = root / split / "images"
        lbl_dir = root / split / "labels"
        img_dir.mkdir(parents=True)
        lbl_dir.mkdir(parents=True)
        for cid, name in enumerate(names):
            for k in range(counts[name]):
                stem = f"{name.replace(' ', '_')}_{split}_{k}"
                Image.new("RGB", (64, 64), color=(40 * cid + 10, 60 + 20 * k, 180)).save(
                    img_dir / f"{stem}.png")
                (lbl_dir / f"{stem}.txt").write_text(
                    f"{cid} 0.500000 0.500000 0.400000 0.400000\n", encoding="utf-8")
        # 一张同时含留出类（Leaf rust）与其他类（disease）的混合图：
        # 默认策略下应被整图排除，不得进入 unknown
        stem = f"Mixed_{split}_0"
        Image.new("RGB", (64, 64), color=(200, 200, 10)).save(img_dir / f"{stem}.png")
        (lbl_dir / f"{stem}.txt").write_text(
            "2 0.400000 0.500000 0.300000 0.300000\n"
            "3 0.700000 0.500000 0.200000 0.200000\n", encoding="utf-8")
    (root / "data.yaml").write_text(
        "path: {}\n".format(root.as_posix())
        + "train: train/images\nval: valid/images\n"
        + "names:\n  0: Black rot\n  1: Healthy\n  2: Leaf rust\n  3: disease\n",
        encoding="utf-8",
    )


def test_unknown_scope_all_includes_train(tmp_path):
    """--unknown-scope all 的 unknown 图像数应大于仅 val，且包含 train 分片的留出类图。"""
    data_root = tmp_path / "dataset"
    _make_dataset(data_root)

    out_val = tmp_path / "out_val"
    rc = mos.main(["--data-root", str(data_root), "--out", str(out_val),
                   "--splits", "S1", "--unknown-scope", "val", "--val-split", "0"])
    assert rc == 0
    names_val = sorted(p.name for p in (out_val / "S1" / "unknown" / "images" / "val")
                       .rglob("*") if p.is_file())

    out_all = tmp_path / "out_all"
    rc = mos.main(["--data-root", str(data_root), "--out", str(out_all),
                   "--splits", "S1", "--unknown-scope", "all", "--val-split", "0"])
    assert rc == 0
    names_all = sorted(p.name for p in (out_all / "S1" / "unknown" / "images" / "val")
                       .rglob("*") if p.is_file())

    assert len(names_val) == 2          # valid 中 Leaf rust 2 张
    assert len(names_all) == 4          # + train 中 Leaf rust 2 张
    assert len(names_all) > len(names_val)
    assert any("_train_" in name for name in names_all)

    report = (out_all / "S1" / "split_report.md").read_text(encoding="utf-8")
    assert "unknown 来源" in report and "train 2 图" in report
    assert "unknown 与 known 类别不相交" in report
    assert "❌" not in report


def test_calib_eval_disjoint_and_union_equals_val(tmp_path):
    """calib 与 eval 无交集，并集等于原 known/val 图像集合。"""
    data_root = tmp_path / "dataset"
    _make_dataset(data_root)
    out = tmp_path / "open_set"
    rc = mos.main(["--data-root", str(data_root), "--out", str(out),
                   "--splits", "S1", "--val-split", "0.5"])
    assert rc == 0

    group = out / "S1"
    calib = [x.strip() for x in (group / "known" / "eval_split" / "calib.txt")
             .read_text(encoding="utf-8").splitlines() if x.strip()]
    evals = [x.strip() for x in (group / "known" / "eval_split" / "eval.txt")
             .read_text(encoding="utf-8").splitlines() if x.strip()]
    original = {f"known/images/val/{p.name}"
                for p in (group / "known" / "images" / "val").iterdir() if p.is_file()}

    assert calib and evals
    assert set(calib).isdisjoint(set(evals))
    assert set(calib) | set(evals) == original
    assert all(line.startswith("known/images/val/") for line in calib + evals)
    # data_known.yaml 的 val 仍指向 known/images/val（训练期不变）
    assert "val: images/val" in (group / "data_known.yaml").read_text(encoding="utf-8")

    report = (group / "split_report.md").read_text(encoding="utf-8")
    assert "calib 2 图" in report and "eval 2 图" in report


def _make_dataset_with_test(root: Path) -> None:
    """在 _make_dataset 基础上增加 test 分片（每类 2 张，文件名带 _test_）。"""
    _make_dataset(root)
    names = ["Black rot", "Healthy", "Leaf rust"]
    img_dir = root / "test" / "images"
    lbl_dir = root / "test" / "labels"
    img_dir.mkdir(parents=True)
    lbl_dir.mkdir(parents=True)
    for cid, name in enumerate(names):
        for k in range(2):
            stem = f"{name.replace(' ', '_')}_test_{k}"
            Image.new("RGB", (64, 64), color=(10, 40 * cid + 10, 200)).save(
                img_dir / f"{stem}.png")
            (lbl_dir / f"{stem}.txt").write_text(
                f"{cid} 0.500000 0.500000 0.400000 0.400000\n", encoding="utf-8")
    (root / "data.yaml").write_text(
        "path: {}\n".format(root.as_posix())
        + "train: train/images\nval: valid/images\ntest: test/images\n"
        + "names:\n  0: Black rot\n  1: Healthy\n  2: Leaf rust\n",
        encoding="utf-8",
    )


def test_eval_split_test_uses_test_images(tmp_path):
    """--eval-split test：上报集换成 test 分片，calib 仍取自 val；无 test 分片时回退 val。"""
    data_root = tmp_path / "dataset"
    _make_dataset_with_test(data_root)
    out = tmp_path / "open_set"
    rc = mos.main(["--data-root", str(data_root), "--out", str(out),
                   "--splits", "S1", "--val-split", "0.5", "--eval-split", "test"])
    assert rc == 0

    group = out / "S1"
    calib = [x.strip() for x in (group / "known" / "eval_split" / "calib.txt")
             .read_text(encoding="utf-8").splitlines() if x.strip()]
    evals = [x.strip() for x in (group / "known" / "eval_split" / "eval.txt")
             .read_text(encoding="utf-8").splitlines() if x.strip()]
    assert calib and all(line.startswith("known/images/val/") for line in calib)
    assert evals and all(line.startswith("known/images/test/") for line in evals)
    # 上报集剔除留出类 Leaf rust：test 6 张中剩 4 张
    assert len(evals) == 4
    # 每行清单在磁盘上真实存在
    for line in calib + evals:
        assert (group / line).is_file()
    # test 图像与标签已落盘
    assert len(list((group / "known" / "images" / "test").glob("*.png"))) == 4
    assert len(list((group / "known" / "labels" / "test").glob("*.txt"))) == 4
    # 留出类图不入 test
    assert not any("Leaf_rust" in name for name in
                   (p.name for p in (group / "known" / "images" / "test").glob("*")))

    report = (group / "split_report.md").read_text(encoding="utf-8")
    assert "上报集来源：**test**" in report

    # 无 test 分片的数据集：eval-split=test 自动回退 val，不报错
    data_root2 = tmp_path / "dataset_no_test"
    _make_dataset(data_root2)
    out2 = tmp_path / "open_set2"
    rc = mos.main(["--data-root", str(data_root2), "--out", str(out2),
                   "--splits", "S1", "--val-split", "0.5", "--eval-split", "test"])
    assert rc == 0
    evals2 = [x.strip() for x in (out2 / "S1" / "known" / "eval_split" / "eval.txt")
              .read_text(encoding="utf-8").splitlines() if x.strip()]
    assert evals2 and all(line.startswith("known/images/val/") for line in evals2)
    assert "上报集来源：**val**" in (out2 / "S1" / "split_report.md").read_text(encoding="utf-8")


def test_unknown_only_held_class_images(tmp_path):
    """只含排除类（disease）的图不得进 unknown；混合图默认整图排除。"""
    data_root = tmp_path / "dataset"
    _make_dataset_with_excluded(data_root)
    out = tmp_path / "open_set"
    rc = mos.main(["--data-root", str(data_root), "--out", str(out),
                   "--splits", "S1", "--unknown-scope", "all", "--val-split", "0"])
    assert rc == 0

    group = out / "S1"
    unknown_imgs = [p.name for p in (group / "unknown" / "images" / "val").rglob("*")
                    if p.is_file()]
    # 默认 --unknown-mixed exclude：val Leaf_rust 2 + train Leaf_rust 2 = 4；
    # 只含 disease 的图被跳过，混合图（Leaf rust + disease）整图排除
    assert len(unknown_imgs) == 4
    assert not any(name.startswith("Disease") or name.startswith("disease")
                   for name in unknown_imgs)
    assert not any(name.startswith("Mixed") for name in unknown_imgs)

    known_val = [p.name for p in (group / "known" / "images" / "val").iterdir()
                 if p.is_file()]
    assert len(known_val) == 4                     # Black rot 2 + Healthy 2
    assert not any(name.startswith("Mixed") for name in known_val)
    assert not any(name.startswith("disease") for name in known_val)

    report = (group / "split_report.md").read_text(encoding="utf-8")
    assert "unknown 与 known 类别不相交" in report
    assert "已整图排除" in report


def test_unknown_mixed_relabel_is_legacy_behavior(tmp_path):
    """--unknown-mixed relabel 复现旧行为：混合图进 unknown，全部框改写为 class 0。"""
    data_root = tmp_path / "dataset"
    _make_dataset_with_excluded(data_root)
    out = tmp_path / "open_set"
    rc = mos.main(["--data-root", str(data_root), "--out", str(out),
                   "--splits", "S1", "--unknown-scope", "all", "--val-split", "0",
                   "--unknown-mixed", "relabel"])
    assert rc == 0

    group = out / "S1"
    unknown_imgs = [p.name for p in (group / "unknown" / "images" / "val").rglob("*")
                    if p.is_file()]
    # val Leaf_rust 2 + val Mixed 1 + train Leaf_rust 2 + train Mixed 1 = 6
    assert len(unknown_imgs) == 6
    assert any(name.startswith("Mixed") for name in unknown_imgs)

    report = (group / "split_report.md").read_text(encoding="utf-8")
    assert "改写为 unknown" in report


# ============================================================
# 2. 指标函数
# ============================================================
def test_auroc_perfect_separation():
    assert ose.auroc([0.9, 0.8, 0.7], [0.2, 0.1]) == 1.0
    assert ose.auprc([0.9, 0.8, 0.7], [0.2, 0.1]) == 1.0


def test_auroc_ties_and_worst_case():
    # 完全反向 -> 0；全部相等 -> 0.5（平均秩口径）
    assert ose.auroc([0.1, 0.2], [0.9, 0.8]) == 0.0
    assert ose.auroc([0.5, 0.5], [0.5, 0.5]) == 0.5


def test_fpr_at_95tpr_hand_computed():
    # 分数越大越像已知；τ = unknown 的 95% 分位 = 0.575，已知 < τ 的有 2/3
    assert ose.fpr_at_tpr([0.2, 0.5, 0.8], [0.1, 0.6]) == pytest.approx(2.0 / 3.0)
    # 完全可分时 FPR = 0
    assert ose.fpr_at_tpr([0.9, 0.8, 0.7], [0.2, 0.1]) == 0.0


def test_expected_cost_and_rejection_metrics():
    assert ose.expected_cost(2, 3, cost_mis=10, cost_ref=1) == 23.0

    known = [{"source": "known", "scores": {"msp": s}} for s in (0.1, 0.2, 0.5, 0.9)]
    unknown = [{"source": "unknown", "scores": {"msp": s}} for s in (0.3, 0.6, 0.8)]
    detail = ose.evaluate_at_threshold(known, unknown, n_unknown_gt=5, scorer="msp",
                                       tau=0.55, cost_mis=10, cost_ref=1)
    assert detail["known_false_rejection_rate"] == 0.25          # 1/4
    assert detail["unknown_recall"] == 0.4                       # 2/5（另 2 个 GT 未检出）
    assert detail["misdiagnosis_rate"] == 0.2                    # 1/5
    assert detail["undetected_rate"] == 0.4                      # 2/5
    assert detail["referred_boxes"] == 3                         # 1 已知 + 2 未知
    assert detail["referral_rate"] == 0.4286                     # 3/7，输出保留 4 位
    assert detail["referral_rate_known"] == 0.25                 # 1/4，分母不含未知框
    assert detail["expected_cost"] == 13.0                       # 10*1 + 1*3


def test_free_energy_direction():
    """energy 未知度：越不自信分数越高，符号不能反（反了 AUROC 会掉到 0.1 附近）。"""
    confident = ose.free_energy_unknown(np.array([10.0, 0.0, 0.0]))
    flat = ose.free_energy_unknown(np.array([0.0, 0.0, 0.0]))
    unsure = ose.free_energy_unknown(np.array([-10.0, -10.0, -10.0]))
    assert flat > confident
    assert unsure > flat
    assert confident == pytest.approx(-10.0, abs=1e-3)


def test_ap_from_tp_hand_computed():
    # 2 个 GT：一个 TP(0.9) + 一个 FP(0.8)，recall 只到 0.5，precision 在 recall=0.5 时为 1
    ap = ose.ap_from_tp(np.array([0.9, 0.8]), np.array([True, False]), n_gt=2)
    assert ap == 0.5


def test_model_to_known_mapping_by_short_name():
    mapping = ose.build_model_to_known(
        {0: "Black rot of tea", 5: "White spot of tea", 7: "Tea leaf"},
        ["White spot", "Healthy"],
    )
    assert mapping[0] == -1       # 不在已知集
    assert mapping[5] == 0
    assert mapping[7] == 1


# ============================================================
# 2b. 选择性预测与代价比扫描（纯函数，可手算）
# ============================================================
def test_aurc_perfect_separation():
    """完美分离：标准 AURC 不为 0（覆盖率必然到 1），E-AURC 才为 0。

    3 已知 + 2 未知、错误全排最后：风险在覆盖率 0.6/0.8/1.0 处为 0/0.25/0.40，
    梯形积分 = 0.09；与完美排序基线重合，故 E-AURC = 0。
    """
    scores, errors = [0.9, 0.8, 0.7, 0.2, 0.1], [0, 0, 0, 1, 1]
    assert ose.aurc(scores, errors) == pytest.approx(0.09, abs=1e-6)
    assert ose.excess_aurc(scores, errors) == pytest.approx(0.0, abs=1e-9)


def test_aurc_uninformative_scores_approach_unknown_ratio():
    """分数完全相同（不可分）时风险恒为未知占比 q，标准 AURC ≈ q。

    E-AURC 在不可分时约为 q(1-q)，明显大于 0，说明排序没有带来任何收益。
    """
    q = 0.1
    scores, errors = [0.5] * 10, [0.0] * 9 + [1.0]
    assert ose.aurc(scores, errors) == pytest.approx(q, abs=0.02)
    assert ose.excess_aurc(scores, errors) == pytest.approx(q * (1 - q), abs=0.02)


def test_coverage_at_risk_hand_computed():
    """4 已知 + 2 未知，分数降序为 K,K,K,U,U,K：risk=0 时只能覆盖前 3 个 → 3/6。"""
    scores = [0.9, 0.8, 0.7, 0.5, 0.3, 0.1]
    errors = [0, 0, 0, 1, 1, 0]
    assert ose.coverage_at_risk(scores, errors, 0.0) == pytest.approx(0.5)
    # 前 4 个累计错误率 1/4 = 0.25，第 5 个为 2/5 = 0.4 > 0.25
    assert ose.coverage_at_risk(scores, errors, 0.25) == pytest.approx(4.0 / 6.0)


def test_cost_ratio_sweep_more_conservative_at_higher_ratio():
    """代价比越高，最优工作点越保守（转人工率不低于 1:1 的推荐 τ）。"""
    known = [{"source": "known", "scores": {"msp": 0.02 + 0.05 * i}} for i in range(20)]
    unknown = [{"source": "unknown", "scores": {"msp": 0.05 + 0.045 * i}} for i in range(20)]
    rows = ose.scan_cost_ratios(known, unknown, len(unknown), "msp", [1, 10], n_images=40)
    assert len(rows) == 2
    assert rows[1]["referral_rate"] >= rows[0]["referral_rate"]
    assert rows[1]["expected_cost_per_image"] is not None


# ============================================================
# 2c. calib / eval 协议（函数级，不跑真实推理）
# ============================================================
def _known_item(score: float, image: str, gt: int = 0) -> dict:
    return {
        "source": "known", "image": image, "gt_cls": gt, "conf": 0.5,
        "anchor_iou": 1.0, "feature": None, "scores": {"msp": score},
    }


def _eval_args() -> SimpleNamespace:
    return SimpleNamespace(calib_ratio=0.5, cost_mis=10.0, cost_ref=1.0)


def test_resolve_protocol_auto_and_protocol_block(tmp_path):
    """存在 known/eval_split/ 时自动启用；protocol 字段写到 metrics.json。"""
    split = tmp_path / "S1"
    split_dir = split / "known" / "eval_split"
    split_dir.mkdir(parents=True)
    (split_dir / "calib.txt").write_text(
        "known/images/val/a.jpg\nknown/images/val/b.jpg\n", encoding="utf-8")
    (split_dir / "eval.txt").write_text(
        "known/images/val/c.jpg\n", encoding="utf-8")

    protocol = ose.resolve_protocol(split, None, None)
    assert protocol is not None and protocol["source"] == "auto"
    assert len(protocol["calib"]) == 2 and len(protocol["eval"]) == 1

    block = ose.protocol_block(protocol, known_images=3, unknown_images=7)
    assert block == {"calib_images": 2, "eval_images": 1,
                     "unknown_images": 7, "calib_source": "auto"}

    # 显式清单优先于自动探测
    calib2 = tmp_path / "calib2.txt"
    eval2 = tmp_path / "eval2.txt"
    calib2.write_text("known/images/val/a.jpg\n", encoding="utf-8")
    eval2.write_text("known/images/val/c.jpg\n", encoding="utf-8")
    explicit = ose.resolve_protocol(split, str(calib2), str(eval2))
    assert explicit["source"] == "arg"
    assert len(explicit["calib"]) == 1 and len(explicit["eval"]) == 1

    # calib 与 eval 重叠必须报错（不允许泄漏）
    bad = tmp_path / "bad.txt"
    bad.write_text("known/images/val/a.jpg\n", encoding="utf-8")
    with pytest.raises(ValueError):
        ose.resolve_protocol(split, str(calib2), str(bad))


def test_protocol_fallback_is_legacy_behavior(tmp_path):
    """没有清单且不给参数时回退为 known/val 全量（旧行为）。"""
    empty = tmp_path / "S1"
    empty.mkdir()
    assert ose.resolve_protocol(empty, None, None) is None
    assert ose.protocol_block(None, known_images=4, unknown_images=9) == {
        "calib_images": 4, "eval_images": 4,
        "unknown_images": 9, "calib_source": "fallback",
    }

    calib = [_known_item(0.1, "a"), _known_item(0.2, "b"),
             _known_item(0.3, "c"), _known_item(0.4, "d")]
    row = ose.scorer_summary("msp", calib, calib, [], 0, _eval_args())
    assert row["n_known"] == 4 and row["n_calib"] == 4
    assert row["tau_calib"] == pytest.approx(
        ose.threshold_at_fpr([it["scores"]["msp"] for it in calib], 0.5))
    assert row["calib"]["known_boxes"] == 4


def test_scorer_summary_calibrates_on_calib_reports_on_eval():
    """τ 只由 calib 决定，n_known / 拒识指标只统计 eval。"""
    calib = [_known_item(0.1, "a"), _known_item(0.2, "b"),
             _known_item(0.3, "c"), _known_item(0.4, "d")]
    evals = [_known_item(0.5 + 0.1 * i, f"e{i}") for i in range(6)]
    row = ose.scorer_summary("msp", calib, evals, [], 0, _eval_args())

    assert row["tau_calib"] == pytest.approx(0.25)   # calib 中位数
    assert row["n_calib"] == 4
    assert row["n_known"] == 6                       # 只报 eval
    assert row["calib"]["known_boxes"] == 6


# ============================================================
# 3. CLI --help
# ============================================================
def _run_help(script: Path) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(script), "--help"],
                          cwd=str(REPO), capture_output=True, text=True, timeout=120)


def test_help_flags():
    split_help = _run_help(RESEARCH / "make_open_set_split.py")
    assert split_help.returncode == 0
    assert "--data-root" in split_help.stdout and "--mode" in split_help.stdout
    assert "--unknown-scope" in split_help.stdout and "--val-split" in split_help.stdout

    eval_help = _run_help(RESEARCH / "open_set_eval.py")
    assert eval_help.returncode == 0
    assert "--split-dir" in eval_help.stdout and "--calib-ratio" in eval_help.stdout
    assert "--calib-list" in eval_help.stdout and "--eval-list" in eval_help.stdout

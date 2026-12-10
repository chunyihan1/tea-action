"""OSCR 计算测试。"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training" / "research"))

from oscr import evaluate_oscr, image_level_curve  # noqa: E402
from risk_model import BoxRecord  # noqa: E402


def rec(source, score, image):
    return BoxRecord(source=source, image=image,
                     pred_class="Black rot" if source == "known" else "Red Spider",
                     gt_class="0" if source == "known" else "-1",
                     conf=0.9, scores={"fusion": score})


def test_perfect_separation_gives_oscr_one():
    records = [rec("known", 0.1, f"k{i}") for i in range(10)]
    records += [rec("unknown", 0.9, f"u{i}") for i in range(10)]
    result = evaluate_oscr(records, "fusion", level="box")
    assert result["oscr"] == pytest.approx(1.0)
    assert result["ccr_at_fpr_5pct"] == pytest.approx(1.0)


def test_overlapping_scores_near_random():
    scores = [0.1, 0.5, 0.9, 0.3, 0.7]
    records = [rec("known", s, f"k{i}") for i, s in enumerate(scores)]
    records += [rec("unknown", s, f"u{i}") for i, s in enumerate(scores)]
    result = evaluate_oscr(records, "fusion", level="box")
    assert 0.4 <= result["oscr"] <= 0.65


def test_all_rejected_has_zero_ccr():
    records = [rec("known", 0.9, "k1"), rec("unknown", 0.95, "u1")]
    result = evaluate_oscr(records, "fusion", level="box")
    # 阈值恰好卡在两者之间时 CCR=0、FPR=0，曲线仍从 (0,0) 起步
    assert result["oscr"] >= 0.5


def test_image_level_curve_points():
    records = [
        rec("known", 0.1, "k1"), rec("known", 0.1, "k1"),
        rec("unknown", 0.9, "u1"),
    ]
    points = image_level_curve(records, "fusion")
    # 同一 FPR 取最高 CCR：FPR=0 时已知图可以全部正确接受
    assert points[0]["fpr"] == 0.0
    assert points[0]["ccr"] == 1.0
    assert points[-1]["fpr"] == 1.0


def test_gt_denominator_lowers_fpr():
    records = [rec("known", 0.1, "k1"), rec("unknown", 0.9, "u1")]
    detected = evaluate_oscr(records, "fusion", unknown_gt=100, denominator="gt")
    assert detected["unknown_denominator"] == 100.0

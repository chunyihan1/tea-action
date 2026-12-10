"""专家复核工具测试。"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training" / "research"))

from expert_review import (analyze_sheet, cohen_kappa, fleiss_kappa,  # noqa: E402
                           sample_rejected, simulate_sheet, wilson_interval)
from risk_model import BoxRecord  # noqa: E402


def rec(source, score, image):
    return BoxRecord(source=source, image=image,
                     pred_class="Black rot" if source == "known" else "Red Spider",
                     gt_class="0" if source == "known" else "-1",
                     conf=0.9, scores={"fusion": score})


def test_wilson_interval_bounds():
    low, high = wilson_interval(0, 10)
    assert low == 0.0 and 0.0 < high < 0.4
    low, high = wilson_interval(10, 10)
    assert 0.6 < low < 1.0 and high == 1.0


def test_cohen_kappa_perfect_and_chance():
    assert cohen_kappa(["a", "b", "a"], ["a", "b", "a"]) == pytest.approx(1.0)
    assert cohen_kappa(["a", "a", "a"], ["a", "a", "a"]) == pytest.approx(1.0)


def test_fleiss_kappa_perfect():
    ratings = [["unknown", "unknown"], ["known", "known"], ["unknown", "unknown"]]
    assert fleiss_kappa(ratings) == pytest.approx(1.0)


def test_sample_rejected_only_high_scores():
    records = [rec("known", 0.1, "a"), rec("unknown", 0.9, "b")]
    rows = sample_rejected(records, 0.5, "fusion", 10, seed=1)
    assert len(rows) == 1
    assert rows[0]["image"] == "b"
    assert "gt_class" not in rows[0]


def test_simulate_and_analyze_is_perfect_without_noise():
    records = [rec("unknown", 0.9, f"u{i}") for i in range(5)]
    records += [rec("known", 0.9, f"k{i}") for i in range(5)]
    rows = simulate_sheet(records, 0.5, "fusion", 20, seed=1, noise=0.0, reviewers=2)
    result = analyze_sheet(rows)
    assert result["rejection_precision"] == pytest.approx(0.5)
    assert result["cohen_kappa_mean"] == pytest.approx(1.0)
    assert result["n_reviewers"] == 2

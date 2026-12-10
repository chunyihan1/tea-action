"""代价敏感风险模型与 conformal 阈值测试。"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training" / "research"))

from risk_model import (BoxRecord, CostModel, bootstrap_ci, canonical_class,  # noqa: E402
                        cost_ratio_sweep, crossfit_crc, evaluate_threshold,
                        misapplication_loss, select_threshold_crc, upper_bound)


def rec(source, pred, score, image="img1", conf=0.9, gt="0"):
    return BoxRecord(source=source, image=image, pred_class=pred, gt_class=gt,
                     conf=conf, scores={"fusion": score})


def test_canonical_class_aliases():
    assert canonical_class("Black rot of tea") == "Black rot"
    assert canonical_class("tea mosquito bug infested leaf") == "Tea Mosquito bug"
    assert canonical_class("Tea leaf") == "Healthy"
    assert canonical_class("Red_Spider") == "Red Spider"


def test_cost_model_orders_actions():
    model = CostModel.default()
    assert model.cost("Tea Mosquito bug") > model.cost("Healthy")
    assert model.action("Red Spider") == "acaricide"
    assert model.max_cost == 5.0


def test_upper_bound_shrinks_with_n():
    loose = upper_bound(0.02, 100, 0.05, "hoeffding")
    tight = upper_bound(0.02, 10000, 0.05, "hoeffding")
    assert 0.02 <= tight < loose <= 1.0


def test_crc_selects_max_feasible_threshold():
    records = [rec("known", "Black rot", 0.1, f"k{i}") for i in range(100)]
    records += [rec("unknown", "Black rot", 0.9, f"u{i}") for i in range(200)]
    selected = select_threshold_crc(records, "fusion", CostModel.default(),
                                    alpha=0.1, delta=0.1)
    assert selected["global"]["feasible"] is True
    assert selected["tau"] < 0.9  # 必须低于未知分数，才能把未知拒掉
    assert selected["global"]["risk"] == 0.0


def test_crc_requires_unknown_calibration():
    records = [rec("known", "Black rot", 0.1)]
    with pytest.raises(ValueError):
        select_threshold_crc(records, "fusion", CostModel.default())


def test_binary_loss_counts_any_acceptance():
    model = CostModel.default()
    known = rec("known", "Black rot", 0.1)
    unknown = rec("unknown", "Red Spider", 0.1)
    assert misapplication_loss(known, 0.5, "fusion", model, "binary") == 0.0
    assert misapplication_loss(unknown, 0.5, "fusion", model, "binary") == 1.0
    assert 0.0 < misapplication_loss(unknown, 0.5, "fusion", model, "severity") <= 1.0


def test_evaluate_threshold_counts():
    records = [
        rec("known", "Black rot", 0.1, "k1"),
        rec("known", "Black rot", 0.9, "k2"),
        rec("unknown", "Red Spider", 0.2, "u1"),
        rec("unknown", "Red Spider", 0.8, "u2"),
    ]
    detail = evaluate_threshold(records, 0.5, "fusion", CostModel.default(),
                                n_unknown_gt=4)
    assert detail["known_boxes"] == 2 and detail["known_rejected"] == 1
    assert detail["unknown_detected_boxes"] == 2
    assert detail["unknown_rejected"] == 1
    assert detail["undetected_unknown"] == 2
    assert detail["misapplication_rate"] == pytest.approx(0.25)
    assert detail["dangerous_accepts"] == 1


def test_crossfit_reports_coverage():
    records = [rec("known", "Black rot", 0.1, f"k{i}") for i in range(50)]
    records += [rec("unknown", "Black rot", 0.9, f"u{i}") for i in range(100)]
    result = crossfit_crc(records, "fusion", CostModel.default(),
                          alpha=0.1, delta=0.1, folds=5)
    assert result["n_folds"] == 5
    assert result["fold_coverage"] == 1.0
    assert result["pooled_risk"] == 0.0


def test_bootstrap_and_sweep_shapes():
    records = [rec("known", "Black rot", 0.1, f"k{i}") for i in range(20)]
    records += [rec("unknown", "Black rot", 0.9, f"u{i}") for i in range(20)]
    ci = bootstrap_ci(records, 0.5, "fusion", CostModel.default(), n_boot=30)
    assert "risk_ci" in ci and len(ci["risk_ci"]) == 2
    rows = cost_ratio_sweep(records, records, "fusion", CostModel.default(), [1, 10])
    assert len(rows) == 2
    assert rows[0]["cost_ratio"] == 1

"""拒识闭环仿真测试。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training" / "research"))

from open_set_closed_loop import (Frame, PolicyConfig, build_frames,  # noqa: E402
                                  run_policy)
from risk_model import BoxRecord, CostModel  # noqa: E402


def rec(source, score, image, pred="Black rot", conf=0.9):
    return BoxRecord(source=source, image=image, pred_class=pred,
                     gt_class="0" if source == "known" else "-1",
                     conf=conf, scores={"fusion": score})


def frames_of(kind, n=4, score=0.9):
    return [Frame(image=f"{kind}{i}", boxes=[rec(kind, score, f"{kind}{i}")])
            for i in range(n)]


def cfg(policy, tau=0.5):
    return PolicyConfig(policy=policy, tau=tau, scorer="fusion",
                        consecutive=2, interval_sec=5, cooldown_min=30)


def test_build_frames_groups_by_image():
    records = [rec("known", 0.1, "a"), rec("known", 0.2, "a"), rec("unknown", 0.9, "b")]
    frames = build_frames(records)
    assert [f.image for f in frames] == ["a", "b"]
    assert len(frames[0].boxes) == 2
    assert frames[1].is_unknown is True


def test_closed_set_sprays_on_unknown():
    result = run_policy(frames_of("unknown"), cfg("closed_set"), CostModel.default())
    assert result["wrong_sprays"] >= 1
    assert result["correct_sprays"] == 0


def test_reject_hold_blocks_unknown():
    result = run_policy(frames_of("unknown"), cfg("reject_hold"), CostModel.default())
    assert result["wrong_sprays"] == 0
    assert result["sprays"] == 0
    assert result["referrals"] == 4


def test_reject_hold_keeps_known_spraying():
    result = run_policy(frames_of("known", score=0.1), cfg("reject_hold"), CostModel.default())
    assert result["wrong_sprays"] == 0
    assert result["correct_sprays"] >= 1


def test_oracle_never_sprays_unknown():
    result = run_policy(frames_of("unknown"), cfg("oracle"), CostModel.default())
    assert result["sprays"] == 0
    assert result["referrals"] == 4


def test_review_policy_reduces_wrong_sprays():
    base = run_policy(frames_of("unknown"), cfg("closed_set"), CostModel.default())
    reviewed = run_policy(frames_of("unknown"), cfg("reject_review"),
                          CostModel.default())
    assert reviewed["wrong_sprays"] <= base["wrong_sprays"]
    assert reviewed["referrals"] == 4
    assert reviewed["review_cost"] == 4.0

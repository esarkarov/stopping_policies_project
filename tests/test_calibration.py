import numpy as np
import pytest

from src.calibration import (
    auroc,
    bin_table,
    brier,
    confusion,
    constant_metrics,
    ece,
    flag_quality_table,
    replay_index,
    step_frame,
    summary_table,
    to_matrices,
)
from tests.helpers import make_traj


def arr(*values):
    return np.array(values, dtype=float)


def test_perfect_signal():
    p, y = arr(0.9, 0.8, 0.2, 0.1), arr(1, 1, 0, 0)
    assert auroc(p, y) == 1.0
    assert brier(p, y) == pytest.approx(0.025)
    assert ece(p, y) == pytest.approx(0.15)


def test_constant_signal():
    p, y = arr(0.5, 0.5, 0.5, 0.5), arr(1, 0, 1, 0)
    assert auroc(p, y) == 0.5
    assert brier(p, y) == pytest.approx(0.25)
    assert ece(p, y) == pytest.approx(0.0)


def test_inverted_signal():
    p, y = arr(0.1, 0.2, 0.8, 0.9), arr(1, 1, 0, 0)
    assert auroc(p, y) == 0.0
    assert brier(p, y) == pytest.approx(0.725)
    assert ece(p, y) == pytest.approx(0.85)


def test_auroc_counts_ties_as_half_and_needs_both_classes():
    assert auroc(arr(0.5, 0.5), arr(1, 0)) == 0.5
    assert np.isnan(auroc(arr(0.2, 0.7), arr(1, 1)))


def test_probability_one_falls_in_the_last_bin():
    table = bin_table(arr(1.0, 0.95, 0.05), arr(1, 0, 0))
    assert list(table["n"]) == [1, 0, 0, 0, 0, 0, 0, 0, 0, 2]
    assert table.loc[9, "mean_p_yes"] == pytest.approx(0.975)
    assert table.loc[9, "observed_rate"] == pytest.approx(0.5)
    assert np.isnan(table.loc[4, "mean_p_yes"])


def test_ece_is_the_weighted_gap_of_the_bin_table():
    p, y = arr(0.9, 0.85, 0.1, 0.15, 0.12), arr(1, 0, 0, 1, 0)
    table = bin_table(p, y).dropna()
    weighted = (table["n"] * (table["mean_p_yes"] - table["observed_rate"]).abs()).sum() / len(p)
    assert ece(p, y) == pytest.approx(weighted)


def test_confusion_and_constant_reference():
    counts = confusion(arr(1, 1, 0, 0, 0), arr(1, 0, 1, 0, 0))
    assert (counts["tp"], counts["fp"], counts["fn"], counts["tn"]) == (1, 1, 1, 2)
    assert counts["precision"] == 0.5
    assert counts["recall"] == 0.5
    assert counts["share_yes"] == pytest.approx(0.4)
    assert counts["base_rate"] == pytest.approx(0.4)
    assert np.isnan(confusion(arr(0, 0), arr(1, 0))["precision"])
    reference = constant_metrics(arr(1, 0, 0, 0))
    assert reference["base_rate"] == 0.25
    assert reference["brier"] == pytest.approx(0.1875)


def make_replay(trajectories, p_yes):
    return replay_index(
        [{"id": t["id"], "steps": [{"step": i + 1, "p_yes": p, "matches_stored": True} for i, p in enumerate(values)]} for t, values in zip(trajectories, p_yes)]
    )


def test_step_frame_labels_follow_the_draft_and_the_retrieved_passages():
    traj = make_traj(["Rome", "paris", "Paris"], retrieved=[["g1", "x"], ["x", "y"], ["g2", "z"]], p1=[False, False, True])
    frame = step_frame([traj], make_replay([traj], [[0.1, 0.2, 0.9]]))
    assert list(frame["em"]) == [False, True, True]
    assert list(frame["all_gold"]) == [False, False, True]
    assert list(frame["yes"]) == [False, False, True]
    assert list(frame["p_yes"]) == [0.1, 0.2, 0.9]


def test_step_frame_uses_aliases():
    traj = make_traj(["The City of Light"], aliases=["City of Light"])
    assert bool(step_frame([traj])["em"].iloc[0])


def test_step_frame_rejects_misaligned_replay():
    traj = make_traj(["a", "b"])
    replay = replay_index([{"id": "q1", "steps": [{"step": 1, "p_yes": 0.1, "matches_stored": True}]}])
    with pytest.raises(ValueError, match="q1"):
        step_frame([traj], replay)


def test_replay_index_rejects_duplicates():
    with pytest.raises(ValueError, match="q1"):
        replay_index([{"id": "q1", "steps": []}, {"id": "q1", "steps": []}])


def small_matrices():
    trajectories = [
        make_traj(["Rome", "Paris", "Paris"], p1=[False, True, True], retrieved=[["g1", "x"], ["g2", "y"], ["z", "w"]], qid=f"q{i}")
        for i in range(6)
    ]
    p_yes = [[0.1, 0.9, 0.8]] * 6
    return to_matrices(step_frame(trajectories, make_replay(trajectories, p_yes)))


def test_summary_table_rows_and_values():
    summary = summary_table(small_matrices(), n_boot=50, seed=1)
    assert set(summary["signal"]) == {"base_rate", "p_yes", "stored_verdict"}
    row = summary[(summary["label"] == "em") & (summary["signal"] == "p_yes")].iloc[0]
    assert row["auroc"] == 1.0
    assert row["n_questions"] == 6 and row["n_steps"] == 18
    assert row["replay_mismatch"] == 0.0
    verdict = summary[(summary["label"] == "em") & (summary["signal"] == "stored_verdict")].iloc[0]
    assert (verdict["tp"], verdict["fp"], verdict["fn"], verdict["tn"]) == (12, 0, 0, 6)
    base = summary[(summary["label"] == "em") & (summary["signal"] == "base_rate")].iloc[0]
    assert base["base_rate"] == pytest.approx(2 / 3)


def test_summary_table_is_deterministic():
    first = summary_table(small_matrices(), n_boot=50, seed=3)
    second = summary_table(small_matrices(), n_boot=50, seed=3)
    assert first.equals(second)


def test_flag_quality_has_one_row_per_step_and_a_total():
    flags = flag_quality_table(small_matrices(), n_boot=50, seed=1)
    part = flags[flags["label"] == "em"]
    assert list(part["step"]) == ["1", "2", "3", "all"]
    total = part[part["step"] == "all"].iloc[0]
    assert total["n_steps"] == 18
    assert total["precision"] == 1.0 and total["recall"] == 1.0
    first = part[part["step"] == "1"].iloc[0]
    assert np.isnan(first["precision"])

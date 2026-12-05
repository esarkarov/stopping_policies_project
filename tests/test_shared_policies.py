import pytest

from src.evaluate import error_table, evaluate
from src.shared_analysis import evaluate_shared, with_plain_baseline
from src.shared_policies import SHARED_POLICIES, plain_calls, shared_policy_cost, shared_stop_step
from tests.shared_helpers import make_shared_traj


def stop(policy, traj, correct=(False,) * 5, f1=(0.0,) * 5):
    return shared_stop_step(policy, traj, list(correct), list(f1))


def test_policy_set():
    assert SHARED_POLICIES == ("P0_k1", "P0_k2", "P0_k3", "P0_k4", "P0_k5", "P1S", "P2", "Oracle")


def test_stop_rules():
    traj = make_shared_traj(["A", "B", "C", "C", "D"], p1=[False, False, True, False, True])
    assert [stop(f"P0_k{k}", traj) for k in (1, 3, 5)] == [1, 3, 5]
    assert stop("P1S", traj) == 3
    assert stop("P2", traj) == 4
    assert stop("Oracle", traj, correct=(False, True, True, False, False)) == 2
    assert stop("Oracle", traj, f1=(0.0, 0.2, 0.5, 0.5, 0.1)) == 3
    never = make_shared_traj(list("abcde"))
    assert stop("P1S", never) == 5 and stop("P2", never) == 5


def test_frozen_only_policies_are_rejected():
    traj = make_shared_traj(list("abcde"))
    for policy in ("P1", "P3", "P1_min2"):
        with pytest.raises(ValueError):
            stop(policy, traj)
        with pytest.raises(ValueError):
            shared_policy_cost(policy, traj, 2)


def test_hand_computed_costs():
    traj = make_shared_traj(list("abcde"))
    query, combined = 11, 27
    assert shared_policy_cost("P0_k1", traj, 1) == {"calls": 2, "tokens": query + combined}
    assert shared_policy_cost("P0_k3", traj, 3) == {"calls": 4, "tokens": 3 * query + combined}
    assert shared_policy_cost("Oracle", traj, 2) == {"calls": 3, "tokens": 2 * query + combined}
    assert shared_policy_cost("P1S", traj, 3) == {"calls": 6, "tokens": 3 * query + 3 * combined}
    assert shared_policy_cost("P2", traj, 3) == shared_policy_cost("P1S", traj, 3)


def test_retry_is_charged_to_every_policy():
    traj = make_shared_traj(list("abcde"))
    traj["steps"][1]["calls"]["query_retry"] = {"prompt_tokens": 7, "completion_tokens": 1, "seconds": 1.0}
    assert shared_policy_cost("P0_k1", traj, 1) == {"calls": 2, "tokens": 38}
    assert shared_policy_cost("P0_k2", traj, 2) == {"calls": 4, "tokens": 22 + 8 + 27}
    assert shared_policy_cost("P1S", traj, 2) == {"calls": 5, "tokens": 22 + 8 + 54}


def test_plain_baseline_subtracts_the_declared_number_of_calls():
    assert [plain_calls(p, 3) for p in ("P0_k3", "Oracle", "P2", "P1S")] == [1, 1, 3, 0]
    traj = make_shared_traj(["a", "b", "c", "c", "d"], p1=[False, False, True, False, False])
    rows = evaluate_shared([traj], 4.0).set_index("policy")
    assert rows.loc["P0_k2", "tokens"] == 49 and rows.loc["P0_k2", "tokens_plain_baseline"] == 45
    assert rows.loc["P1S", "tokens"] == 114 and rows.loc["P1S", "tokens_plain_baseline"] == 114
    assert rows.loc["P2", "stop_step"] == 4
    assert rows.loc["P2", "tokens"] == 152 and rows.loc["P2", "tokens_plain_baseline"] == 152 - 4 * 4
    assert rows.loc["Oracle", "tokens_plain_baseline"] == rows.loc["Oracle", "tokens"] - 4


def test_negative_overhead_is_used_as_measured_and_missing_overhead_stays_empty():
    df = evaluate_shared([make_shared_traj(list("abcde"))], -2.0).set_index("policy")
    assert df.loc["P0_k1", "tokens_plain_baseline"] == 40
    assert with_plain_baseline(df.reset_index(), None)["tokens_plain_baseline"].isna().all()


def test_error_table_keeps_the_shared_policy():
    df = evaluate_shared([make_shared_traj(["Paris"] * 5, p1=[True] * 5)], None)
    kept = error_table(df, order=SHARED_POLICIES)
    assert list(kept["policy"]) == list(SHARED_POLICIES)
    assert kept.set_index("policy").loc["P1S", "correct"] == 1
    assert "P1S" not in set(error_table(df)["policy"])


def test_default_evaluation_is_unchanged_for_frozen_trajectories():
    from tests.helpers import make_traj

    traj = make_traj(["Rome", "Paris", "Paris", "Paris", "Paris"], p1=[False, True, True, True, True])
    rows = evaluate([traj]).set_index("policy")
    assert rows.loc["P1", "tokens"] == 2 * 11 + 2 * 31 + 21
    assert "P1S" not in rows.index and "P3" in rows.index

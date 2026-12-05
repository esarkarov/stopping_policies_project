import json
import random

import pandas as pd
import pytest

from src import prompts, shared_prompts
from src.analysis import shuffled_stop_baseline
from src.evaluate import evaluate
from src.shared_analysis import (
    criterion_met,
    evaluate_shared,
    load_overhead,
    match_frozen,
    overhead_row,
    overhead_sample,
    overhead_table,
    pilot_gate,
    shared_summary,
    shared_vs_curve,
    shared_vs_frozen,
    signal_diagnostics,
)
from src.shared_policies import SHARED_ADAPTIVE, SHARED_STOP_FUNCTIONS
from tests.helpers import make_traj
from tests.shared_helpers import make_shared_traj


def pair():
    return [
        make_shared_traj(["Paris", "x", "x", "x", "x"], p1=[True, False, False, False, False], qid="a"),
        make_shared_traj(["x", "x", "Paris", "x", "Paris"], p1=[False, False, True, False, False], qid="b"),
    ]


def pick(curves, cost, policy="P1S", metric="f1", alpha=0.05):
    part = curves[
        (curves["cost"] == cost) & (curves["policy"] == policy) & (curves["metric"] == metric) & (curves["alpha"] == alpha)
    ]
    assert len(part) == 1
    return part.iloc[0]


def test_matched_cost_by_hand():
    curves = shared_vs_curve(evaluate_shared(pair(), 4.0), n_boot=100)
    tokens = pick(curves, "tokens")
    assert tokens["status"] == "ok" and tokens["cost_value"] == 76
    assert tokens["adaptive"] == 1.0
    assert tokens["fixed_curve"] == pytest.approx(5 / 11 * 0.5)
    assert tokens["diff"] == pytest.approx(1 - 5 / 22)
    plain = pick(curves, "tokens_plain_baseline")
    assert plain["cost_value"] == 76 and plain["diff"] == pytest.approx(1 - 9 / 22)
    searches = pick(curves, "searches")
    assert searches["cost_value"] == 2 and searches["diff"] == 1.0
    assert len(curves) == 3 * 2 * 2 * 2


def test_out_of_range_costs_stay_as_no_comparison_rows():
    trajectories = [make_shared_traj(["Paris"] * 5, qid=f"q{i}") for i in range(4)]
    curves = shared_vs_curve(evaluate_shared(trajectories, 4.0), n_boot=50)
    assert len(curves) == 3 * 2 * 2 * 2
    for cost in ("tokens", "tokens_plain_baseline"):
        for alpha in (0.05, 0.01):
            row = pick(curves, cost, alpha=alpha)
            assert row["status"] == "no comparison"
            assert row["cost_value"] == 190 and row["adaptive"] == 1.0
            assert pd.isna(row["fixed_curve"]) and pd.isna(row["diff"]) and pd.isna(row["diff_lo"])
    assert pick(curves, "searches")["status"] == "ok"
    assert not criterion_met(curves)


def test_unmeasured_overhead_is_labelled():
    curves = shared_vs_curve(evaluate_shared(pair(), None), n_boot=50)
    assert set(curves.loc[curves["cost"] == "tokens_plain_baseline", "status"]) == {"overhead not measured"}
    assert pick(curves, "tokens")["status"] == "ok"
    assert not criterion_met(curves)


def curve_table(**changes):
    rows = [
        {"policy": "P1S", "cost": cost, "metric": "f1", "alpha": alpha, "status": "ok", "diff_lo": 0.01 if alpha == 0.01 else -1.0}
        for cost in ("searches", "tokens", "tokens_plain_baseline")
        for alpha in (0.05, 0.01)
    ]
    for row in rows:
        if row["cost"] == changes.get("cost") and row["alpha"] == 0.01:
            row.update({k: v for k, v in changes.items() if k != "cost"})
    return pd.DataFrame(rows)


def test_criterion_needs_both_token_columns_at_99_percent():
    assert criterion_met(curve_table())
    for cost in ("tokens", "tokens_plain_baseline"):
        assert not criterion_met(curve_table(cost=cost, diff_lo=-0.001))
        assert not criterion_met(curve_table(cost=cost, diff_lo=0.0))
        assert not criterion_met(curve_table(cost=cost, status="no comparison", diff_lo=float("nan")))
    assert criterion_met(curve_table(cost="searches", diff_lo=-0.5))


def test_summary_carries_both_token_columns():
    summary = shared_summary(evaluate_shared(pair(), 4.0), n_boot=50).set_index("policy")
    assert summary.loc["P1S", "tokens"] == 76 and summary.loc["P1S", "tokens_plain_baseline"] == 76
    assert summary.loc["P0_k1", "tokens"] == 38 and summary.loc["P0_k1", "tokens_plain_baseline"] == 34


def test_shuffled_baseline_with_shared_stop_functions():
    good = [make_shared_traj(["Rome", "Paris", "Oslo", "Oslo", "Oslo"], p1=[False, True, True, True, True], qid=f"g{i}") for i in range(4)]
    bad = [make_shared_traj(["Rome"] * 5, qid=f"b{i}") for i in range(4)]
    run = lambda: shuffled_stop_baseline(good + bad, SHARED_ADAPTIVE, n_perm=200, seed=1, stop_functions=SHARED_STOP_FUNCTIONS)
    table = run()
    assert table.equals(run()) and list(table["policy"]) == ["P1S", "P1S", "P2", "P2"]
    p1s = table[(table["policy"] == "P1S") & (table["metric"] == "f1")].iloc[0]
    assert p1s["searches"] == 3.5 and p1s["real"] == 0.5 and p1s["real"] > p1s["shuffled_mean"]


def test_signal_diagnostics_report_parse_yes_and_cache():
    trajectories = pair()
    trajectories[0]["steps"][1]["p1_parse_ok"] = False
    trajectories[1]["steps"][0]["calls"]["query"]["cached"] = True
    table = signal_diagnostics(trajectories).set_index(["policy", "step"])
    assert table.loc[("P1S", "1"), "signal_rate"] == 0.5 and table.loc[("P1S", "1"), "parse_ok_rate"] == 1.0
    assert table.loc[("P1S", "2"), "parse_ok_rate"] == 0.5
    assert table.loc[("P1S", "all"), "parse_ok_rate"] == 0.9
    assert table.loc[("P1S", "1"), "cached_query"] == 1 and table.loc[("P1S", "all"), "calls_answer_enough"] == 10
    assert table.loc[("P1S", "1"), "f1_signal"] == 1.0 and table.loc[("P1S", "1"), "f1_no_signal"] == 0.0
    assert table.loc[("P2", "1"), "signal_rate"] == 0.0 and pd.isna(table.loc[("P2", "1"), "parse_ok_rate"])


def gate(bad_parses=0, yes_first=0, questions=30):
    trajectories = [make_shared_traj(list("abcde"), p1=[i < yes_first] + [False] * 4, qid=f"q{i}") for i in range(questions)]
    steps = [s for t in trajectories for s in t["steps"]]
    for step in steps[:bad_parses]:
        step["p1_parse_ok"] = False
    return pilot_gate(trajectories)


def test_pilot_gate_boundaries():
    assert gate(bad_parses=7, yes_first=26)["passed"]
    assert gate(bad_parses=7)["parse_ok"] == 143
    assert not gate(bad_parses=8)["passed"]
    assert not gate(yes_first=27)["passed"]
    short = gate(questions=29)
    assert not short["complete"] and not short["passed"]


def test_match_frozen_pairs_by_id_and_refuses_partial_runs():
    frozen = [make_traj(list("abcde"), qid=q) for q in ("a", "b", "c")]
    new = [make_shared_traj(list("abcde"), qid=q) for q in ("c", "a")]
    assert [t["id"] for t in match_frozen(new, frozen, require_complete=False)] == ["c", "a"]
    with pytest.raises(ValueError, match="1 of 3"):
        match_frozen(new, frozen, require_complete=True)
    with pytest.raises(ValueError, match="no frozen trajectory"):
        match_frozen([make_shared_traj(list("abcde"), qid="z")], frozen, require_complete=False)


def test_comparison_with_the_frozen_run():
    new = pair()
    frozen = [
        make_traj(["x", "x", "x", "x", "x"], qid="a"),
        make_traj(["x", "x", "Paris", "x", "Paris"], p1=[False, False, False, False, True], qid="b"),
    ]
    frozen[1]["steps"][4]["query"] = "something else"
    table = shared_vs_frozen(evaluate_shared(new, 4.0), evaluate(frozen), new, frozen, n_boot=100)

    same = table[table["comparison"] == "same budget"].set_index("policy")
    assert same.loc["P0_k1", "new"] == 0.5 and same.loc["P0_k1", "frozen"] == 0.0 and same.loc["P0_k1", "diff"] == 0.5
    assert same.loc["P0_k5", "diff"] == 0.0

    p1 = table[table["comparison"] == "P1S vs frozen P1"].set_index("metric")
    assert p1.loc["searches", "new"] == 2 and p1.loc["searches", "frozen"] == 5
    assert p1.loc["tokens", "new"] == 76 and p1.loc["tokens", "frozen"] == 5 * 11 + 5 * 31 + 21

    curve = table[(table["comparison"] == "P1S vs frozen fixed curve") & (table["metric"] == "f1")]
    assert list(curve["alpha"]) == [0.05, 0.01] and set(curve["status"]) == {"ok"}
    assert curve.iloc[0]["cost_value"] == 76 and curve.iloc[0]["frozen"] == pytest.approx(0.5)
    assert curve.iloc[0]["diff"] == pytest.approx(0.5)

    identical = table[table["comparison"] == "identical steps"].set_index(["metric", "step"])["new"]
    assert identical[("same_query", "1")] == 1.0 and identical[("same_query", "5")] == 0.5
    assert identical[("same_retrieved", "all")] == 1.0 and identical[("same_query_and_retrieved", "all")] == 0.9


def test_overhead_sample_is_the_declared_one():
    ids = [f"id{i:03d}" for i in range(300)]
    sample = overhead_sample(list(reversed(ids)))
    assert [q for q, _ in sample] == random.Random(42).sample(ids, 100)
    assert len({q for q, _ in sample}) == 100
    assert [s for _, s in sample] == [step for step in (1, 2, 3, 4, 5) for _ in range(20)]


class RecordingLLM:
    def __init__(self):
        self.requests = []

    def generate(self, kind, prompt, max_tokens):
        self.requests.append((kind, prompt, max_tokens))
        extra = 17 if "Enough:" in prompt else 0
        return {"text": "Answer: x", "prompt_tokens": 100 + extra, "completion_tokens": 3 + extra // 3, "seconds": 0.1}


def test_overhead_rows_send_both_prompts_on_the_same_evidence(tmp_path):
    corpus = {f"x{i}{s}": {"pid": f"x{i}{s}", "title": f"T{i}{s}", "text": "t"} for i in range(5) for s in "ab"}
    trajectory = make_traj(list("abcde"), qid="a")
    llm = RecordingLLM()
    row = overhead_row(trajectory, 2, corpus, llm, 1500, 64)
    seen = [corpus[p] for p in ("x0a", "x0b", "x1a", "x1b")]
    assert llm.requests == [
        ("answer", prompts.answer_prompt("Q?", seen, 1500), 48),
        ("answer_enough", shared_prompts.answer_enough_prompt("Q?", seen, 1500), 64),
    ]
    table = overhead_table([row]).set_index("step")
    assert table.loc["all", "prompt_diff"] == 17 and table.loc["all", "completion_diff"] == 5
    assert table.loc["all", "total_diff"] == 22 and table.loc["2", "n"] == 1


def test_overhead_file_must_hold_exactly_the_declared_sample(tmp_path):
    ids = [f"id{i:03d}" for i in range(120)]
    rows = [
        {
            "id": q,
            "step": s,
            "plain": {"prompt_tokens": 100, "completion_tokens": 4},
            "combined": {"prompt_tokens": 100 + 10 * s, "completion_tokens": 9},
        }
        for q, s in overhead_sample(ids)
    ]
    path = tmp_path / "o.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    assert load_overhead(path, ids) == pytest.approx(35.0)
    path.write_text("\n".join(json.dumps(r) for r in rows[:-1]), encoding="utf-8")
    with pytest.raises(ValueError, match="declared sample"):
        load_overhead(path, ids)

import random

import numpy as np
import pandas as pd

from src import prompts, shared_prompts
from src.analysis import METRICS, compare_to_curve, signal_quality
from src.data import read_jsonl
from src.evaluate import evaluate, summarize
from src.policies import FIXED_BUDGETS
from src.replay import passages_seen
from src.shared_agent import count_calls
from src.shared_policies import (
    SHARED_ADAPTIVE,
    SHARED_POLICIES,
    SHARED_SIGNALS,
    plain_calls,
    shared_policy_cost,
    shared_stop_step,
)
from src.stats import paired_diff_ci

COSTS = ("searches", "tokens", "tokens_plain_baseline")
CRITERION_COSTS = ("tokens", "tokens_plain_baseline")
ALPHAS = (0.05, 0.01)
OK, NO_COMPARISON, NOT_MEASURED = "ok", "no comparison", "overhead not measured"
CURVE_COLUMNS = ("policy", "cost", "cost_value", "metric", "adaptive", "fixed_curve", "diff", "diff_lo", "diff_hi", "alpha", "status")
FROZEN_COLUMNS = ("comparison", "policy", "versus", "metric", "step", "new", "frozen", "diff", "diff_lo", "diff_hi", "alpha", "cost_value", "status")
PLAIN_MAX_TOKENS = 48
OVERHEAD_PER_STEP = 20
PILOT_PARSE_OK_PERCENT = 95
PILOT_YES_PERCENT = 90


def with_plain_baseline(df: pd.DataFrame, overhead: float | None) -> pd.DataFrame:
    if overhead is None:
        return df.assign(tokens_plain_baseline=np.nan)
    calls = np.array([plain_calls(policy, stop) for policy, stop in zip(df["policy"], df["stop_step"])])
    return df.assign(tokens_plain_baseline=df["tokens"] - calls * overhead)


def evaluate_shared(trajectories: list[dict], overhead: float | None) -> pd.DataFrame:
    return with_plain_baseline(evaluate(trajectories, SHARED_POLICIES, shared_stop_step, shared_policy_cost), overhead)


def shared_summary(df: pd.DataFrame, n_boot: int = 10000, seed: int = 42) -> pd.DataFrame:
    summary = summarize(df, n_boot, seed, order=SHARED_POLICIES)
    plain = df.groupby("policy")["tokens_plain_baseline"].mean()
    return summary.assign(tokens_plain_baseline=summary["policy"].map(plain))


def curve_rows(df: pd.DataFrame, policy: str, cost: str, n_boot: int, seed: int, alpha: float) -> list[dict]:
    values = df.loc[df["policy"] == policy, cost]
    measured = values.notna().all()
    if measured:
        compared = compare_to_curve(df, cost, n_boot, seed, policies=(policy,), alpha=alpha)
        if len(compared):
            return [{**row, "alpha": alpha, "status": OK} for row in compared.to_dict("records")]
    return [
        {
            "policy": policy,
            "cost": cost,
            "cost_value": float(values.mean()),
            "metric": metric,
            "adaptive": float(df.loc[df["policy"] == policy, metric].mean()),
            "alpha": alpha,
            "status": NO_COMPARISON if measured else NOT_MEASURED,
        }
        for metric in METRICS
    ]


def shared_vs_curve(df: pd.DataFrame, n_boot: int = 10000, seed: int = 42) -> pd.DataFrame:
    rows = [
        row
        for cost in COSTS
        for alpha in ALPHAS
        for policy in SHARED_ADAPTIVE
        for row in curve_rows(df, policy, cost, n_boot, seed, alpha)
    ]
    return pd.DataFrame(rows, columns=list(CURVE_COLUMNS))


def criterion_met(curves: pd.DataFrame, policy: str = "P1S") -> bool:
    rows = curves[
        (curves["policy"] == policy)
        & (curves["metric"] == "f1")
        & (curves["alpha"] == 0.01)
        & curves["cost"].isin(CRITERION_COSTS)
    ]
    return len(rows) == len(CRITERION_COSTS) and bool(((rows["status"] == OK) & (rows["diff_lo"] > 0)).all())


def _step_groups(n_steps: int) -> list[tuple[str, list[int]]]:
    return [(str(i + 1), [i]) for i in range(n_steps)] + [("all", list(range(n_steps)))]


def signal_diagnostics(trajectories: list[dict]) -> pd.DataFrame:
    table = signal_quality(trajectories, SHARED_ADAPTIVE, SHARED_SIGNALS)
    table.insert(4, "signal_rate", table["n_signal"] / table["n"])
    rows = []
    for label, columns in _step_groups(len(trajectories[0]["steps"])):
        steps = [traj["steps"][i] for traj in trajectories for i in columns]
        counts = count_calls(steps)
        row = {"policy": "P1S", "step": label, "parse_ok_rate": float(np.mean([s["p1_parse_ok"] for s in steps]))}
        for kind, calls in counts["calls"].items():
            row.update({f"calls_{kind}": calls, f"cached_{kind}": counts["served_from_cache"][kind]})
        rows.append(row)
    return table.merge(pd.DataFrame(rows), on=["policy", "step"], how="left")


def pilot_gate(trajectories: list[dict], n_pilot: int = 30) -> dict:
    steps = [step for traj in trajectories for step in traj["steps"]]
    parse_ok = sum(step["p1_parse_ok"] for step in steps)
    yes_first = sum(traj["steps"][0]["p1_enough"] for traj in trajectories)
    complete = len(trajectories) == n_pilot
    passed = (
        complete
        and parse_ok * 100 >= PILOT_PARSE_OK_PERCENT * len(steps)
        and yes_first * 100 < PILOT_YES_PERCENT * len(trajectories)
    )
    return {
        "questions": len(trajectories),
        "steps": len(steps),
        "parse_ok": int(parse_ok),
        "yes_step1": int(yes_first),
        "complete": complete,
        "passed": bool(passed),
    }


def match_frozen(new: list[dict], frozen: list[dict], require_complete: bool) -> list[dict]:
    by_id = {traj["id"]: traj for traj in frozen}
    unknown = [traj["id"] for traj in new if traj["id"] not in by_id]
    if unknown:
        raise ValueError(f"{len(unknown)} new trajectories have no frozen trajectory, for example {unknown[0]}")
    missing = len(by_id) - len({traj["id"] for traj in new})
    if require_complete and missing:
        raise ValueError(f"{missing} of {len(by_id)} questions have no new trajectory yet; finish the run first")
    return [by_id[traj["id"]] for traj in new]


def identical_steps(new: list[dict], frozen: list[dict]) -> list[dict]:
    rows = []
    for label, columns in _step_groups(len(new[0]["steps"])):
        pairs = [(a["steps"][i], b["steps"][i]) for a, b in zip(new, frozen) for i in columns]
        query = np.array([a["query"] == b["query"] for a, b in pairs])
        retrieved = np.array([[r["pid"] for r in a["retrieved"]] == [r["pid"] for r in b["retrieved"]] for a, b in pairs])
        for metric, same in (("same_query", query), ("same_retrieved", retrieved), ("same_query_and_retrieved", query & retrieved)):
            rows.append({"comparison": "identical steps", "metric": metric, "step": label, "new": float(same.mean()), "status": OK})
    return rows


def _paired_row(comparison, new_df, policy, frozen_df, versus, metric, n_boot, seed) -> dict:
    a = new_df[new_df["policy"] == policy].set_index("id")[metric].sort_index()
    b = frozen_df[frozen_df["policy"] == versus].set_index("id")[metric].sort_index()
    if not a.index.equals(b.index):
        raise ValueError("new and frozen results cover different questions")
    mean, lo, hi = paired_diff_ci(a, b, n_boot, seed)
    return {
        "comparison": comparison,
        "policy": policy,
        "versus": f"frozen {versus}",
        "metric": metric,
        "new": float(a.mean()),
        "frozen": float(b.mean()),
        "diff": mean,
        "diff_lo": lo,
        "diff_hi": hi,
        "alpha": 0.05,
        "status": OK,
    }


def shared_vs_frozen(
    new_df: pd.DataFrame, frozen_df: pd.DataFrame, new: list[dict], frozen: list[dict], n_boot: int = 10000, seed: int = 42
) -> pd.DataFrame:
    rows = [
        _paired_row("same budget", new_df, f"P0_k{k}", frozen_df, f"P0_k{k}", "f1", n_boot, seed) for k in FIXED_BUDGETS
    ]
    rows += [
        _paired_row("P1S vs frozen P1", new_df, "P1S", frozen_df, "P1", metric, n_boot, seed)
        for metric in ("f1", "searches", "tokens")
    ]
    columns = ["id", "policy", "tokens", "em", "f1"]
    mixed = pd.concat(
        [frozen_df.loc[frozen_df["policy"].str.startswith("P0_k"), columns], new_df.loc[new_df["policy"] == "P1S", columns]],
        ignore_index=True,
    )
    for alpha in ALPHAS:
        for row in curve_rows(mixed, "P1S", "tokens", n_boot, seed, alpha):
            rows.append(
                {
                    "comparison": "P1S vs frozen fixed curve",
                    "policy": "P1S",
                    "versus": "frozen P0 curve",
                    "metric": row["metric"],
                    "new": row["adaptive"],
                    "frozen": row.get("fixed_curve"),
                    "diff": row.get("diff"),
                    "diff_lo": row.get("diff_lo"),
                    "diff_hi": row.get("diff_hi"),
                    "alpha": alpha,
                    "cost_value": row["cost_value"],
                    "status": row["status"],
                }
            )
    rows += identical_steps(new, frozen)
    return pd.DataFrame(rows, columns=list(FROZEN_COLUMNS))


def overhead_sample(ids, seed: int = 42, per_step: int = OVERHEAD_PER_STEP, n_steps: int = 5) -> list[tuple[str, int]]:
    chosen = random.Random(seed).sample(sorted(ids), per_step * n_steps)
    return [(question_id, i // per_step + 1) for i, question_id in enumerate(chosen)]


def overhead_row(traj: dict, step: int, corpus: dict, llm, max_chars: int, combined_max_tokens: int) -> dict:
    passages = passages_seen(traj, corpus, step)
    plain = llm.generate("answer", prompts.answer_prompt(traj["question"], passages, max_chars), PLAIN_MAX_TOKENS)
    combined = llm.generate(
        "answer_enough", shared_prompts.answer_enough_prompt(traj["question"], passages, max_chars), combined_max_tokens
    )
    keep = ("prompt_tokens", "completion_tokens", "seconds", "text")
    return {
        "id": traj["id"],
        "step": step,
        "plain": {k: plain[k] for k in keep},
        "combined": {k: combined[k] for k in keep},
    }


def overhead_table(rows: list[dict]) -> pd.DataFrame:
    diffs = pd.DataFrame(
        [
            {
                "step": row["step"],
                "prompt_diff": row["combined"]["prompt_tokens"] - row["plain"]["prompt_tokens"],
                "completion_diff": row["combined"]["completion_tokens"] - row["plain"]["completion_tokens"],
            }
            for row in rows
        ]
    )
    diffs["total_diff"] = diffs["prompt_diff"] + diffs["completion_diff"]
    groups = [(str(step), part) for step, part in diffs.groupby("step")] + [("all", diffs)]
    columns = ["prompt_diff", "completion_diff", "total_diff"]
    return pd.DataFrame([{"step": label, "n": len(part), **part[columns].mean().to_dict()} for label, part in groups])


def load_overhead(path, main_ids, seed: int = 42) -> float:
    rows = read_jsonl(path)
    found = [(row["id"], row["step"]) for row in rows]
    expected = overhead_sample(main_ids, seed)
    if len(found) != len(expected) or set(found) != set(expected):
        raise ValueError(f"{path} does not hold exactly the declared sample of {len(expected)} evidence sets ({len(found)} rows)")
    return float(overhead_table(rows).set_index("step").loc["all", "total_diff"])

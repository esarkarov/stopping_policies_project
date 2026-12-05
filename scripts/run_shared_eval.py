import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.analysis import shuffled_stop_baseline, stop_distribution  # noqa: E402
from src.config import load_config  # noqa: E402
from src.evaluate import error_table, evaluate, load_trajectories  # noqa: E402
from src.plots import ADAPTIVE_STYLE, plot_quality_vs_cost  # noqa: E402
from src.pooled import pool  # noqa: E402
from src.shared_agent import count_calls  # noqa: E402
from src.shared_analysis import (  # noqa: E402
    criterion_met,
    evaluate_shared,
    load_overhead,
    match_frozen,
    pilot_gate,
    shared_summary,
    shared_vs_curve,
    shared_vs_frozen,
    signal_diagnostics,
)
from src.shared_policies import SHARED_ADAPTIVE, SHARED_POLICIES, SHARED_STOP_FUNCTIONS  # noqa: E402

POOLED = ("main", "confirm")
STYLES = {"P1S": {"color": "#2a78d6", "marker": "s", "label": "P1S shared-call check"}, "P2": ADAPTIVE_STYLE["P2"]}
SIZES = {"P1S": 9, "P2": 10.5}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/shared_call.yaml")
    parser.add_argument("--dataset", required=True, choices=["hotpotqa", "musique"])
    parser.add_argument("--split", required=True, choices=["pilot", "main", "confirm", "pooled"])
    parser.add_argument("--bootstrap", type=int, default=10000, help="bootstrap samples")
    parser.add_argument("--permutations", type=int, default=2000, help="shuffled-stop samples")
    args = parser.parse_args()

    cfg = load_config(ROOT / args.config)
    results = ROOT / cfg["paths"]["results_dir"]
    data = ROOT / cfg["paths"]["data_dir"] / "processed" / args.dataset
    seed = cfg["data"]["seed"]
    name = f"{args.dataset}_{args.split}"

    def load(file_name: str, split: str) -> list[dict]:
        questions = data / f"{split}.jsonl"
        return load_trajectories(results / "trajectories" / file_name, questions if questions.exists() else None)

    new_parts, frozen_parts = [], []
    for split in POOLED if args.split == "pooled" else (args.split,):
        new = load(f"{args.dataset}_{split}_shared.jsonl", split)
        frozen = load(f"{args.dataset}_{split}.jsonl", split)
        frozen_parts.append(match_frozen(new, frozen, require_complete=split != "pilot"))
        new_parts.append(new)
    new, frozen = pool(*new_parts), pool(*frozen_parts)
    print(f"{name} (shared call): {len(new)} questions")

    overhead = None
    overhead_path = results / "trajectories" / f"{args.dataset}_shared_overhead.jsonl"
    if overhead_path.exists():
        main_ids = [t["id"] for t in load(f"{args.dataset}_main.jsonl", "main")]
        overhead = load_overhead(overhead_path, main_ids, seed)
        print(f"overhead of the combined call: {overhead:.2f} tokens per call")
    elif args.split == "pilot":
        print("overhead not measured yet: tokens_plain_baseline is left empty")
    else:
        raise SystemExit(f"{overhead_path} is missing; run scripts/measure_shared_overhead.py first")

    if args.split == "pilot":
        gate = pilot_gate(new, cfg["data"]["n_pilot"])
        print(
            f"pilot gate: parse ok {gate['parse_ok']}/{gate['steps']} steps (needs 95%), "
            f"Yes at step 1 {gate['yes_step1']}/{gate['questions']} (needs below 90%): "
            f"{'PASS' if gate['passed'] else 'FAIL' if gate['complete'] else 'INCOMPLETE'}"
        )

    df = evaluate_shared(new, overhead)
    summary = shared_summary(df, args.bootstrap, seed)
    errors = error_table(df, order=SHARED_POLICIES)
    stops = stop_distribution(df, policies=(*SHARED_ADAPTIVE, "Oracle"))
    curves = shared_vs_curve(df, args.bootstrap, seed)
    shuffled = shuffled_stop_baseline(
        new, SHARED_ADAPTIVE, n_perm=args.permutations, seed=seed, stop_functions=SHARED_STOP_FUNCTIONS
    )
    signals = signal_diagnostics(new)
    versus = shared_vs_frozen(df, evaluate(frozen), new, frozen, args.bootstrap, seed)

    tables, figures = results / "tables", results / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    outputs = {
        "per_question": df,
        "summary": summary,
        "errors": errors,
        "stop_steps": stops,
        "vs_curve": curves,
        "shuffled": shuffled,
        "signal_diagnostics": signals,
        "vs_frozen": versus,
    }
    for suffix, table in outputs.items():
        table.to_csv(tables / f"{name}_shared_{suffix}.csv", index=False)

    title_name = {"hotpotqa": "HotpotQA", "musique": "MuSiQue"}[args.dataset]
    title = f"{title_name} shared call ({args.split}, n={len(new)})"
    for cost in ("searches", "tokens"):
        plot_quality_vs_cost(
            summary, "f1", title, figures / f"{name}_shared_f1_vs_{cost}.png", cost=cost, styles=STYLES, sizes=SIZES
        )

    columns = ["policy", "em", "f1", "searches", "calls", "tokens", "tokens_plain_baseline"]
    print(summary[columns].round(3).to_string(index=False))
    print(errors.to_string(index=False))
    print(curves[curves["metric"] == "f1"].round(4).to_string(index=False))
    counts = count_calls([step for traj in new for step in traj["steps"]])
    print(f"calls: {counts['calls']}")
    print(f"served from the LLM cache: {counts['served_from_cache']}")
    if args.split == "pooled":
        verdict = "met" if criterion_met(curves) else "not met"
        print(f"declared criterion (P1S, 99% F1 gap above zero in tokens and tokens_plain_baseline): {verdict}")
    print(f"tables in {tables}, figures in {figures}")


if __name__ == "__main__":
    main()

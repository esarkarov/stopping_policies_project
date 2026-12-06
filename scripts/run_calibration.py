import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.calibration import (  # noqa: E402
    bins_table,
    by_step_table,
    compact_table,
    flag_quality_table,
    replay_index,
    step_frame,
    summary_table,
    to_matrices,
)
from src.calibration_plots import plot_reliability  # noqa: E402
from src.config import load_config  # noqa: E402
from src.data import read_jsonl  # noqa: E402
from src.evaluate import load_trajectories  # noqa: E402
from src.pooled import pool  # noqa: E402

POOLED = ("main", "confirm")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--dataset", required=True, choices=["hotpotqa", "musique"])
    parser.add_argument("--split", required=True, choices=["main", "confirm", "pooled"])
    parser.add_argument("--bootstrap", type=int, default=10000, help="bootstrap samples")
    args = parser.parse_args()

    cfg = load_config(ROOT / args.config)
    results = ROOT / cfg["paths"]["results_dir"]
    data = ROOT / cfg["paths"]["data_dir"] / "processed" / args.dataset
    seed = cfg["data"]["seed"]
    name = f"{args.dataset}_{args.split}"
    trajectory_dir = results / "trajectories"

    def load(file_name: str, split: str) -> list[dict]:
        questions = data / f"{split}.jsonl"
        return load_trajectories(trajectory_dir / file_name, questions if questions.exists() else None)

    frozen_parts, shared_parts, replay_rows = [], [], []
    for split in POOLED if args.split == "pooled" else (args.split,):
        frozen_parts.append(load(f"{args.dataset}_{split}.jsonl", split))
        shared_parts.append(load(f"{args.dataset}_{split}_shared.jsonl", split))
        replay_rows += read_jsonl(trajectory_dir / f"{args.dataset}_{split}.p1_logprobs.jsonl")
    frozen, shared = pool(*frozen_parts), pool(*shared_parts)
    replay = replay_index(replay_rows)
    missing = {t["id"] for t in frozen} - set(replay)
    if missing:
        raise SystemExit(f"{len(missing)} questions have no replayed P(yes), for example {sorted(missing)[0]}")
    if {t["id"] for t in frozen} != {t["id"] for t in shared}:
        raise SystemExit("the frozen and the shared-call trajectories do not cover the same questions")
    print(f"{name}: {len(frozen)} questions, {sum(len(t['steps']) for t in frozen)} steps")

    frozen_m = to_matrices(step_frame(frozen, replay))
    shared_m = to_matrices(step_frame(shared))

    summary = summary_table(frozen_m, args.bootstrap, seed)
    bins = bins_table(frozen_m)
    by_step = by_step_table(frozen_m, args.bootstrap, seed)
    flags = flag_quality_table(shared_m, args.bootstrap, seed)

    tables, figures = results / "tables", results / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    outputs = {"calibration_summary": summary, "calibration_bins": bins, "calibration_by_step": by_step, "shared_flag_quality": flags}
    targets = {suffix: tables / f"{name}_{suffix}.csv" for suffix in outputs}
    figure = figures / f"{name}_calibration.png"
    existing = [p for p in (*targets.values(), figure) if p.exists()]
    if existing:
        raise SystemExit(f"refusing to overwrite {existing[0]}")
    for suffix, table in outputs.items():
        table.to_csv(targets[suffix], index=False)

    title_name = {"hotpotqa": "HotpotQA", "musique": "MuSiQue"}[args.dataset]
    plot_reliability(bins, f"P1 sufficiency signal, {title_name} ({args.split}, n={len(frozen)})", figure)

    mismatch = summary.loc[summary["signal"] == "p_yes", "replay_mismatch"].iloc[0]
    print(f"replayed verdict differs from the stored one on {mismatch:.2%} of steps")
    print(compact_table(summary, flags).round(3).to_string(index=False))
    print(f"tables in {tables}, figure {figure}")


if __name__ == "__main__":
    main()

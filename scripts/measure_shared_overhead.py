import argparse
import json
import os
import sys
from pathlib import Path

from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.data import read_jsonl  # noqa: E402
from src.evaluate import load_trajectories  # noqa: E402
from src.llm import OllamaLLM  # noqa: E402
from src.manifest import append_manifest, file_sha256  # noqa: E402
from src.shared_agent import check_resume, start_record  # noqa: E402
from src.shared_analysis import overhead_row, overhead_sample, overhead_table  # noqa: E402

SOURCES = ("src/shared_prompts.py", "src/shared_agent.py", "src/shared_analysis.py", "scripts/measure_shared_overhead.py")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/shared_call.yaml")
    parser.add_argument("--dataset", required=True, choices=["hotpotqa", "musique"])
    parser.add_argument("--trajectories", default=None, help="frozen main trajectory file")
    args = parser.parse_args()

    cfg = load_config(ROOT / args.config)
    data_dir = ROOT / cfg["paths"]["data_dir"] / "processed" / args.dataset
    results_dir = ROOT / cfg["paths"]["results_dir"]
    model = os.environ.get("MODEL", cfg["model"])
    seed = cfg["data"]["seed"]

    traj_path = Path(args.trajectories) if args.trajectories else results_dir / "trajectories" / f"{args.dataset}_main.jsonl"
    trajectories = {t["id"]: t for t in load_trajectories(traj_path)}
    if len(trajectories) != cfg["data"]["n_questions"]:
        raise SystemExit(f"{traj_path}: expected {cfg['data']['n_questions']} main trajectories, found {len(trajectories)}")

    out_path = results_dir / "trajectories" / f"{args.dataset}_shared_overhead.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = {(row["id"], row["step"]) for row in read_jsonl(out_path)} if out_path.exists() else set()
    sample = overhead_sample(trajectories, seed)
    todo = [pair for pair in sample if pair not in done]
    print(f"{args.dataset} overhead: {len(done)} done, {len(todo)} to run, model {model}")

    if todo:
        host = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
        llm = OllamaLLM(
            model,
            temperature=cfg["temperature"],
            think=cfg["think"],
            num_ctx=cfg.get("num_ctx", 4096),
            seed=seed,
            cache_path=None,
        )
        manifest = start_record(
            ROOT, cfg, model, host, args.dataset, "main", len(todo), (args.config, *SOURCES), {"used": False}
        )
        manifest["evidence_sha256"] = file_sha256(traj_path)
        manifest_path = out_path.with_suffix(".manifest.jsonl")
        if done:
            check_resume(manifest_path, manifest)
        append_manifest(manifest_path, manifest)

        corpus = {p["pid"]: p for p in read_jsonl(data_dir / "corpus.jsonl")}
        max_chars = cfg["agent"].get("max_passage_chars", 1500)
        with open(out_path, "a", encoding="utf-8") as out:
            for question_id, step in tqdm(todo):
                row = overhead_row(
                    trajectories[question_id], step, corpus, llm, max_chars, cfg["agent"]["combined_max_tokens"]
                )
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()

    print("combined call minus plain answer call, mean tokens")
    print(overhead_table(read_jsonl(out_path)).round(2).to_string(index=False))
    print(f"saved to {out_path}")


if __name__ == "__main__":
    main()

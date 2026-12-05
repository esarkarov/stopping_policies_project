import argparse
import json
import os
import sys
import time
from pathlib import Path

from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.data import read_jsonl  # noqa: E402
from src.llm import OllamaLLM  # noqa: E402
from src.manifest import append_manifest  # noqa: E402
from src.retriever import BM25Retriever  # noqa: E402
from src.shared_agent import SharedCallAgent, check_resume, count_calls, end_record, start_record  # noqa: E402

SOURCES = ("src/shared_prompts.py", "src/shared_agent.py", "scripts/run_shared_agent.py")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/shared_call.yaml")
    parser.add_argument("--dataset", required=True, choices=["hotpotqa", "musique"])
    parser.add_argument("--split", required=True, choices=["pilot", "main", "confirm"])
    parser.add_argument("--limit", type=int, default=None, help="only the first N questions")
    args = parser.parse_args()

    cfg = load_config(ROOT / args.config)
    data_dir = ROOT / cfg["paths"]["data_dir"] / "processed" / args.dataset
    results_dir = ROOT / cfg["paths"]["results_dir"]
    model = os.environ.get("MODEL", cfg["model"])

    questions = read_jsonl(data_dir / f"{args.split}.jsonl")
    if args.limit:
        questions = questions[: args.limit]

    out_path = results_dir / "trajectories" / f"{args.dataset}_{args.split}_shared.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = {row["id"] for row in read_jsonl(out_path)} if out_path.exists() else set()
    todo = [q for q in questions if q["id"] not in done]
    print(f"{args.dataset}/{args.split} (shared call): {len(done)} done, {len(todo)} to run, model {model}")
    if not todo:
        return

    host = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
    cache_path = results_dir / "cache" / "llm_cache.jsonl"
    llm = OllamaLLM(
        model,
        temperature=cfg["temperature"],
        think=cfg["think"],
        num_ctx=cfg.get("num_ctx", 4096),
        seed=cfg["data"]["seed"],
        cache_path=cache_path,
    )
    manifest = start_record(
        ROOT, cfg, model, host, args.dataset, args.split, len(todo), (args.config, *SOURCES),
        {"path": str(cache_path), "entries_at_start": len(llm.cache)},
    )
    manifest_path = out_path.with_suffix(".manifest.jsonl")
    if done:
        check_resume(manifest_path, manifest)
    append_manifest(manifest_path, manifest)

    retriever = BM25Retriever.from_corpus_file(data_dir / "corpus.jsonl")
    agent = SharedCallAgent(
        llm,
        retriever,
        max_steps=cfg["agent"]["max_steps"],
        passages_per_step=cfg["agent"]["passages_per_step"],
        max_passage_chars=cfg["agent"].get("max_passage_chars", 1500),
        combined_max_tokens=cfg["agent"]["combined_max_tokens"],
    )

    start = time.perf_counter()
    steps, finished = [], 0
    try:
        with open(out_path, "a", encoding="utf-8") as out:
            for question in tqdm(todo):
                trajectory = agent.run(question)
                out.write(json.dumps(trajectory, ensure_ascii=False) + "\n")
                out.flush()
                steps += trajectory["steps"]
                finished += 1
    finally:
        counts = count_calls(steps)
        used = any(counts["served_from_cache"].values())
        append_manifest(manifest_path, end_record(args.dataset, args.split, finished, {"used": used, **counts}))
    elapsed = time.perf_counter() - start
    print(f"finished {finished} questions in {elapsed:.0f}s ({elapsed / finished:.1f}s per question)")
    print(f"calls: {counts['calls']}")
    print(f"served from cache: {counts['served_from_cache']}")
    print(f"saved to {out_path}")


if __name__ == "__main__":
    main()

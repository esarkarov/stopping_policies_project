import re
from datetime import datetime, timezone
from pathlib import Path

from src import prompts, shared_prompts
from src.agent import is_repeat, parse_answer, parse_query
from src.data import read_jsonl
from src.manifest import build_manifest, file_sha256

QUERY_MAX_TOKENS = 48
CALL_KINDS = ("query", "query_retry", "answer_enough")

_FLAG_LINE = re.compile(r"\s*enough:\s*(yes|no)\b", flags=re.IGNORECASE)
_ENOUGH_LINE = re.compile(r"\s*enough:", flags=re.IGNORECASE)
_INLINE_FLAG = re.compile(r"\benough:\s*(yes|no)\b.*", flags=re.IGNORECASE)


def parse_enough(text: str) -> tuple[bool, bool]:
    for line in text.splitlines():
        match = _FLAG_LINE.match(line)
        if match:
            return match.group(1).lower() == "yes", True
    return False, False


def parse_draft(text: str) -> str:
    kept = [_INLINE_FLAG.sub("", line) for line in text.splitlines() if not _ENOUGH_LINE.match(line)]
    return parse_answer("\n".join(kept))


def _usage(call: dict) -> dict:
    usage = {k: call[k] for k in ("prompt_tokens", "completion_tokens", "seconds")}
    return {**usage, "cached": bool(call.get("cached", False))}


class SharedCallAgent:
    def __init__(
        self,
        llm,
        retriever,
        max_steps: int = 5,
        passages_per_step: int = 2,
        max_passage_chars: int = 1500,
        combined_max_tokens: int = 64,
    ):
        self.llm = llm
        self.retriever = retriever
        self.max_steps = max_steps
        self.k = passages_per_step
        self.max_chars = max_passage_chars
        self.combined_max_tokens = combined_max_tokens

    def run(self, example: dict) -> dict:
        question = example["question"]
        seen: list[dict] = []
        queries: list[str] = []
        steps = []
        for t in range(1, self.max_steps + 1):
            q_call = self.llm.generate(
                "query", prompts.query_prompt(question, seen, queries, self.max_chars), QUERY_MAX_TOKENS
            )
            query = parse_query(q_call["text"]) or question
            retry_call = None
            if is_repeat(query, queries):
                retry_call = self.llm.generate(
                    "query_retry",
                    prompts.retry_query_prompt(question, seen, queries, query, self.max_chars),
                    QUERY_MAX_TOKENS,
                )
                query = parse_query(retry_call["text"]) or query
            new = self.retriever.search(query, k=self.k, exclude={p["pid"] for p in seen})
            seen.extend(new)
            queries.append(query)

            a_call = self.llm.generate(
                "answer_enough",
                shared_prompts.answer_enough_prompt(question, seen, self.max_chars),
                self.combined_max_tokens,
            )
            enough, parse_ok = parse_enough(a_call["text"])

            calls = {"query": _usage(q_call), "answer_enough": _usage(a_call)}
            if retry_call:
                calls["query_retry"] = _usage(retry_call)

            steps.append(
                {
                    "step": t,
                    "query": query,
                    "retrieved": [{"pid": p["pid"], "title": p["title"], "score": round(p["score"], 4)} for p in new],
                    "draft_answer": parse_draft(a_call["text"]),
                    "draft_raw": a_call["text"],
                    "p1_enough": enough,
                    "p1_parse_ok": parse_ok,
                    "calls": calls,
                }
            )

        return {
            "id": example["id"],
            "dataset": example["dataset"],
            "question": question,
            "answer": example["answer"],
            "answer_aliases": example.get("answer_aliases", []),
            "gold_pids": example["gold_pids"],
            "steps": steps,
        }


def count_calls(steps: list[dict]) -> dict:
    return {
        "calls": {kind: sum(kind in s["calls"] for s in steps) for kind in CALL_KINDS},
        "served_from_cache": {
            kind: sum(bool(s["calls"].get(kind, {}).get("cached")) for s in steps) for kind in CALL_KINDS
        },
    }


def start_record(root, cfg: dict, model: str, host: str, dataset: str, split: str, to_run: int, sources, cache: dict) -> dict:
    manifest = build_manifest(root, cfg, model, host, dataset, split, to_run)
    manifest["settings"]["combined_max_tokens"] = cfg["agent"]["combined_max_tokens"]
    manifest["sources_sha256"].update({name: file_sha256(Path(root) / name) for name in sources})
    return {**manifest, "event": "run start", "llm_cache": cache}


def end_record(dataset: str, split: str, finished: int, llm_cache: dict) -> dict:
    return {
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "event": "run end",
        "dataset": dataset,
        "split": split,
        "questions_finished": finished,
        "llm_cache": llm_cache,
    }


# resuming under other code or settings would mix two prompt versions in one file
def check_resume(manifest_path, manifest: dict) -> None:
    path = Path(manifest_path)
    if not path.exists():
        raise SystemExit(f"{path} is missing, so the existing output cannot be matched to this code")
    for row in read_jsonl(path):
        if row.get("event") != "run start":
            continue
        changed = [k for k in ("model", "settings", "sources_sha256", "evidence_sha256") if row.get(k) != manifest.get(k)]
        if changed:
            raise SystemExit(
                f"{path}: {', '.join(changed)} differ from an earlier run of this output; "
                "rename the existing output and manifest files to keep them, then rerun"
            )

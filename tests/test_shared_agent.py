import json

import pytest

from src import prompts, shared_prompts
from src.agent import SearchAgent
from src.evaluate import load_trajectories
from src.retriever import BM25Retriever
from src.shared_agent import SharedCallAgent, check_resume, count_calls, parse_draft, parse_enough
from src.shared_analysis import evaluate_shared
from src.shared_policies import SHARED_POLICIES

PASSAGES = [
    {"pid": f"p{i}", "title": f"Title {i}", "text": f"Text about topic{i} and alpha beta {i}."} for i in range(12)
]
EXAMPLE = {"id": "q1", "dataset": "hotpotqa", "question": "What is alpha beta?", "answer": "x", "answer_aliases": ["y"], "gold_pids": ["p1"]}


class FakeLLM:
    def __init__(self, combined="Answer: forty two.\nEnough: Yes", repeat=True, cached=()):
        self.combined, self.repeat, self.cached = combined, repeat, cached
        self.requests = []

    def generate(self, kind, prompt, max_tokens):
        self.requests.append((kind, prompt, max_tokens))
        n = sum(k == "query" for k, _, _ in self.requests)
        text = {
            "decompose": "1. What is alpha?\n2. What is beta?",
            "query": "Query: alpha beta" if self.repeat else f"Query: topic{n} item{n}",
            "query_retry": f"Query: topic{n} other{n}",
            "answer": "Answer: forty two.",
            "check_enough": "Yes",
            "check_coverage": "1: yes\n2: yes",
            "answer_enough": self.combined,
        }[kind]
        return {"text": text, "prompt_tokens": 10, "completion_tokens": 3, "seconds": 0.1, "cached": kind in self.cached}


def run(llm):
    return SharedCallAgent(llm, BM25Retriever(PASSAGES)).run(EXAMPLE)


@pytest.mark.parametrize(
    "text, flag, draft",
    [
        ("Answer: Paris\nEnough: Yes", (True, True), "Paris"),
        ("answer: Paris\nenough: yes", (True, True), "Paris"),
        ("Answer: Paris\nENOUGH: NO.", (False, True), "Paris"),
        ("Answer: Paris\n  Enough:Yes, the passages say so", (True, True), "Paris"),
        ("Answer: Paris\nEnough: Yes\nbecause of passage one", (True, True), "Paris"),
        ("Answer: Paris", (False, False), "Paris"),
        ("Answer: Not enough information\nEnough: No", (False, True), "Not enough information"),
        ("Answer: Never Enough\nEnough: Yes", (True, True), "Never Enough"),
        ("Answer: Paris Enough: Yes", (False, False), "Paris"),
        ("Answer: Paris. Enough: yes, they do", (False, False), "Paris"),
        ("Answer: Paris\nEnough: <Yes or No>", (False, False), "Paris"),
        ("Answer: Paris\nEnough: Not sure", (False, False), "Paris"),
        ("Answer: Paris\nEnough: maybe\nEnough: Yes", (True, True), "Paris"),
        ("Answer: Paris\nEnough: No\nEnough: Yes", (False, True), "Paris"),
        ("Enough: Yes\nAnswer: Paris", (True, True), "Paris"),
        ("Paris\nEnough: Yes", (True, True), "Paris"),
        ("Answer:\nEnough: No", (False, True), ""),
        ("Answer: Enough: Yes", (False, False), ""),
        ("", (False, False), ""),
    ],
)
def test_parser(text, flag, draft):
    assert parse_enough(text) == flag
    assert parse_draft(text) == draft


def test_combined_prompt_is_the_answer_prompt_with_one_sentence_and_a_second_line():
    seen = PASSAGES[:2]
    added = " Also say whether the passages contain all the information needed to answer the question."
    combined = shared_prompts.answer_enough_prompt("Who?", seen, 1500)
    assert combined.endswith("Reply in the form:\nAnswer: <short answer>\nEnough: <Yes or No>")
    assert combined.replace(added, "").removesuffix("\nEnough: <Yes or No>") == prompts.answer_prompt("Who?", seen, 1500)
    assert combined.count(added) == 1


def test_each_step_makes_one_query_call_and_one_combined_call():
    llm = FakeLLM(repeat=False)
    trajectory = run(llm)
    assert [k for k, _, _ in llm.requests] == ["query", "answer_enough"] * 5
    assert all(set(s["calls"]) == {"query", "answer_enough"} for s in trajectory["steps"])


def test_a_repeated_query_adds_exactly_one_retry():
    llm = FakeLLM()
    trajectory = run(llm)
    assert [k for k, _, _ in llm.requests] == ["query", "answer_enough"] + ["query", "query_retry", "answer_enough"] * 4
    assert "query_retry" not in trajectory["steps"][0]["calls"]
    assert all("query_retry" in s["calls"] for s in trajectory["steps"][1:])
    assert {(k, m) for k, _, m in llm.requests} == {("query", 48), ("query_retry", 48), ("answer_enough", 64)}


def test_trajectory_has_the_declared_fields_and_loads_for_evaluation(tmp_path):
    trajectory = run(FakeLLM(repeat=False))
    assert list(trajectory) == ["id", "dataset", "question", "answer", "answer_aliases", "gold_pids", "steps"]
    first = trajectory["steps"][0]
    assert list(first) == ["step", "query", "retrieved", "draft_answer", "draft_raw", "p1_enough", "p1_parse_ok", "calls"]
    assert first["draft_answer"] == "forty two" and first["draft_raw"] == "Answer: forty two.\nEnough: Yes"
    assert first["p1_enough"] is True and first["p1_parse_ok"] is True
    pids = [r["pid"] for s in trajectory["steps"] for r in s["retrieved"]]
    assert len(pids) == 10 == len(set(pids))

    path = tmp_path / "t.jsonl"
    path.write_text(json.dumps(trajectory) + "\n", encoding="utf-8")
    loaded = load_trajectories(path)
    assert loaded == [trajectory]
    df = evaluate_shared(loaded, None)
    assert list(df["policy"]) == list(SHARED_POLICIES)


def test_queries_and_retrieval_are_those_of_the_frozen_agent():
    frozen_llm, shared_llm = FakeLLM(), FakeLLM()
    frozen = SearchAgent(frozen_llm, BM25Retriever(PASSAGES)).run(EXAMPLE)
    shared = run(shared_llm)
    queries = lambda llm: [(k, p) for k, p, _ in llm.requests if k in ("query", "query_retry")]
    assert queries(frozen_llm) == queries(shared_llm)
    assert [s["retrieved"] for s in frozen["steps"]] == [s["retrieved"] for s in shared["steps"]]


def test_draft_and_flag_never_enter_a_later_prompt():
    yes, no = FakeLLM("Answer: alpha\nEnough: Yes"), FakeLLM("Answer: gamma\nEnough: No")
    run(yes)
    run(no)
    assert [(k, p) for k, p, _ in yes.requests] == [(k, p) for k, p, _ in no.requests]


def test_an_unreadable_flag_never_stops():
    trajectory = run(FakeLLM("Answer: forty two Enough: Yes"))
    assert not any(s["p1_enough"] or s["p1_parse_ok"] for s in trajectory["steps"])
    df = evaluate_shared([trajectory], None)
    assert df.set_index("policy").loc["P1S", "stop_step"] == 5


def test_cache_use_is_stored_per_call_and_counted():
    trajectory = run(FakeLLM(cached=("query",)))
    assert trajectory["steps"][0]["calls"]["query"]["cached"] is True
    assert trajectory["steps"][0]["calls"]["answer_enough"]["cached"] is False
    counts = count_calls(trajectory["steps"])
    assert counts["calls"] == {"query": 5, "query_retry": 4, "answer_enough": 5}
    assert counts["served_from_cache"] == {"query": 5, "query_retry": 0, "answer_enough": 0}


def test_resume_is_refused_when_code_or_settings_changed(tmp_path):
    manifest = {"event": "run start", "model": "m", "settings": {"seed": 42}, "sources_sha256": {"a": "1"}}
    path = tmp_path / "run.manifest.jsonl"
    with pytest.raises(SystemExit, match="missing"):
        check_resume(path, manifest)
    path.write_text(json.dumps(manifest) + "\n" + json.dumps({"event": "run end"}) + "\n", encoding="utf-8")
    check_resume(path, manifest)
    with pytest.raises(SystemExit, match="sources_sha256"):
        check_resume(path, {**manifest, "sources_sha256": {"a": "2"}})
    with pytest.raises(SystemExit, match="model"):
        check_resume(path, {**manifest, "model": "other"})

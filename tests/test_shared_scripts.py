import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

from src.data import read_jsonl, write_jsonl
from src.shared_analysis import overhead_sample
from tests.helpers import make_traj
from tests.shared_helpers import make_shared_traj

ROOT = Path(__file__).resolve().parent.parent
TABLES = ("per_question", "summary", "errors", "stop_steps", "vs_curve", "shuffled", "signal_diagnostics", "vs_frozen")


class FakeOllama:
    def __init__(self, model, cache_path=None, **settings):
        self.cache_path = cache_path
        self.cache = {}

    def generate(self, kind, prompt, max_tokens):
        text = "Answer: Paris\nEnough: No" if kind == "answer_enough" else "Query: alpha beta"
        extra = 20 if "Enough:" in prompt else 0
        return {"text": text, "prompt_tokens": 10 + extra, "completion_tokens": 2, "seconds": 0.1, "cached": kind == "query"}


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_script(module, monkeypatch, config, *args):
    monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.1:1")
    monkeypatch.delenv("MODEL", raising=False)
    monkeypatch.setattr(sys, "argv", ["script", "--config", str(config), "--dataset", "hotpotqa", *args])
    module.main()


def write_config(tmp_path, **changes) -> Path:
    cfg = yaml.safe_load((ROOT / "configs" / "shared_call.yaml").read_text(encoding="utf-8"))
    cfg["paths"] = {"data_dir": str(tmp_path / "data"), "results_dir": str(tmp_path / "results")}
    for section, values in changes.items():
        cfg[section].update(values)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


def write_corpus(tmp_path, pids):
    data = tmp_path / "data" / "processed" / "hotpotqa"
    data.mkdir(parents=True, exist_ok=True)
    write_jsonl(data / "corpus.jsonl", [{"pid": p, "title": p, "text": f"alpha beta {p}"} for p in pids])
    return data


def test_config_copies_the_frozen_settings():
    default = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))
    shared = yaml.safe_load((ROOT / "configs" / "shared_call.yaml").read_text(encoding="utf-8"))
    assert shared["agent"].pop("combined_max_tokens") == 64
    assert shared == default


def test_run_script_is_resumable_and_writes_a_manifest(tmp_path, monkeypatch):
    data = write_corpus(tmp_path, [f"p{i}" for i in range(12)])
    questions = [{"id": f"q{i}", "dataset": "hotpotqa", "question": "alpha?", "answer": "Paris", "answer_aliases": [], "gold_pids": ["p1"]} for i in range(3)]
    write_jsonl(data / "pilot.jsonl", questions)
    config = write_config(tmp_path)
    module = load_script("run_shared_agent")
    monkeypatch.setattr(module, "OllamaLLM", FakeOllama)
    out = tmp_path / "results" / "trajectories" / "hotpotqa_pilot_shared.jsonl"
    manifest = out.with_suffix(".manifest.jsonl")

    run_script(module, monkeypatch, config, "--split", "pilot", "--limit", "1")
    first = out.read_text(encoding="utf-8")
    assert [t["id"] for t in read_jsonl(out)] == ["q0"]

    run_script(module, monkeypatch, config, "--split", "pilot", "--limit", "2")
    assert out.read_text(encoding="utf-8").startswith(first)
    assert [t["id"] for t in read_jsonl(out)] == ["q0", "q1"]

    rows = read_jsonl(manifest)
    assert [r["event"] for r in rows] == ["run start", "run end"] * 2
    start, end = rows[0], rows[1]
    assert start["settings"]["combined_max_tokens"] == 64
    for name in ("src/agent.py", "src/prompts.py", "src/shared_agent.py", "src/shared_prompts.py", "scripts/run_shared_agent.py", str(config)):
        assert len(start["sources_sha256"][name]) == 64
    assert start["llm_cache"]["path"].endswith("llm_cache.jsonl") and start["llm_cache"]["entries_at_start"] == 0
    assert end["questions_finished"] == 1 and end["llm_cache"]["used"] is True
    assert end["llm_cache"]["served_from_cache"] == {"query": 5, "query_retry": 0, "answer_enough": 0}

    changed = write_config(tmp_path, agent={"combined_max_tokens": 70})
    before = out.read_text(encoding="utf-8"), manifest.read_text(encoding="utf-8")
    with pytest.raises(SystemExit, match="differ"):
        run_script(module, monkeypatch, changed, "--split", "pilot")
    assert (out.read_text(encoding="utf-8"), manifest.read_text(encoding="utf-8")) == before


def test_overhead_script_saves_the_declared_sample_without_the_cache(tmp_path, monkeypatch):
    write_corpus(tmp_path, [f"x{i}{s}" for i in range(5) for s in "ab"])
    config = write_config(tmp_path, data={"n_questions": 110})
    trajectories = tmp_path / "results" / "trajectories"
    trajectories.mkdir(parents=True)
    ids = [f"m{i:03d}" for i in range(110)]
    write_jsonl(trajectories / "hotpotqa_main.jsonl", [make_traj(list("abcde"), qid=q) for q in ids])
    module = load_script("measure_shared_overhead")
    created = []
    monkeypatch.setattr(module, "OllamaLLM", lambda *a, **k: created.append(k) or FakeOllama(*a, **k))

    run_script(module, monkeypatch, config)
    out = trajectories / "hotpotqa_shared_overhead.jsonl"
    rows = read_jsonl(out)
    assert [(r["id"], r["step"]) for r in rows] == overhead_sample(ids)
    assert created[0]["cache_path"] is None
    assert rows[0]["combined"]["prompt_tokens"] - rows[0]["plain"]["prompt_tokens"] == 20
    assert read_jsonl(out.with_suffix(".manifest.jsonl"))[0]["evidence_sha256"]

    run_script(module, monkeypatch, config)
    assert read_jsonl(out) == rows and len(created) == 1


def write_study(tmp_path):
    trajectories = tmp_path / "results" / "trajectories"
    trajectories.mkdir(parents=True)
    sizes = {"pilot": 6, "main": 110, "confirm": 12}
    for split, n in sizes.items():
        ids = [f"{split}{i:03d}" for i in range(n)]
        p1 = lambda i: [i % 2 == 0, i % 3 == 0, False, False, i % 5 == 0]
        drafts = lambda i: ["Paris" if i % 2 == 0 else "Rome", "Rome", "Paris", "Paris", "Paris"]
        write_jsonl(trajectories / f"hotpotqa_{split}.jsonl", [make_traj(drafts(i), p1=p1(i), qid=q) for i, q in enumerate(ids)])
        write_jsonl(trajectories / f"hotpotqa_{split}_shared.jsonl", [make_shared_traj(drafts(i), p1=p1(i), qid=q) for i, q in enumerate(ids)])
    return trajectories


def test_evaluation_script_writes_every_declared_output(tmp_path, monkeypatch, capsys):
    trajectories = write_study(tmp_path)
    config = write_config(tmp_path, data={"n_pilot": 6})
    module = load_script("run_shared_eval")
    results = tmp_path / "results"
    fast = ("--bootstrap", "50", "--permutations", "50")

    run_script(module, monkeypatch, config, "--split", "pilot", *fast)
    assert "pilot gate" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="measure_shared_overhead"):
        run_script(module, monkeypatch, config, "--split", "main", *fast)

    main_ids = [t["id"] for t in read_jsonl(trajectories / "hotpotqa_main.jsonl")]
    rows = [
        {"id": q, "step": s, "plain": {"prompt_tokens": 10, "completion_tokens": 1}, "combined": {"prompt_tokens": 12, "completion_tokens": 2}}
        for q, s in overhead_sample(main_ids)
    ]
    (trajectories / "hotpotqa_shared_overhead.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    for split in ("main", "confirm", "pooled"):
        run_script(module, monkeypatch, config, "--split", split, *fast)
    assert "declared criterion" in capsys.readouterr().out

    for name in ("hotpotqa_pilot", "hotpotqa_main", "hotpotqa_confirm", "hotpotqa_pooled"):
        for table in TABLES:
            assert (results / "tables" / f"{name}_shared_{table}.csv").exists(), (name, table)
        for cost in ("searches", "tokens"):
            assert (results / "figures" / f"{name}_shared_f1_vs_{cost}.png").exists()
    per_question = pd.read_csv(results / "tables" / "hotpotqa_pooled_shared_per_question.csv")
    assert per_question["id"].nunique() == 122 and "tokens_plain_baseline" in per_question.columns
    p0 = per_question[per_question["policy"] == "P0_k1"].iloc[0]
    assert p0["tokens"] - p0["tokens_plain_baseline"] == 3
    errors = pd.read_csv(results / "tables" / "hotpotqa_pooled_shared_errors.csv")
    assert "P1S" in set(errors["policy"])

    write_jsonl(trajectories / "hotpotqa_confirm_shared.jsonl", read_jsonl(trajectories / "hotpotqa_confirm_shared.jsonl")[:5])
    with pytest.raises(ValueError, match="finish the run first"):
        run_script(module, monkeypatch, config, "--split", "confirm", *fast)

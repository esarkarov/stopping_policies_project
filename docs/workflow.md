# Project workflow

How the pipeline is built, which module does what, and how data moves between the steps. Policies are in [stopping_policies.md](stopping_policies.md), the experimental design in [methodology.md](methodology.md), metrics and result files in [evaluation.md](evaluation.md), commands in [reproduction.md](reproduction.md).

## 1. Idea in one paragraph

A small language model (Qwen3.5-4B served by Ollama) answers a multi-hop question with a BM25 search tool. The agent **always runs five search steps** and saves everything it does at each step (query, retrieved passages, draft answer, and the outputs of two stopping checks). Stopping policies are applied **afterwards** to these saved trajectories: a policy only chooses after which step the draft answer counts as the final answer. Because every policy sees the same trajectory, differences between policies come from the stopping rule alone.

Three rules follow from this design and are relied on everywhere in the code:

- **No-feedback rule.** The stopping checks are computed at every step but their outputs never enter a later prompt, so the agent behaves identically whichever policy is evaluated.
- **Per-policy cost accounting.** All calls were made anyway, so the cost of a policy is the sum of the calls that policy would have needed ([stopping_policies.md](stopping_policies.md#3-cost-accounting)).
- **Evaluation needs no model.** Everything after `scripts/run_agent.py` (and the optional P(yes) replay) is computed from saved files.

## 2. Pipeline

```mermaid
flowchart LR
    A[download_data.py] --> B[prepare_data.py]
    B --> C[run_agent.py<br/>needs the model]
    C --> D[(results/trajectories/<br/>*.jsonl)]
    D --> E[run_eval.py]
    E --> F[(per-question and summary tables)]
    F --> G[run_analysis.py]
    D --> G
    D --> H[run_variants.py]
    D --> I[run_pooled.py]
    D --> J[run_p1_logprobs.py<br/>needs the model]
    J --> K[(*.p1_logprobs.jsonl)]
    K --> G
```

| Step | Script | Reads | Writes |
|---|---|---|---|
| 1. Download | `scripts/download_data.py` | web | `data/raw/` |
| 2. Prepare | `scripts/prepare_data.py` | `data/raw/` | `data/processed/<dataset>/` (corpus, question sets, `stats.json`) |
| 3. Run agent | `scripts/run_agent.py` | question set, corpus | `results/trajectories/<dataset>_<split>.jsonl`, `.manifest.jsonl` |
| 4. P(yes) replay (optional) | `scripts/run_p1_logprobs.py` | trajectories | `results/trajectories/<name>.p1_logprobs.jsonl` |
| 5. Evaluate | `scripts/run_eval.py` | trajectories | `results/tables/`, `results/figures/` |
| 6. Analyse | `scripts/run_analysis.py` | trajectories, per-question table | `results/tables/`, `results/figures/` |
| 7. Variants | `scripts/run_variants.py` | trajectories, P(yes) files | `results/tables/` |
| 8. Pool | `scripts/run_pooled.py` | main and confirm trajectories | `results/tables/`, `results/figures/` |

Steps 3 and 4 need the model. Steps 5 to 8 can be repeated at any time from the committed files.

## 3. Modules

| Module | Responsibility |
|---|---|
| `src/config.py` | Loads `configs/default.yaml` |
| `src/data.py`, `src/hotpot_convert.py` | Dataset loaders, corpus building, question sampling |
| `src/retriever.py` | BM25 retriever over the corpus |
| `src/llm.py` | Ollama wrapper with an on-disk cache |
| `src/prompts.py` | The six prompts |
| `src/agent.py` | The five-step agent and the output parsers |
| `src/manifest.py` | Run manifest (code hashes, model and server versions) |
| `src/policies.py` | Stop rules, variants, cost accounting |
| `src/metrics.py` | Answer normalisation, EM, F1 |
| `src/evaluate.py` | Applies policies to trajectories, summaries, error categories |
| `src/stats.py` | Bootstrap confidence intervals |
| `src/analysis.py` | Stop steps, failures, signal quality, shuffled-stop baseline, matched-cost comparison, P(yes) thresholds |
| `src/replay.py` | P(yes) replay of the P1 check |
| `src/pooled.py` | Pools main and confirm trajectories |
| `src/plots.py` | Figures |

## 4. The search agent

`SearchAgent.run(example)` in `src/agent.py` produces one trajectory per question.

1. **Decompose** (once). The model writes 2 to 4 numbered sub-questions (`parse_subquestions`, at most 4). If nothing parses, the question itself is the only sub-question. They are used only by P3.
2. For each search step 1 to 5:
   1. **Query.** The model writes a keyword query from the question, the passages found so far and the earlier queries (`parse_query` reads the `Query:` line).
   2. **Retry guard.** If the query's token set has Jaccard overlap of at least 0.8 with any earlier query, the model is asked once more with `retry_query_prompt`. The retry's query is used even if it is again similar. The retry is a real call and is counted in the cost of every policy.
   3. **Retrieve.** BM25 returns the top 2 passages (`passages_per_step`) not yet seen for this question.
   4. **Answer.** A draft answer from all passages seen so far (`parse_answer`: first non-empty line after `Answer:`, quotes and trailing full stop removed).
   5. **P1 check.** "Do the passages contain all the information needed?" (`parse_yes_no`: the reply must start with "yes").
   6. **P3 check.** One `n: yes|no` line per sub-question (`parse_coverage`; a missing line counts as "no").

### Prompts (`src/prompts.py`)

| Function | Used for | Expected output | Max new tokens |
|---|---|---|---|
| `decompose_prompt` | Sub-questions | Numbered lines | 150 |
| `query_prompt` | Search query | `Query: <query>` | 48 |
| `retry_query_prompt` | Query after a repeat | `Query: <query>` | 48 |
| `answer_prompt` | Draft answer | `Answer: <short answer>` | 48 |
| `enough_prompt` | P1 check | Yes or No | 4 |
| `coverage_prompt` | P3 check | `1: yes` style lines | 64 |

Passages are shown as `[i] <title>: <text>` with each text cut to `max_passage_chars` (1500).

### Retriever (`src/retriever.py`)

`BM25Retriever` wraps `rank_bm25.BM25Okapi` over `"<title> <text>"` of every passage. Tokens are lower-cased `\w+` matches. Ties keep corpus order, so search is deterministic. The search covers the **whole corpus of the dataset**, not only the passages attached to the question.

### Model wrapper (`src/llm.py`)

`OllamaLLM.generate(kind, prompt, max_tokens)` calls Ollama `chat` with the configured temperature, seed, `num_ctx` and `think`. It retries up to three times (5 s apart) on connection or response errors and returns the text plus `prompt_tokens`, `completion_tokens` and `seconds`.

Responses are cached in `results/cache/llm_cache.jsonl`, keyed by the SHA-256 of `[model, temperature, think, num_ctx, seed, max_tokens, prompt]`. A rerun reuses earlier responses and their recorded token counts. The cache is not in git.

## 5. File formats

### Trajectory (`results/trajectories/<dataset>_<split>.jsonl`, one line per question)

```text
id, dataset, question, answer, answer_aliases, gold_pids
subquestions     list of strings
decompose_call   {prompt_tokens, completion_tokens, seconds}
decompose_raw    raw model text
steps            list of 5 step records
```

| Step field | Meaning |
|---|---|
| `step` | 1 to 5 |
| `query` | Query actually used (after a retry, if any) |
| `retrieved` | New passages of this step: `pid`, `title`, `score` |
| `draft_answer`, `draft_raw` | Parsed and raw answer |
| `p1_enough`, `p1_raw` | P1 verdict (boolean) and raw reply |
| `p3_covered`, `p3_raw` | One boolean per sub-question, and raw reply |
| `calls` | Usage per call: `query`, `answer`, `check_enough`, `check_coverage`, and `query_retry` if a retry happened |

`run_agent.py` appends one line per finished question and skips ids already in the file, so an interrupted run resumes where it stopped.

### Manifest (`<dataset>_<split>.manifest.jsonl`)

`run_agent.py` appends one line each time it starts work on a split (a resumed run adds a line). It records the UTC time, dataset, split, number of questions to run, model and settings, git commit / `describe` / dirty flag, Ollama version, model digest, and the SHA-256 of `src/agent.py`, `src/prompts.py`, `src/llm.py` and `src/retriever.py`. The hashes make an accidental change of the agent code visible.

### P(yes) replay (`<dataset>_<split>.p1_logprobs.jsonl`)

`scripts/run_p1_logprobs.py` re-sends the P1 prompt for every saved step with the passages seen up to that step, asks Ollama for token log-probabilities, and stores per step `p_yes = P(yes) / (P(yes) + P(no))` for the first generated token, the reply text, and whether the replayed verdict equals the stored one. The greedy P1 policy always uses the stored verdicts; the replay only feeds the threshold analysis.

## 6. Extending the code

- **New stopping policy.** Add a stop function and register it in `stop_step` in `src/policies.py`; add its cost rule to `policy_cost`; add its name to `ADAPTIVE` (or `VARIANTS`); add a test in `tests/test_policies.py`. If it needs a signal that is not stored in the step record, the agent must save it and all trajectories must be regenerated.
- **New dataset.** Add a loader to `LOADERS` and the file name to `RAW_FILES` in `src/data.py`, download logic in `scripts/download_data.py`, and the name to `data.datasets` and to the `--dataset` choices of the scripts.
- **New model.** Set `model` in `configs/default.yaml` or `MODEL` in the environment. The cache key includes the model name.
- **Changed prompts or agent logic.** Saved trajectories are then no longer comparable; the manifest hashes show such a change.

## 7. Shared-call agent

A second agent, `SharedCallAgent`, merges the sufficiency check into the answer call. It lives in new files; the frozen agent of section 4 is unchanged. The no-feedback rule still holds: the draft and the flag never enter a later prompt. Declaration: [shared_call_preregistration.md](shared_call_preregistration.md); results: [shared_call_results.md](shared_call_results.md).

```mermaid
flowchart LR
    A[run_shared_agent.py<br/>needs the model] --> B[(results/trajectories/<br/>*_shared.jsonl)]
    B --> C[measure_shared_overhead.py<br/>needs the model]
    C --> D[(*_shared_overhead.jsonl)]
    B --> E[run_shared_eval.py]
    D --> E
    E --> F[(*_shared_* tables and figures)]
```

Each of the five steps makes a query call (and a retry call if the query repeats), a BM25 search and one combined call (`answer_enough`) that returns `Answer:` and `Enough:`. There is no decomposition call.

| Module | Responsibility |
|---|---|
| `configs/shared_call.yaml` | Settings, including `agent.combined_max_tokens` |
| `src/shared_prompts.py` | The combined prompt |
| `src/shared_agent.py` | `SharedCallAgent`, flag and draft parsers, call counts, run manifest records, resume check |
| `src/shared_policies.py` | Stop rules and cost of `P0_k`, `P1S`, `P2`, `Oracle` |
| `src/shared_analysis.py` | `tokens_plain_baseline`, matched-cost tables, pilot gate, comparison with the frozen study, overhead sample and table |

| Script | Reads | Writes |
|---|---|---|
| `scripts/run_shared_agent.py` | question set, corpus | `results/trajectories/<dataset>_<split>_shared.jsonl`, `.manifest.jsonl` |
| `scripts/measure_shared_overhead.py` | frozen main trajectories, corpus | `results/trajectories/<dataset>_shared_overhead.jsonl`, `.manifest.jsonl` |
| `scripts/run_shared_eval.py` | shared trajectories, frozen trajectories, overhead file | `results/tables/`, `results/figures/` ([evaluation.md](evaluation.md#4-output-files)) |

### Shared trajectory

Top-level fields: `id`, `dataset`, `question`, `answer`, `answer_aliases`, `gold_pids`, `steps`.

| Step field | Meaning |
|---|---|
| `step` | 1 to 5 |
| `query` | Query actually used |
| `retrieved` | New passages of this step |
| `draft_answer`, `draft_raw` | Parsed draft and raw reply of the combined call |
| `p1_enough`, `p1_parse_ok` | The flag, and whether an `Enough:` line was read; without one the flag is false |
| `calls` | Usage per call: `query`, `query_retry` if used, `answer_enough`; each with `prompt_tokens`, `completion_tokens`, `seconds` and `cached` |

### Manifest

`run_shared_agent.py` appends a `run start` line and, when it ends, a `run end` line. The start line has the fields of section 5, plus `settings.combined_max_tokens`, `sources_sha256` extended with the config and the shared files it runs, and `llm_cache` (cache path and number of entries at start). The end line records `questions_finished` and `llm_cache` with `used`, `calls` and `served_from_cache` per call type. A resumed run first compares model, settings and source hashes with the earlier start lines and stops if they differ. The overhead manifest has a start line only, with `evidence_sha256` of the frozen main trajectories.

# Shared-call P1: declaration made before the new agent was run

In the frozen study (tag `freeze-v1`), P1 asks a separate Yes/No question after every search, and at equal average token cost no adaptive policy beat the fixed budget ([results.md](results.md)). The column `tokens_shared` only gives a lower bound for a shared check, which an implementation with one combined call per step cannot reach. This experiment replaces that estimate with runs of an agent that produces the draft answer and the sufficiency flag in one call.

This declaration was written before the new agent was implemented, so no data of the new agent existed. The main and confirm questions are not new: they were used in the frozen study, and the confirm set also judged the post-hoc variants. The combined prompt is developed on the pilot questions only.

## Question

Does merging the sufficiency check into the answer call make P1 better than a fixed search budget at matched cost in tokens?

## Design

The agent is a new variant in new files. `src/agent.py`, `src/prompts.py`, `src/llm.py`, `src/retriever.py` and `configs/default.yaml` are not changed. Settings are in `configs/shared_call.yaml`: `qwen3.5:4b`, temperature 0, thinking off, context 4096, seed 42, 5 steps, 2 new passages per search and passages cut to 1500 characters, all as in the frozen study, plus a limit of 64 new tokens for the combined call.

Each of the five steps makes:

1. one query call (48 new tokens), and one retry call if the query repeats an earlier one (Jaccard overlap of at least 0.8), with the frozen prompts and parsers;
2. a BM25 search for the top 2 passages not yet seen;
3. one combined call that returns the draft answer and the sufficiency flag.

There is no decomposition call and no separate check call; P3 is out of scope. The draft and the flag never enter a later prompt, so queries and retrieved passages should equal those of the frozen trajectories, apart from model nondeterminism.

Combined prompt, first version (the frozen answer prompt with one added sentence and a second reply line):

```text
Answer the question using the passages below. Give a short answer of a few words with no explanation. If the passages are not enough, give your best guess. Also say whether the passages contain all the information needed to answer the question.

Question: {question}

Passages:
{passages}

Reply in the form:
Answer: <short answer>
Enough: <Yes or No>
```

Parsing:

- The flag is read from the first line that starts with `Enough:` (leading spaces allowed, any case) followed by Yes or No as a whole word. Later text on the line is ignored.
- Before the draft is read with the frozen `parse_answer`, lines that start with `Enough:` are removed, and an `Enough: Yes` or `Enough: No` inside another line is cut together with the rest of that line.
- If no line qualifies (flag missing, unreadable or only inside another line), the flag is "No", so it never stops the agent, and `p1_parse_ok` is false.

Trajectories keep the existing top-level fields `id`, `dataset`, `question`, `answer`, `answer_aliases`, `gold_pids` and `steps`. Each step stores `step`, `query`, `retrieved`, `draft_answer`, `draft_raw`, `p1_enough`, `p1_parse_ok` and `calls` (`query`, `query_retry` if used, `answer_enough`).

## Policies

All policies are applied offline to the new trajectories, so fixed budgets and adaptive policies are paired. The final answer is the draft of the stop step s.

| Name | Stops at |
|---|---|
| `P0_k1` to `P0_k5` | s = k |
| `P1S` | the first search where the flag is "Yes"; search 5 if none |
| `P2` | the first search s >= 2 where the draft equals the previous draft after normalisation and is not an abstention (existing rule); search 5 if none |
| `Oracle` | the first search with an exact-match draft, otherwise the search with the best F1 (existing rule); uses gold answers and is a reference only |

## Cost

`searches` is s. `tokens` are Ollama prompt plus completion tokens of the calls a policy needs.

| Policy | Calls charged |
|---|---|
| `P0_k`, `Oracle` | queries and retries of steps 1 to s, and the combined call of step s |
| `P1S`, `P2` | queries and retries of steps 1 to s, and the combined call of every step 1 to s |

`P1S` and `P2` both need a draft at every step, so they cost the same at the same stop step.

## Overhead bias and sensitivity

The combined call is longer than a plain answer call. This raises the cost of `P0_k`, which does not need the flag, and so favours `P1S` in the matched-cost comparison. The column `tokens_plain_baseline` is `tokens - n * overhead`:

| Policy | n (calls that would be plain answer calls) |
|---|---|
| `P0_k`, `Oracle` | 1 |
| `P2` | s |
| `P1S` | 0 |

`overhead` is the mean difference in prompt plus completion tokens, combined call minus plain answer call, on identical evidence, with one value per dataset. It is used as measured and treated as a constant: its sampling error is not part of the intervals.

Overhead sample, per dataset:

- 100 distinct main questions: the ids of the frozen main trajectories are sorted and 100 are drawn with `random.Random(42).sample`. The first 20 drawn are used at step 1, the next 20 at step 2, and so on up to step 5.
- The evidence is the passages retrieved up to that step in the frozen trajectory (`passages_seen` in `src/replay.py`).
- Each evidence set is sent once with the frozen answer prompt (48 new tokens) and once with the frozen combined prompt (64 new tokens), with the model settings above.
- It is measured after tag `shared-v1`. The raw rows are committed as `results/trajectories/<dataset>_shared_overhead.jsonl`. The mean differences are reported overall and per step.

Ollama's prompt token counts are full counts also when prompts share a beginning: in the saved trajectories the retry prompt, which extends the query prompt sent just before, always has 42 to 70 more prompt tokens.

## Pilot (go or no-go)

The 30 pilot questions per dataset are used only to debug the prompt and the parser. Pilot data are not part of any comparison used for the criterion.

- The combined prompt may be revised at most 2 times. Parser fixes are listed but are not counted as revisions.
- Revisions address the reading of the reply or a flag that nearly always fires at step 1. They are not selected by pilot F1 or token cost.
- The pilot passes only if, in each dataset, `p1_parse_ok` is true in at least 95% of all 150 steps (143 or more) and the flag is "Yes" at step 1 for less than 90% of the 30 questions (26 or fewer). Both datasets must pass with the same prompt and parser.
- If the pilot still fails after the second revision, the experiment stops, the main and confirm sets are not run, and the failure is reported.
- Every prompt version, parser fix and pilot count is recorded in a "Pilot log" section added at the end of this file before the freeze. The sections above are not edited. The pilot trajectories of every prompt version are kept.
- After a pass, the agent, prompt, parser and configuration are frozen at tag `shared-v1`.

## Main and confirm runs

Main (300) and confirm (400) questions per dataset are run only after `shared-v1`, on the same question ids as the frozen study. All 700 questions per dataset are run; the runs are not stopped or extended because of interim results.

The run script uses the same response cache file as the frozen agent runs (`results/cache/llm_cache.jsonl`). A cached call reuses the reply, token counts and time of an earlier run. The report of the new runs states whether the cache was used and how many calls of each type it served.

## Decision criterion

Primary analysis: pooled main and confirm (700 questions per dataset), policy `P1S`. The quantity is the F1 gap between `P1S` and the fixed-budget policy of equal average cost, a mixture of the two neighbouring `P0_k` of the new trajectories (`compare_to_curve`), with paired bootstrap intervals (10,000 resamples, seed 42).

- `P1S` counts as an improvement on a dataset only if the 99% interval of this gap is above zero in both `tokens` and `tokens_plain_baseline`. 95% intervals are also reported.
- If the average cost of `P1S` lies outside the cost range from `P0_k1` to `P0_k5`, there is no token comparison. It is reported as "no comparison", not dropped, and the criterion is not met. This applies to each of the two cost columns.
- A result on one dataset only is described as dataset-specific.
- No other analysis supports a claim of improvement.

Secondary analyses, reported with 95% and 99% intervals: `P1S` at equal searches; `P1S` in EM; `P2` at equal `tokens`, `tokens_plain_baseline` and searches; main and confirm separately.

## Comparison with the frozen study

Descriptive, paired on the same question ids:

- F1 of each `P0_k`, new minus frozen, to show whether the combined prompt changes draft quality (95% intervals).
- `P1S` minus the frozen `P1` in F1, searches and tokens (95% intervals).
- `P1S` against the frozen fixed-budget curve: the frozen `P0_k` F1 and tokens (plain answer call) are mixed to the average tokens of `P1S` (95% and 99% intervals, "no comparison" if outside the range). This compares two separate runs.
- Share of steps with the same query and the same retrieved passages as the frozen trajectory.

## Diagnostics

- Parse-ok rate, overall and per step.
- Rate of "Yes" per step.
- Stop-step distribution.
- Shuffled-stop baseline for `P1S` and `P2` (2,000 permutations, seed 42).
- F1 and EM of the drafts at steps where a signal fires and where it does not.
- Error categories: correct, over-searching, premature stop, not caused by stopping.
- Use of the response cache.

## Projection made before any run (not a result)

The projection uses the frozen pooled trajectories (700 per dataset) and assumes that the new agent stops where the frozen `P1` stopped and writes the same drafts. Cost is then the queries and retries up to the stop plus the plain answer call of every step up to the stop (`policy_cost("P2", trajectory, stop_p1(trajectory))`), without prompt overhead.

| Pooled, n = 700 per dataset | HotpotQA | MuSiQue |
|---|---|---|
| Frozen `P1`, tokens | 3433 | 7578 |
| `tokens_shared` lower bound for `P1`, tokens | 2053 | 4531 |
| Projected shared-call `P1`, tokens | about 2846 | about 6578 |
| Frozen `P0_k5`, tokens | 5865 | 6111 |
| Projected F1 gap to the equal-token fixed budget, 99% interval | -0.004 [-0.029, 0.022] | no comparison |

The expectation is therefore parity or slightly below on HotpotQA, and no token comparison on MuSiQue unless the new flag fires earlier than the frozen check. These numbers come from the frozen agent. They are not a result of this experiment and are not used to judge it.

## Planned outputs

`<name>` is `<dataset>_pilot`, `<dataset>_main`, `<dataset>_confirm` or `<dataset>_pooled` (main and confirm).

| File | Content |
|---|---|
| `results/trajectories/<dataset>_<split>_shared.jsonl` and `.manifest.jsonl` | New trajectories and run manifest |
| `results/trajectories/<dataset>_shared_overhead.jsonl` | Raw rows of the overhead sample |
| `results/tables/<name>_shared_per_question.csv` | One row per question and policy, including `tokens_plain_baseline` |
| `results/tables/<name>_shared_summary.csv` | Means and bootstrap intervals per policy |
| `results/tables/<name>_shared_errors.csv` | Error categories |
| `results/tables/<name>_shared_stop_steps.csv` | Stop-step distribution |
| `results/tables/<name>_shared_vs_curve.csv` | Matched-cost comparison in searches, `tokens` and `tokens_plain_baseline`, 95% and 99% |
| `results/tables/<name>_shared_shuffled.csv` | Shuffled-stop baseline |
| `results/tables/<name>_shared_signal_diagnostics.csv` | Parse-ok rate, "Yes" rate and signal quality per step |
| `results/tables/<name>_shared_vs_frozen.csv` | Comparison with the frozen study |
| `results/figures/<name>_shared_f1_vs_searches.png`, `_f1_vs_tokens.png` | F1 against average cost |

## Reporting

All results will be reported, whichever way they go: both datasets, every policy listed above, the intervals, "no comparison" cases, negative results and a failed pilot. The criterion is not changed after any result outside the pilot has been seen. Any departure from this declaration is listed in the results note with its reason.

## Pilot log

The pilot ran once on Colab (T4) at commit `f1d7f81` with Ollama 0.40.5 and model digest `d8b0f5e9760c`. No call was served from the response cache.

| Prompt version | Parser fixes | Dataset | `p1_parse_ok` (needs 143 of 150) | "Yes" at step 1 (needs 26 of 30 or fewer) | Gate |
|---|---|---|---|---|---|
| first, as declared above | none | HotpotQA | 150 of 150 | 26 of 30 | pass |
| first, as declared above | none | MuSiQue | 150 of 150 | 17 of 30 | pass |

No prompt revision and no parser fix was made.

Both pilot manifests record `dirty: true`. The notebook replaces the tracked `results/` folder with a link to Google Drive after cloning, so git reports the committed result files as deleted. All eight `sources_sha256` values in each manifest equal the hashes of the same files at commit `f1d7f81`. Files that the manifests do not list are not covered by this check. Later runs from the same notebook record the same flag.

Files frozen at `shared-v1`:

| File | Content | sha256 |
|---|---|---|
| `src/shared_prompts.py` | combined prompt | `8bd71b34337f5458cb70d8b5643826deccab494302e8f3cc3a53587eb4c720e0` |
| `src/prompts.py` | query, retry and plain answer prompts, passage format | `4670e9043b51314df2674b38413ea75344581465d61f95c1f5079c9dbc55baef` |
| `src/shared_agent.py` | agent, flag and draft parsers | `858ee1355e81273eae07f77c72533b61b63f9d1136f5ef7d43487dcacf90a2f2` |
| `src/agent.py` | query and answer parsers, repeat rule | `ad00eac41d07b2e9ac7e16ca798af4786ea86fa05465ed9e9b3b107323667d3a` |
| `src/llm.py` | model wrapper and cache | `9b11b943a8ec254730c7f813ceef3dbad2d565b760eb8704d09dbf5239f31bf8` |
| `src/retriever.py` | BM25 | `f6e118dfb4f0b54fe916c238eb8315a85f8b43aa54924a88aaae881c352b2e2e` |
| `configs/shared_call.yaml` | settings | `5818a634d3aed677d43a80502acf80684a735a73432e2d4c92a448f4d300158f` |
| `scripts/run_shared_agent.py` | run script | `7d62d3845f279e2c2dbd9e931337eb36d8d0fbc01fe1786d4e991338d2a0b3a9` |

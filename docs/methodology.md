# Experimental setup and methodology

Datasets, model, question sets, what `freeze-v1` means, and the decisions behind the design. Metrics and statistics are in [evaluation.md](evaluation.md); commands are in [reproduction.md](reproduction.md).

## 1. Setup

| Item | Value | Where defined |
|---|---|---|
| Model | `qwen3.5:4b` via Ollama, temperature 0, thinking off, context 4096 tokens, seed 42 | `configs/default.yaml` |
| Retrieval | BM25 (`rank_bm25`) over the whole corpus of the dataset, 2 new passages per search | `src/retriever.py`, config `agent.passages_per_step` |
| Agent | 5 search steps per question, passages cut to 1500 characters | config `agent.*` |
| Datasets | HotpotQA (distractor dev set, 7,405 questions) and MuSiQue-Ans (answerable dev questions, 2,417) | `src/data.py` |
| Question sets per dataset | pilot 30, main 300, confirm 400 | config `data.*` |

### Configuration keys (`configs/default.yaml`)

| Key | Value | Meaning |
|---|---|---|
| `model` | `qwen3.5:4b` | Model name in Ollama |
| `temperature`, `think`, `num_ctx` | `0`, `false`, `4096` | Greedy decoding, no thinking mode, context window |
| `agent.max_steps` | `5` | Search steps per question |
| `agent.passages_per_step` | `2` | New passages per search |
| `agent.max_passage_chars` | `1500` | Passage length in prompts |
| `data.seed` | `42` | Sampling, model sampler, bootstrap and permutation seed |
| `data.n_questions`, `data.n_pilot`, `data.n_confirm` | `300`, `30`, `400` | Set sizes |
| `data.datasets` | `[hotpotqa, musique]` | Datasets processed |
| `paths.data_dir`, `paths.results_dir` | `data`, `results` | Locations |

Changing `n_questions` or `n_pilot` changes which questions are in the main set (section 3), so saved trajectories would no longer match the question files.

Environment variables: `MODEL` overrides the model for the model-based scripts; `OLLAMA_HOST` sets the Ollama address (`http://ollama:11434` inside Docker Compose, `http://localhost:11434` otherwise).

## 2. Data

`scripts/download_data.py` fetches the dev sets into `data/raw/`: HotpotQA from the official server (with a Hugging Face parquet fallback converted by `src/hotpot_convert.py`), MuSiQue from Google Drive via `gdown` (manual instructions are printed if this fails).

`scripts/prepare_data.py` writes to `data/processed/<dataset>/`:

| File | Content |
|---|---|
| `corpus.jsonl` | `pid`, `title`, `text` for every passage of every dev question, deduplicated by `pid` and sorted (66,635 passages for HotpotQA, 21,100 for MuSiQue) |
| `pilot.jsonl`, `main.jsonl`, `confirm.jsonl` | `id`, `dataset`, `question`, `answer`, `answer_aliases`, `gold_pids` |
| `stats.json` | Seed, dev size, corpus size, split sizes |

- `pid` is the first 12 hex characters of `sha1("<title>\n<text>")`, so identical passages share an id.
- Gold passages: HotpotQA titles listed in `supporting_facts`; MuSiQue passages marked `is_supporting`. Only MuSiQue has `answer_aliases`.
- The corpus is the union of the dev questions' passages, so retrieval can return passages that belong to other questions.

## 3. Question sets

Sampling uses `random.Random(seed)` on question ids sorted alphabetically, so it does not depend on file order.

| Set | How it is drawn | Role |
|---|---|---|
| pilot | first `n_pilot` of one sample of `n_questions + n_pilot` ids | developing and testing prompts, parsers and the agent |
| main | the remaining `n_questions` of that sample | first experiment; development set for the post-hoc variants |
| confirm | `n_confirm` ids sampled from the questions in neither pilot nor main | held-out set for the variants |

The three sets are disjoint. `tests/test_data.py` checks that adding the confirm set does not change the main set. Pooled results combine main and confirm (700 questions per dataset) for the frozen policies and for the shared-call experiment (section 8), whose primary analysis was declared as pooled.

## 4. The role of `freeze-v1`

`freeze-v1` is a git tag. At that tag the prompts, agent, retriever, model settings and the policies P0 to P3 and Oracle were fixed, and the main runs were produced with that code. The main questions were run only after the tag.

- The confirm runs used the same agent files (`src/agent.py`, `src/prompts.py`, `src/llm.py`, `src/retriever.py`) at tag `confirm-v2`. This can be checked: `git diff --stat freeze-v1 HEAD -- src/agent.py src/prompts.py src/llm.py src/retriever.py` should print nothing.
- Evaluation and analysis code changed after the tag (new analyses, variants, pooling). These changes do not touch how trajectories are produced.
- To reproduce only the first experiment, check out `freeze-v1` and evaluate `--split main` ([reproduction.md](reproduction.md#5-reproducing-the-saved-results)).

## 5. Fairness considerations

- All policies are evaluated on identical trajectories; only the stopping rule differs.
- Each policy is charged for the calls it needs, including retries, checks and the decomposition call.
- Adaptive policies are compared to fixed budgets at **equal average cost** (a mixture of the two neighbouring fixed budgets), not only at equal quality or equal searches, and cost is measured in searches and in tokens.
- A shuffled-stop baseline tests whether a signal carries information beyond its average stop step.
- Intervals are paired bootstrap intervals on the same questions. Claims about post-hoc variants use 99% intervals and the held-out confirm set.
- Results of rules that did not help are reported as well.

## 6. Limitations

- One model (4B), one retriever (BM25), two datasets, five steps, two passages per step.
- Offline evaluation under the no-feedback rule (see [stopping_policies.md](stopping_policies.md#4-limitations-of-the-comparison)).
- Exact match and token F1 can under-count correct answers that differ in form. The share of near-misses a human would accept was not audited.
- The retry guard (repeated queries are retried once) is part of the agent and its calls are charged to every policy; its effect on the policies was not measured separately.
- All saved trajectories come from Colab T4 GPUs; other hardware may give slightly different greedy outputs.

## 7. Decision log

In order, without dates:

1. A pilot of 30 questions per dataset was used to develop the prompts, parsers and agent.
2. Prompts, agent, retriever and policies P0 to P3 were frozen at `freeze-v1`.
3. The main runs (300 questions per dataset, 5 steps) were executed on Colab and analysed.
4. After the main analysis, further analyses were added (signal quality, shuffled-stop baseline, matched-cost comparison, cost sensitivity) and a held-out confirm set of 400 questions per dataset was drawn.
5. The variants and the P(yes) thresholds were declared in `docs/variants_preregistration.md` and committed before the confirm tables were generated.
6. The confirm runs and the P(yes) replay were executed on Colab. A first confirm tag with a wrong `n_pilot` value (which would have changed the main question set) was found through an id check, fixed, and replaced by `confirm-v2`; the wrong tag was deleted. The HotpotQA confirm manifest records the commit of the first tag (`53ed582`, described as `confirm-v1`) with a dirty tree; the saved confirm ids are those drawn with `n_pilot` 30, and the recorded hashes of the four agent files match the frozen files.
7. The variants were evaluated on the confirm set; none met the declared criterion. The frozen policies were also pooled over main and confirm.
8. The shared-call experiment was declared in `docs/shared_call_preregistration.md` before the new agent was implemented.
9. The pilot passed with the first prompt, without revision, and the agent, prompt, parser and configuration were frozen at tag `shared-v1`.
10. After the tag the overhead was measured and the main and confirm runs were executed on Colab. The declared criterion was not met on either dataset ([shared_call_results.md](shared_call_results.md)).

## 8. Shared-call experiment

Tests whether merging the sufficiency check into the answer call makes P1 better than a fixed search budget at equal token cost. Declared in [shared_call_preregistration.md](shared_call_preregistration.md), reported in [shared_call_results.md](shared_call_results.md).

- **Agent.** New files (`src/shared_agent.py`, `src/shared_prompts.py`, `configs/shared_call.yaml`); the frozen files are unchanged. Each step makes a query call (and a retry if the query repeats), a search and one combined call that returns a draft answer and an `Enough` flag. The settings of section 1 apply, with 64 new tokens for the combined call. There is no decomposition call, so P3 is out of scope.
- **Policies.** `P0_k1` to `P0_k5`, `P1S` (first step with flag "Yes"), `P2` and `Oracle`, applied offline to the new trajectories. `P1S` and `P2` are charged the combined call at every step up to the stop.
- **Questions.** The same ids as the frozen study: pilot 30 (go or no-go gate only), main 300 and confirm 400 per dataset. The primary analysis is pooled main and confirm.
- **Pilot gate.** In each dataset the flag parses in at least 143 of 150 steps and is "Yes" at step 1 for at most 26 of 30 questions, with at most two prompt revisions.
- **Overhead.** The combined call is longer than a plain answer call, which raises the cost of `P0_k`. The mean difference in tokens, measured once after the tag on 100 evidence sets per dataset, is subtracted for each call that a plain answer call would replace (`tokens_plain_baseline`).
- **Criterion.** `P1S` counts as an improvement on a dataset only if the 99% interval of its F1 gap to the fixed-budget mixture of equal average cost (`compare_to_curve` on the new trajectories, paired bootstrap, 10,000 resamples, seed 42) is above zero in both `tokens` and `tokens_plain_baseline`. If the average cost of `P1S` lies outside the cost range of `P0_k1` to `P0_k5`, there is no comparison and the criterion is not met. A result on one dataset only is described as dataset-specific, and no other analysis supports a claim of improvement.
- **Cache.** The runs use the response cache file of the frozen runs; the manifests record how many calls it served ([shared_call_results.md](shared_call_results.md#9-cache-provenance)).

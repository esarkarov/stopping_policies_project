# Comparing Stopping Policies for Search Agents

Research project by Elvin Sarkarov and Khazar Mammadov (UFAZ). Supervisor: Dr. Yusif Ibrahimov.

## Overview

A search agent answers a multi-hop question by repeatedly searching a corpus and refining a draft answer. Each extra search costs time and tokens, but stopping too early loses accuracy. This project compares **stopping policies** for such an agent, using a small open-weight model (Qwen3.5-4B via Ollama), BM25 retrieval, and two datasets: HotpotQA and MuSiQue-Ans.

The agent always runs five search steps and saves every step. Policies are then applied **offline** to the saved trajectories, so all policies are compared on identical agent behaviour and charged only for the calls they would have needed.

| Policy                       | Stops when                                                 |
| ---------------------------- | ---------------------------------------------------------- |
| **P0** fixed budget          | after k searches (k = 1 to 5)                              |
| **P1** self-decided          | the model says the passages contain all needed information |
| **P2** answer stability      | the draft answer does not change between two searches      |
| **P3** sub-question coverage | all sub-questions from a decomposition are covered         |
| **Oracle** (reference)       | the draft is first correct; uses gold answers              |

Details: [docs/stopping_policies.md](docs/stopping_policies.md).

## Workflow

```mermaid
flowchart LR
    Q[Question] --> A[Agent: query, BM25 search,<br/>draft answer, stopping checks<br/>x 5 steps]
    A --> T[(Saved trajectories)]
    T --> P[Stopping policies<br/>P0 / P1 / P2 / P3 / Oracle]
    P --> E[Metrics, cost,<br/>bootstrap CIs, analyses]
```

Only the agent run needs the model; the evaluation of saved trajectories does not. See [docs/workflow.md](docs/workflow.md).

## Technologies

Python 3.11, Docker Compose, Ollama (`qwen3.5:4b`, temperature 0, thinking off), `rank_bm25`, pandas, numpy, matplotlib, pytest. Dependencies are listed in `requirements.txt`.

## Experimental setup

- Datasets: HotpotQA (distractor dev set) and MuSiQue-Ans (dev set); retrieval over each dataset's full passage corpus.
- Question sets per dataset: pilot (30), **main** (300), **confirm** (400, held out, disjoint). The frozen policies are also pooled over main + confirm.
- Agent: 5 steps, 2 new passages per search. Settings are in `configs/default.yaml`.
- Metrics: F1 (main), EM, average searches and tokens, error categories, paired bootstrap confidence intervals; adaptive policies are compared with a fixed budget of equal average cost and with a shuffled-stop baseline.
- `freeze-v1` is the git tag where prompts, agent, retriever and the policies P0 to P3 were fixed before the main runs. The confirm runs use the same agent code. `shared-v1` is the tag that fixes the agent, prompt, parser and configuration of the shared-call experiment before its main and confirm runs. See [docs/methodology.md](docs/methodology.md).
- A second, pre-declared experiment merges the sufficiency check into the answer call (one combined call per step, tag `shared-v1`). It uses the same question ids; its declared criterion is not met. See [docs/shared_call_results.md](docs/shared_call_results.md).

## Quick start

Requires Docker (an NVIDIA GPU is optional and only speeds up the model).

```bash
git clone https://github.com/esarkarov/stopping_policies_project.git
cd stopping_policies_project
docker compose build
docker compose run --rm --no-deps app python scripts/download_data.py
docker compose run --rm --no-deps app python scripts/prepare_data.py
docker compose run --rm --no-deps app python -m pytest tests -q
```

`prepare_data.py` should report 7405 / 66635 (HotpotQA) and 2417 / 21100 (MuSiQue) dev questions / corpus passages, and 30 / 300 / 400 pilot / main / confirm questions per dataset.

## Running the project

For `<d>` in `hotpotqa` and `musique` (no model needed; uses the committed trajectories):

```bash
docker compose run --rm --no-deps app python scripts/run_eval.py --dataset <d> --split main
docker compose run --rm --no-deps app python scripts/run_analysis.py --dataset <d> --split main
docker compose run --rm --no-deps app python scripts/run_pooled.py --dataset <d>
```

Generating new trajectories needs the model:

```bash
docker compose run --rm app python scripts/run_agent.py --dataset <d> --split <pilot|main|confirm>
```

The shared-call experiment has its own scripts, `run_shared_agent.py` (needs the model), `measure_shared_overhead.py` (needs the model) and `run_shared_eval.py`; the commands are in [docs/reproduction.md](docs/reproduction.md#shared-call-experiment).

Other scripts (`run_variants.py`, `run_p1_logprobs.py`, `run_calibration.py`, `speed_test.py`) and all options: [docs/reproduction.md](docs/reproduction.md).

## Reproducibility

Trajectories are committed in `results/trajectories/`, so all tables (`results/tables/`) and figures (`results/figures/`) can be recomputed without the model; the full command list is in [docs/reproduction.md](docs/reproduction.md#5-reproducing-the-saved-results). All saved trajectories were generated on a Google Colab T4 GPU (`notebooks/run_on_colab.ipynb` for the frozen study, `notebooks/run_shared_on_colab.ipynb` for the shared-call runs). The manifests of the confirm and shared-call runs record Ollama 0.40.5 and model digest `d8b0f5e9760c...`; two start lines in `hotpotqa_confirm.manifest.jsonl` recorded no Ollama version, and the main runs have no manifest, so their Ollama version is not recorded. Different hardware can give slightly different greedy outputs, so new runs may not match the saved ones exactly. After code changes, run `docker compose build`.

## Project structure

| Path                   | Purpose                                                                                                    |
| ---------------------- | ---------------------------------------------------------------------------------------------------------- |
| `configs/`             | Experiment settings (`default.yaml`; `shared_call.yaml` for the shared-call experiment)                    |
| `src/`                 | Data, retriever, model wrapper, prompts, agent, policies, metrics, evaluation, statistics, analysis, plots; `shared_*.py` for the shared-call experiment |
| `scripts/`             | Entry points: download, prepare, run agent, evaluate, analyse, variants, pooled; `*_shared_*.py` for the shared-call experiment |
| `notebooks/`           | Colab notebooks used for the model runs (`run_on_colab.ipynb`, `run_shared_on_colab.ipynb`)                |
| `tests/`               | Unit tests                                                                                                 |
| `docs/`                | Documentation (below)                                                                                      |
| `data/`                | Downloaded datasets and corpora (not in git)                                                               |
| `results/`             | `trajectories/`, `tables/`, `figures/` (in git); `cache/` (not in git); see [results/README.md](results/README.md) |

Module-level overview: [docs/workflow.md](docs/workflow.md#3-modules).

## Documentation

| Document                                                             | Content                                                      |
| -------------------------------------------------------------------- | ------------------------------------------------------------ |
| [docs/workflow.md](docs/workflow.md)                                 | Pipeline, modules, agent loop, prompts, file formats         |
| [docs/stopping_policies.md](docs/stopping_policies.md)               | The policies, cost accounting, limitations                   |
| [docs/methodology.md](docs/methodology.md)                           | Datasets, question sets, `freeze-v1`, fairness, decision log |
| [docs/evaluation.md](docs/evaluation.md)                             | Metrics, statistics, output files, how to read them          |
| [docs/reproduction.md](docs/reproduction.md)                         | Setup, commands, tests, reproducibility notes                |
| [docs/variants_preregistration.md](docs/variants_preregistration.md) | Declaration of the post-hoc variants                         |
| [docs/shared_call_preregistration.md](docs/shared_call_preregistration.md) | Declaration of the shared-call P1 experiment |
| [docs/shared_call_results.md](docs/shared_call_results.md) | Results of the shared-call P1 experiment |
| [docs/results.md](docs/results.md)                                   | Results tables and findings                                  |

## Use of AI tools

Claude (Anthropic) was used as a coding and writing assistant during this project: for drafting and reviewing code, tests, Docker setup and documentation, for analysis code, and for drafting text. All experiments were run by the authors, and the reported numbers come from the saved trajectories and the tables produced by the scripts above. The authors reviewed and are responsible for the code and the text.

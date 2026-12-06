# Setup and reproduction guide

How to install the project, run each stage, and reproduce the saved results. The quick version is in the [README](../README.md). Design background: [methodology.md](methodology.md).

## 1. Requirements

- Docker Desktop (Windows, macOS) or Docker Engine with Compose (Linux).
- Internet access for the first run (Docker images, datasets, and the model if the agent is run).
- Optional: an NVIDIA GPU with recent drivers. The agent is slow on CPU; all saved trajectories were generated on a Google Colab T4 GPU because the local machines were too slow.
- Disk: the downloads are about 300 MB; the model is several GB and is stored in a Docker volume.

Python 3.11 and the packages in `requirements.txt` (`ollama`, `rank_bm25`, `pyyaml`, `pandas`, `numpy`, `matplotlib`, `tqdm`, `pytest`, `gdown`, `pyarrow`) are installed in the image; nothing else has to be installed locally. `requirements.txt` pins exact versions.

## 2. Docker setup

`docker-compose.yml` defines three services:

| Service | Role |
|---|---|
| `ollama` | Model server (`ollama/ollama:0.40.5`); models are kept in the `ollama_models` volume |
| `ollama-pull` | Pulls `${MODEL:-qwen3.5:4b}` once, then exits |
| `app` | Built from `Dockerfile` (`python:3.11-slim`); runs the scripts; starts after `ollama-pull` |

The image contains `configs/`, `src/`, `scripts/` and `tests/` copied at build time. Only `./data` and `./results` are mounted. **After changing code or configuration, run `docker compose build`** (or add `--build` to the run command), otherwise the container runs the old copy.

Commands that need no model use `--no-deps` so Ollama is not started. With an NVIDIA GPU, add `-f docker-compose.yml -f docker-compose.gpu.yml` to every command that uses the model. `docker compose down` stops everything and keeps the model; add `-v` to delete it.

## 3. Prepare the data (no model)

```bash
docker compose build
docker compose run --rm --no-deps app python scripts/download_data.py
docker compose run --rm --no-deps app python scripts/prepare_data.py
```

`prepare_data.py` should print these counts on any machine:

| Dataset | Dev questions | Corpus passages | Pilot | Main | Confirm |
|---|---|---|---|---|---|
| HotpotQA | 7405 | 66635 | 30 | 300 | 400 |
| MuSiQue | 2417 | 21100 | 30 | 300 | 400 |

Data goes to `data/raw/` and `data/processed/` (not in git). If the MuSiQue download fails (Google Drive limit), download the zip from https://drive.google.com/file/d/1tGdADlNjWFaHLeZZGShh2IRcpO6Lv24h/view, save it as `data/raw/musique_data_v1.0.zip` and run `download_data.py` again.

## 4. Run the model (optional)

Needed only to generate new trajectories. The first run downloads the model.

```bash
docker compose run --rm app python scripts/speed_test.py
docker compose run --rm app python scripts/run_agent.py --dataset hotpotqa --split pilot --limit 3
docker compose run --rm app python scripts/run_agent.py --dataset <d> --split <pilot|main|confirm>
python scripts/run_p1_logprobs.py --dataset <d> --split <main|confirm>
```

- `MODEL=qwen3.5:2b docker compose run --rm app python scripts/speed_test.py` tries a smaller model.
- A stopped `run_agent.py` continues where it stopped; finished questions are skipped, so delete or move the trajectory file to rerun from scratch. Responses are also cached in `results/cache/` (not in git).
- `run_p1_logprobs.py` needs Ollama with log-probability output; run it in the Colab notebook or against a local Ollama (`OLLAMA_HOST`). It writes `results/trajectories/<name>.p1_logprobs.jsonl` and prints how many replayed verdicts differ from the stored ones.
- **Colab.** `notebooks/run_on_colab.ipynb` clones the repository at a tag, installs Ollama directly (Colab has no Docker), links `results/` to Google Drive and runs the same scripts. `notebooks/run_shared_on_colab.ipynb` does the same for the shared-call experiment (pilot, overhead, main and confirm).

### Shared-call experiment

Declared in [shared_call_preregistration.md](shared_call_preregistration.md), results in [shared_call_results.md](shared_call_results.md). Run it from the code at tag `shared-v1`, with `<d>` in `hotpotqa` and `musique`:

```bash
docker compose run --rm app python scripts/run_shared_agent.py --dataset <d> --split <pilot|main|confirm>
docker compose run --rm app python scripts/measure_shared_overhead.py --dataset <d>
```

- `run_shared_agent.py` writes `results/trajectories/<d>_<split>_shared.jsonl` and its manifest. A stopped run continues where it stopped, but only under the same model, settings and source hashes; otherwise it asks to rename the existing output. It uses the same response cache file as `run_agent.py`, and the manifest records how many calls of each type the cache served.
- `measure_shared_overhead.py` reads `results/trajectories/<d>_main.jsonl` (override with `--trajectories`), runs the 100 declared evidence sets with the plain and the combined prompt, without the cache, and writes `<d>_shared_overhead.jsonl`. It is run once, after the tag.

## 5. Reproducing the saved results

The trajectories in `results/trajectories/` are committed, so every table and figure can be recomputed without the model. Use the latest commit: evaluation code is newer than `freeze-v1`, the agent code is not.

```bash
git clone https://github.com/esarkarov/stopping_policies_project.git
cd stopping_policies_project
git diff --stat freeze-v1 HEAD -- src/agent.py src/prompts.py src/llm.py src/retriever.py   # prints nothing
docker compose build
docker compose run --rm --no-deps app python scripts/download_data.py
docker compose run --rm --no-deps app python scripts/prepare_data.py
```

Then, for `<d>` in `hotpotqa` and `musique`:

```bash
docker compose run --rm --no-deps app python scripts/run_eval.py --dataset <d> --split main
docker compose run --rm --no-deps app python scripts/run_eval.py --dataset <d> --split confirm
docker compose run --rm --no-deps app python scripts/run_analysis.py --dataset <d> --split main
docker compose run --rm --no-deps app python scripts/run_analysis.py --dataset <d> --split confirm
docker compose run --rm --no-deps app python scripts/run_variants.py --dataset <d> --split confirm
docker compose run --rm --no-deps app python scripts/run_pooled.py --dataset <d>
```

To reproduce only the first experiment, check out `freeze-v1` and run the `run_eval.py` and `run_analysis.py` lines with `--split main`. `run_analysis.py` must run after `run_eval.py` of the same split. Each script has `--bootstrap N` (default 10000); `run_analysis.py` and `run_pooled.py` also take `--permutations N` (default 2000).

Expected outputs are listed in [evaluation.md](evaluation.md#4-output-files). The bootstrap and permutation procedures are seeded, so a rerun should regenerate the committed tables with identical values. One exception: `hotpotqa_main_vs_fixed.csv` and `musique_main_vs_fixed.csv` were written before `compare_to_fixed` had its token columns, so a rerun adds `d_tokens`, `d_tokens_lo` and `d_tokens_hi` to them and `git status` shows these two files as changed. Their other columns are unchanged, and `tests/test_unchanged_tables.py` checks this for every committed table.

The shared-call tables are recomputed from the committed `*_shared.jsonl` and `*_shared_overhead.jsonl` files without the model, for `<d>` in `hotpotqa` and `musique`:

```bash
docker compose run --rm --no-deps app python scripts/run_shared_eval.py --dataset <d> --split <main|confirm|pooled>
```

`run_shared_eval.py` needs `<d>_shared_overhead.jsonl` for these splits and writes `<name>_shared_*.csv` and `<name>_shared_f1_vs_{searches,tokens}.png`. `--split pooled` prints whether the declared criterion is met. Rerunning `--split pilot` now fills the `tokens_plain_baseline` column, which is empty in the committed pilot tables because the overhead was measured after the pilot.

The exploratory calibration analysis of the P1 signal needs the committed `*.p1_logprobs.jsonl` and `*_shared.jsonl` files, not the model. It writes `<name>_calibration_{summary,bins,by_step}.csv`, `<name>_shared_flag_quality.csv` and `<name>_calibration.png`, and stops instead of overwriting files that exist:

```bash
docker compose run --rm --no-deps app python scripts/run_calibration.py --dataset <d> --split <main|confirm|pooled>
```

## 6. Reproducibility notes

- **Hardware and versions.** Decoding is greedy with a fixed seed, but outputs can differ slightly across hardware, drivers and Ollama versions. The manifests of the confirm and shared-call runs record Ollama 0.40.5 and model digest `d8b0f5e9760c...`; two start lines in `hotpotqa_confirm.manifest.jsonl` recorded no Ollama version, and the main runs have no manifest, so their Ollama version is not recorded. `docker-compose.yml` pins the recorded version (`ollama/ollama:0.40.5`). New runs on other hardware may still not match the saved trajectories exactly.
- **Manifests.** `results/trajectories/<name>.manifest.jsonl` records the commit, Ollama version, model digest and agent file hashes of the runs that wrote it. The shared-call manifests also record the response cache use. They state `git.dirty: true` because the Colab notebook replaces the tracked `results/` folder with a link to Google Drive; compare their `sources_sha256` with the files at the tag instead.
- **P(yes) replay.** Replayed P1 verdicts differ from the stored ones for roughly 3% of steps (the replay script prints the exact count per split), so the threshold policies are close to, not identical to, greedy P1.
- **Dependencies.** `requirements.txt` pins exact versions. The pins were added after `freeze-v1`, where the file had lower bounds only; the package versions used for the pilot and main runs were not recorded.
- **Not in git:** `data/`, `results/cache/`.

## 7. Tests

```bash
docker compose run --rm --no-deps app python -m pytest tests -q
```

The tests use stub models and small synthetic trajectories (`tests/helpers.py`); none needs Ollama or the datasets.

| Module | Covers |
|---|---|
| `test_metrics.py` | Normalisation, EM, F1 |
| `test_retriever.py` | Tokenisation, BM25 ranking, determinism, exclusion of seen passages |
| `test_data.py` | Loaders, corpus, sampling, disjoint confirm set, main unchanged by confirm |
| `test_convert.py` | HotpotQA parquet conversion |
| `test_llm.py` | Cache keys and reuse |
| `test_agent.py` | Parsers, retry guard, trajectory structure |
| `test_policies.py` | Stop rules, abstention, variants, cost accounting |
| `test_evaluate.py` | Classification, summaries, paired differences |
| `test_analysis.py`, `test_analysis_signals.py` | Hops, stop distribution, failures, signal quality, shuffled baseline, matched-cost comparison |
| `test_replay.py` | P(yes) computation and replay |
| `test_manifest.py` | Manifest fields and hashes |
| `test_pooled.py` | Pooling and duplicate-id check |
| `test_reproduce.py` | Recomputes the committed `*_main_summary.csv` from the committed main trajectories (skipped if absent) |
| `test_unchanged_tables.py` | Reruns the existing evaluation scripts on the committed trajectories and compares every committed non-shared table (skipped if absent) |
| `test_calibration.py` | Brier, ECE, AUROC on perfect, constant and inverted signals, bin table, confusion counts, step labels, replay alignment, question-level bootstrap tables |
| `test_shared_agent.py`, `test_shared_policies.py`, `test_shared_analysis.py`, `test_shared_scripts.py` | Shared-call agent and parsers, policies and cost, analysis and pilot gate, run and evaluation scripts |

## 8. Common problems

- **Old behaviour after editing code:** rebuild the image.
- **Missing `data/processed/...`:** run `prepare_data.py`.
- **`run_analysis.py` cannot find `*_per_question.csv`:** run `run_eval.py` for the same dataset and split first.

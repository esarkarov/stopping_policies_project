# results/

Saved agent runs and everything derived from them. The folder is immutable: existing files are never edited, overwritten or regenerated in place.

## Layout

| Folder          | Content                                                       | In git |
| --------------- | ------------------------------------------------------------- | ------ |
| `trajectories/` | Inputs: saved agent runs, manifests, P(yes) replays, overhead | yes    |
| `tables/`       | Derived CSV tables                                            | yes    |
| `figures/`      | Derived PNG figures                                           | yes    |
| `cache/`        | `llm_cache.jsonl`, the model response cache                   | no     |

## Naming

`<dataset>_<split>_<kind>.<ext>`

- Dataset: `hotpotqa`, `musique`.
- Split: `pilot` (30 questions), `main` (300), `confirm` (400), `pooled` (main + confirm, 700). Files for the pilot split exist only for the shared-call experiment and for the two trajectory files `<dataset>_pilot.jsonl`.
- `_shared_` in the kind: shared-call experiment (tag `shared-v1`).
- `_calibration_` in the kind: exploratory calibration analysis of the P1 signal (post-hoc, not part of a declared criterion). `<dataset>_<split>_shared_flag_quality.csv` belongs to it as well.
- Everything else: the frozen study (tags `freeze-v1`, `confirm-v2`).

## File families

`<d>` is `hotpotqa` or `musique`; both datasets have every family listed. Column contents are in [docs/evaluation.md](../docs/evaluation.md#4-output-files).

### trajectories/

| Pattern                         | Content                                                   | Written by                       | Experiment  | Splits               |
| ------------------------------- | --------------------------------------------------------- | -------------------------------- | ----------- | -------------------- |
| `<d>_<split>.jsonl`             | One trajectory per question: 5 steps, checks and drafts   | `run_agent.py`                   | frozen      | pilot, main, confirm |
| `<d>_<split>.manifest.jsonl`    | Commit, Ollama version, model digest, source hashes       | `run_agent.py`                   | frozen      | confirm              |
| `<d>_<split>.p1_logprobs.jsonl` | Replayed P1 check with Yes/No log-probabilities           | `run_p1_logprobs.py`             | frozen      | main, confirm        |
| `<d>_<split>_shared.jsonl`      | Shared-call trajectories (one combined call per step)     | `run_shared_agent.py`            | shared-call | pilot, main, confirm |
| `<d>_<split>_shared.manifest.jsonl` | Manifest of the shared-call run, with cache use       | `run_shared_agent.py`            | shared-call | pilot, main, confirm |
| `<d>_shared_overhead.jsonl`     | Plain vs combined prompt tokens on 100 declared evidence sets | `measure_shared_overhead.py` | shared-call | none (one file per dataset) |
| `<d>_shared_overhead.manifest.jsonl` | Manifest of the overhead run                         | `measure_shared_overhead.py`     | shared-call | none                 |

The pilot and main frozen runs have no manifest. Any `musique_confirm_drive_partial*` files would be an older incomplete run kept only for provenance; none is on disk at this commit.

### tables/

| Pattern                                                  | Content                                              | Written by                       | Experiment  | Splits                |
| -------------------------------------------------------- | ---------------------------------------------------- | -------------------------------- | ----------- | --------------------- |
| `<d>_<split>_per_question.csv`                           | One row per question and policy                      | `run_eval.py`                    | frozen      | main, confirm         |
| `<d>_<split>_{summary,errors,vs_fixed}.csv`              | Per-policy means, error categories, difference to fixed budgets | `run_eval.py`; pooled: `run_pooled.py` | frozen | main, confirm, pooled |
| `<d>_<split>_{stop_steps,shuffled,vs_curve}.csv`         | Stop-step counts, shuffled-stop baseline, matched-cost comparison | `run_analysis.py`; pooled: `run_pooled.py` | frozen | main, confirm, pooled |
| `<d>_<split>_{failures,examples,signal,p1_threshold}.csv`| Failure categories, examples, signal split, P1 threshold sweep | `run_analysis.py`        | frozen      | main, confirm         |
| `musique_<split>_by_hops.csv`                            | Results by number of hops (MuSiQue only)             | `run_analysis.py`                | frozen      | main, confirm         |
| `<d>_<split>_variants_{summary,vs_fixed,vs_base,vs_curve}.csv` | Pre-declared variants                          | `run_variants.py`                | frozen      | main, confirm         |
| `<d>_<split>_shared_{per_question,summary,errors,stop_steps,vs_curve,shuffled,signal_diagnostics,vs_frozen}.csv` | Shared-call evaluation | `run_shared_eval.py` | shared-call | pilot, main, confirm, pooled |
| `<d>_<split>_calibration_{summary,bins,by_step}.csv`     | Calibration of the P1 P(yes)                         | `run_calibration.py`             | calibration | main, confirm, pooled |
| `<d>_<split>_shared_flag_quality.csv`                    | Shared-call `Enough` flag against the labels         | `run_calibration.py`             | calibration | main, confirm, pooled |

### figures/

| Pattern                                        | Content                                   | Written by                                   | Experiment  | Splits                       |
| ---------------------------------------------- | ----------------------------------------- | -------------------------------------------- | ----------- | ---------------------------- |
| `<d>_<split>_{f1,em}_vs_{searches,tokens}.png` | Quality against average cost              | `run_eval.py`; pooled: `run_pooled.py`       | frozen      | main, confirm, pooled        |
| `<d>_<split>_stop_steps.png`                   | Share of questions by stop step           | `run_analysis.py`; pooled: `run_pooled.py`   | frozen      | main, confirm, pooled        |
| `<d>_<split>_shared_f1_vs_{searches,tokens}.png` | Shared-call F1 against average cost     | `run_shared_eval.py`                         | shared-call | pilot, main, confirm, pooled |
| `<d>_<split>_calibration.png`                  | Reliability diagram                       | `run_calibration.py`                         | calibration | main, confirm, pooled        |

## Inputs and regenerated files

- Inputs: everything in `trajectories/`. They come from model runs on Colab (`run_agent.py`, `run_shared_agent.py`, `run_p1_logprobs.py`, `measure_shared_overhead.py`) and are not regenerated here.
- Regenerated without the model: everything in `tables/` and `figures/`, by `run_eval.py`, `run_analysis.py`, `run_variants.py`, `run_pooled.py`, `run_shared_eval.py` and `run_calibration.py`. Commands: [docs/reproduction.md](../docs/reproduction.md#5-reproducing-the-saved-results). Output files: [docs/evaluation.md](../docs/evaluation.md#4-output-files).
- Tables regenerate byte for byte, except two `main_vs_fixed.csv` files that gained token columns after they were written. `tests/test_unchanged_tables.py` checks this for the frozen-study tables.
- To check a rerun, point `paths.results_dir` of a copied config at another folder instead of overwriting files here. `run_calibration.py` refuses to overwrite.

## Counts

As of commit `b70b613`:

| Folder          | Files |
| --------------- | ----- |
| `trajectories/` | 28    |
| `tables/`       | 162   |
| `figures/`      | 52    |
| `cache/`        | 1 (not in git) |

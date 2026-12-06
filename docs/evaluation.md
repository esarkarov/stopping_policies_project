# Evaluation and results

Metrics, statistics, the files the scripts write, and how to read them. This file explains the outputs; the findings are in [results.md](results.md). Policies: [stopping_policies.md](stopping_policies.md).

## 1. Metrics

Implemented in `src/metrics.py` and `src/evaluate.py`.

- **Normalisation:** lower-case, remove punctuation, remove the articles a, an, the, collapse whitespace.
- **EM:** equality of normalised strings. **F1:** token-level F1 on normalised strings, 0 if exactly one side is "yes", "no" or "noanswer". **F1 is the main metric**; EM rejects answers that differ only in form.
- **Aliases:** each score is the maximum over the gold answer and its aliases (MuSiQue).
- **Cost:** average `searches`, `calls` and `tokens` per question, as charged by the policy ([stopping_policies.md](stopping_policies.md#3-cost-accounting)).
- **Gold recall:** share of the question's gold passages among those retrieved up to the stop step; `all_gold` marks questions where all were retrieved.
- **Error category** (`classify`, from the EM of the draft at each step):
  - `correct`: the draft at the stop step is an exact match;
  - `over-searching`: wrong at the stop, but a correct draft existed at an earlier step;
  - `premature stop`: wrong at the stop, no earlier correct draft, a correct draft at a later step;
  - `not caused by stopping`: no step has a correct draft.
- **Failure outcome** (`src/analysis.py`): `correct`, `near miss` (EM 0, F1 at least 0.5), otherwise `reading failure` if all gold passages were retrieved and `retrieval failure` if not.
- **Hops:** MuSiQue ids start with `2hop`, `3hop`, `4hop`; HotpotQA has no hop information, so only MuSiQue gets a hop table.

## 2. Analysis process

1. `run_eval.py` applies P0 to P3 and the oracle to every trajectory and writes per-question results, summaries with bootstrap intervals, error counts and paired differences against each fixed budget.
2. `run_analysis.py` adds stop-step distributions, failure types, examples, hop breakdown, signal quality, the shuffled-stop baseline, the matched-cost comparison and the P(yes) threshold table.
3. `run_variants.py` evaluates the post-hoc variants on one split (the declaration uses `confirm`).
4. `run_pooled.py` repeats the frozen-policy tables over main plus confirm.
5. `run_shared_eval.py` evaluates the trajectories of the shared-call agent (pilot, main, confirm or pooled) with its own policies and costs ([stopping_policies.md](stopping_policies.md#5-shared-call-policies)) and writes the `*_shared_*` files. It needs `<dataset>_shared_overhead.jsonl` for every split except pilot.

6. `run_calibration.py` is an exploratory, post-hoc analysis of the P1 sufficiency signal on main, confirm or both pooled. It uses the committed trajectories and `*.p1_logprobs.jsonl`, needs no model, and refuses to overwrite existing files.

## 3. Statistical methods

All use seed 42 from the config (`src/stats.py`, `src/analysis.py`).

- **Bootstrap CI.** 10,000 resamples of questions with replacement; percentile interval (95% by default). Used for the means in `*_summary.csv`.
- **Paired difference.** The same procedure on per-question differences between two policies on the same questions. Used for `*_vs_fixed.csv`, `*_vs_curve.csv` and the variants.
- **Matched-cost comparison** (`compare_to_curve`). For an adaptive policy with average cost `c`, take the neighbouring fixed budgets `k` and `k+1` with `c_k <= c <= c_{k+1}` and weight `w = (c - c_k) / (c_{k+1} - c_k)`. The comparison score of a question is `(1 - w) * score_k + w * score_{k+1}`, and the reported difference is `adaptive - mixture`. If `c` lies outside the cost range of the fixed budgets (for example, more tokens than `P0_k5`), no comparison is produced. Cost can be `searches`, `tokens` or `tokens_shared`; in the shared-call tables it can also be `tokens_plain_baseline` (`tokens` minus the overhead of the combined call, see [stopping_policies.md](stopping_policies.md#5-shared-call-policies)).
- **Shuffled-stop baseline** (`shuffled_stop_baseline`). The policy's stop steps are permuted across questions 2,000 times and the mean score is recomputed. `p_value = (1 + permutations at least as good as the real score) / (2000 + 1)`. A policy that beats the baseline stops earlier on questions where stopping is safe, beyond what its average stop step alone gives.
- **Signal quality** (`signal_quality`). Mean F1 and EM of the draft at steps where a signal fires versus where it does not. It mixes signal quality with question difficulty, so it is descriptive; the shuffled baseline is the cleaner test.
- **Variants.** Compared with the fixed mixture at 95% and 99% intervals, and with the policy they modify. The declared criterion: the 99% interval of the F1 gap to the equal-cost fixed budget is above zero on the confirm set ([variants_preregistration.md](variants_preregistration.md)).
- **P(yes) thresholds** (`p1_threshold_curve`). For each tau the stop step is the first step with `P(yes) >= tau`; results are compared with the fixed mixture at equal searches and tokens.

## 4. Output files

`<name>` is `<dataset>_<split>` (for example `hotpotqa_main`, `musique_confirm`) or `<dataset>_pooled`. Tables go to `results/tables/`, figures to `results/figures/`.

| File                           | Written by                         | Content                                                                                                                                                                       |
| ------------------------------ | ---------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `<name>_per_question.csv`      | `run_eval.py`                      | One row per question and policy: `id, dataset, policy, stop_step, searches, calls, tokens, em, f1, category, late_stop, gold_found, gold_total, gold_recall, all_gold, draft` |
| `<name>_summary.csv`           | `run_eval.py`, `run_pooled.py`     | Per policy: `n`, `em`, `f1`, `searches` with `_lo`/`_hi` bootstrap bounds, plus `calls`, `tokens`, `gold_recall`, `all_gold_rate`                                             |
| `<name>_errors.csv`            | `run_eval.py`, `run_pooled.py`     | Counts per error category and `late_stop_among_correct`                                                                                                                       |
| `<name>_vs_fixed.csv`          | `run_eval.py`, `run_pooled.py`     | P1, P2, P3 minus each `P0_k`: `d_em`, `d_f1`, `d_searches`, `d_tokens` with `_lo`/`_hi`                                                                                       |
| `<name>_stop_steps.csv`        | `run_analysis.py`, `run_pooled.py` | Questions per policy and stop step                                                                                                                                            |
| `<name>_failures.csv`          | `run_analysis.py`                  | Correct, near miss, reading failure, retrieval failure                                                                                                                        |
| `<name>_examples.csv`          | `run_analysis.py`                  | Up to 5 over-searching and 5 premature-stop questions per policy, with queries and drafts                                                                                     |
| `<name>_by_hops.csv`           | `run_analysis.py`                  | MuSiQue only: results by number of hops                                                                                                                                       |
| `<name>_signal.csv`            | `run_analysis.py`                  | `policy, step, n, n_signal, f1_signal, f1_no_signal, em_signal, em_no_signal`                                                                                                 |
| `<name>_shuffled.csv`          | `run_analysis.py`, `run_pooled.py` | `policy, metric, searches, real, shuffled_mean, shuffled_lo, shuffled_hi, diff, p_value`                                                                                      |
| `<name>_vs_curve.csv`          | `run_analysis.py`, `run_pooled.py` | `policy, cost, cost_value, metric, adaptive, fixed_curve, diff, diff_lo, diff_hi`                                                                                             |
| `<name>_p1_threshold.csv`      | `run_analysis.py`                  | Per tau: searches, tokens, EM, F1, F1 gap to the fixed mixture. Only written if `<name>.p1_logprobs.jsonl` exists                                                             |
| `<name>_variants_summary.csv`  | `run_variants.py`                  | Summary including the variants                                                                                                                                                |
| `<name>_variants_vs_fixed.csv` | `run_variants.py`                  | Variants minus each `P0_k`                                                                                                                                                    |
| `<name>_variants_vs_base.csv`  | `run_variants.py`                  | Variants minus the policy they modify, with an `alpha` column                                                                                                                 |
| `<name>_variants_vs_curve.csv` | `run_variants.py`                  | Matched-cost comparison for P1, P2, P3 and variants, with an `alpha` column                                                                                                   |

### Shared-call files

Written by `run_shared_eval.py` for `<name>` = `<dataset>_pilot`, `<dataset>_main`, `<dataset>_confirm` and `<dataset>_pooled`. The tables have the suffix `_shared_<table>.csv`, for example `hotpotqa_pooled_shared_summary.csv`.

| File | Content |
|---|---|
| `<name>_shared_per_question.csv` | One row per question and policy, as `<name>_per_question.csv`, plus `tokens_plain_baseline` |
| `<name>_shared_summary.csv` | Per policy: `n`, `em`, `f1`, `searches` with bootstrap bounds, `calls`, `tokens`, `gold_recall`, `all_gold_rate`, `tokens_plain_baseline` |
| `<name>_shared_errors.csv` | Error categories per policy |
| `<name>_shared_stop_steps.csv` | Questions per stop step for `P1S`, `P2` and `Oracle` |
| `<name>_shared_vs_curve.csv` | Matched-cost comparison for `P1S` and `P2` in `searches`, `tokens` and `tokens_plain_baseline`, with `alpha` (0.05 and 0.01) and `status` |
| `<name>_shared_shuffled.csv` | Shuffled-stop baseline for `P1S` and `P2` |
| `<name>_shared_signal_diagnostics.csv` | Per step: signal rate, F1 and EM where the signal fires or not, parse-ok rate and call counts, with cache-served counts |
| `<name>_shared_vs_frozen.csv` | Comparison with the frozen study on the same ids: `comparison, policy, versus, metric, step, new, frozen, diff, diff_lo, diff_hi, alpha, cost_value, status` |
| `<name>_shared_f1_vs_searches.png`, `<name>_shared_f1_vs_tokens.png` | F1 against average cost |

The raw overhead rows are in `results/trajectories/<dataset>_shared_overhead.jsonl`.

### Calibration files

Written by `run_calibration.py` (`src/calibration.py`) for `<name>` = `<dataset>_main`, `<dataset>_confirm` and `<dataset>_pooled`. Exploratory and post-hoc; not part of any declared criterion.

| File | Content |
|---|---|
| `<name>_calibration_summary.csv` | Per label, three rows. `base_rate`: share of steps with label 1 and the Brier score of always predicting it. `p_yes`: Brier, ECE, AUROC of the replayed P(yes), and `replay_mismatch`. `stored_verdict`: confusion counts `tp, fp, fn, tn`, `share_yes`, `precision`, `recall` of the stored greedy P1 verdict. Bounds in `_lo`/`_hi` |
| `<name>_calibration_bins.csv` | Per label and each of the 10 equal-width bins of P(yes): `n`, `mean_p_yes`, `observed_rate` (empty bins have `n` 0) |
| `<name>_calibration_by_step.csv` | Per label and step 1 to 5: base rate, share of Yes, mean P(yes) and AUROC with bounds |
| `<name>_shared_flag_quality.csv` | Shared-call `Enough` flag against both labels, per step and for all steps (`step` = `all`): confusion counts, base rate, share of Yes, precision and recall with bounds |
| `<name>_calibration.png` | Reliability diagram per label; bins with fewer than 20 steps are not drawn; the bin counts are printed |

- **Unit.** One (question, step) pair, five per question. Intervals resample questions, not steps, because the steps of one question are dependent: 10,000 resamples, seed 42, 95% percentile intervals (`--bootstrap N` changes the number).
- **Signal.** `p_yes` is the probability of Yes among the Yes and No tokens of the replayed check (`src/replay.py`); the verdict is the stored greedy `p1_enough`. The shared-call flag is the stored `p1_enough` of the shared trajectory, which has no probability.
- **Labels.** `em`: the draft at that step is an exact match with the gold answer or an alias. `all_gold`: every gold passage has been retrieved up to that step. For the shared-call flag both labels use the shared trajectory's own drafts and retrievals, so its base rates differ from the frozen ones.
- **Brier** is the mean squared difference between P(yes) and the label. **ECE** is the sum over 10 equal-width bins (the last includes 1) of `n_bin / n * |mean P(yes) - observed rate|`. **AUROC** is the probability that a step with label 1 has a higher P(yes) than one with label 0, ties counting half; it is empty if a resample has one class only. **Precision** is the share of Yes verdicts with label 1, **recall** the share of label-1 steps with a Yes verdict.
- **Replay mismatch.** P(yes) comes from a replay, the verdict from the original run, so they can disagree on a few steps (`replay_mismatch` is the share of steps where the replayed verdict differs from the stored one).

Figures: `<name>_{f1,em}_vs_{searches,tokens}.png` (quality against average cost; the grey line is the fixed budget with its 95% interval, P1/P2/P3/Oracle are single points) and `<name>_stop_steps.png` (share of questions by stop step). `run_analysis.py` needs the `*_per_question.csv` of `run_eval.py`.

## 5. How to read the outputs

- **Is a policy better than a fixed budget?** Not by the raw difference in `*_vs_fixed.csv`, since policies and budgets cost different amounts. Use `*_vs_curve.csv`: `diff` is the gain over a fixed budget of the same average cost, and the policy only counts as better if the `diff_lo`/`diff_hi` interval excludes zero.
- **Searches or tokens?** A policy can save searches and still cost more tokens because of its checks. Compare both cost rows; `tokens_shared` is a lower bound for checks that share the answer call, which an implementation with one combined call per step cannot reach ([stopping_policies.md](stopping_policies.md#3-cost-accounting)).
- **Does the signal carry information?** Look at `*_shuffled.csv`: `diff` above zero with a small `p_value` means the stops are placed better than random stops with the same distribution.
- **Why does a policy lose?** `*_errors.csv` separates over-searching and premature stops from questions that no step could answer; `*_failures.csv` separates retrieval from reading failures.
- **Oracle gap.** `Oracle` minus the best policy bounds what any stopping rule could add on these trajectories.
- **Variants.** Read `*_variants_vs_curve.csv` with the 99% rows and apply the criterion in the declaration. Results on main are exploratory.
- **Pooled tables.** `<dataset>_pooled_*` files without `_shared_` contain only the frozen policies P0 to P3 and the oracle. `<dataset>_pooled_shared_*` files contain `P0_k`, `P1S`, `P2` and the oracle of the shared-call run. Variants and thresholds are never pooled.
- **Shared-call criterion.** Read the `alpha` 0.01 rows of `*_pooled_shared_vs_curve.csv` for `P1S`, metric `f1`, cost `tokens` and `tokens_plain_baseline`; `status` must be `ok` and `diff_lo` above zero in both.

Numbers belong in [results.md](results.md); this document does not repeat them so that it cannot get out of date.

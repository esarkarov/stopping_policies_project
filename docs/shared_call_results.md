# Shared-call P1: results

Results of the experiment declared in [shared_call_preregistration.md](shared_call_preregistration.md). The agent merges the sufficiency check into the answer call, so each step makes one combined call that returns a draft answer and an `Enough` flag. Every number below is read from `results/tables/` or `results/trajectories/`; the intervals are paired bootstrap intervals (10,000 resamples, seed 42).

## 1. Setup

- Model `qwen3.5:4b` via Ollama 0.40.5, temperature 0, thinking off, context 4096, seed 42; 5 steps per question, 2 new passages per search, passages cut to 1500 characters, 64 new tokens for the combined call (`configs/shared_call.yaml`).
- Agent, prompts, parsers and configuration are frozen at tag `shared-v1`. The pilot passed with the first prompt: no prompt revision and no parser fix ([pilot log](shared_call_preregistration.md#pilot-log)).
- Questions: the same ids as the frozen study, main 300 and confirm 400 per dataset, pooled 700. The 30 pilot questions are not part of any comparison.
- Policies: `P0_k1` to `P0_k5`, `P1S` (first step whose flag is "Yes"), `P2` (draft unchanged between two steps) and `Oracle` (uses gold answers, reference only). All are applied offline to the same trajectories.
- `tokens_plain_baseline` is `tokens` minus the measured overhead of the combined call for each call that a plain answer call would replace (section 7). The overhead is treated as a constant.

## 2. Declared criterion

`P1S` counts as an improvement on a dataset only if the 99% interval of its F1 gap to the fixed-budget mixture of equal average cost is above zero in both `tokens` and `tokens_plain_baseline`, pooled over main and confirm.

**The criterion is not met on either dataset.**

| Dataset | Lower 99% bound, `tokens` | Lower 99% bound, `tokens_plain_baseline` | Criterion |
|---|---|---|---|
| HotpotQA | -0.0519 | -0.0596 | not met |
| MuSiQue | -0.0756 | -0.0768 | not met |

Both lower bounds are below zero on both datasets. No comparison was missing: the average cost of `P1S` lies inside the cost range of `P0_k1` to `P0_k5` in all three cost columns.

## 3. Pooled results (n = 700 per dataset)

| Dataset | Policy | F1 | EM | Searches | Tokens | Tokens, plain baseline |
|---|---|---|---|---|---|---|
| HotpotQA | P0_k1 | 0.398 | 0.281 | 1.000 | 459 | 432 |
| HotpotQA | P0_k2 | 0.560 | 0.431 | 2.000 | 1099 | 1072 |
| HotpotQA | P0_k3 | 0.585 | 0.446 | 3.000 | 2160 | 2133 |
| HotpotQA | P0_k4 | 0.599 | 0.456 | 4.000 | 3786 | 3759 |
| HotpotQA | P0_k5 | 0.611 | 0.471 | 5.000 | 5913 | 5886 |
| HotpotQA | P1S | 0.495 | 0.359 | 1.326 | 936 | 936 |
| HotpotQA | P2 | 0.589 | 0.449 | 2.831 | 3136 | 3059 |
| HotpotQA | Oracle | 0.680 | 0.540 | 1.607 | 989 | 962 |
| MuSiQue | P0_k1 | 0.116 | 0.044 | 1.000 | 495 | 467 |
| MuSiQue | P0_k2 | 0.244 | 0.137 | 2.000 | 1200 | 1171 |
| MuSiQue | P0_k3 | 0.276 | 0.170 | 3.000 | 2327 | 2298 |
| MuSiQue | P0_k4 | 0.317 | 0.200 | 4.000 | 3977 | 3948 |
| MuSiQue | P0_k5 | 0.326 | 0.213 | 5.000 | 6133 | 6105 |
| MuSiQue | P1S | 0.229 | 0.114 | 1.984 | 2224 | 2224 |
| MuSiQue | P2 | 0.302 | 0.189 | 3.596 | 5347 | 5244 |
| MuSiQue | Oracle | 0.394 | 0.260 | 1.826 | 1367 | 1339 |

## 4. Gap to the fixed-budget mixture of equal cost (F1, pooled)

| Dataset | Policy | Cost | Average cost | F1 | Fixed mixture F1 | Gap | 95% interval | 99% interval |
|---|---|---|---|---|---|---|---|---|
| HotpotQA | P1S | searches | 1.326 | 0.495 | 0.451 | +0.0446 | [0.0267, 0.0631] | [0.0207, 0.0685] |
| HotpotQA | P1S | tokens | 936.2 | 0.495 | 0.518 | -0.0233 | [-0.0446, -0.0017] | [-0.0519, 0.0061] |
| HotpotQA | P1S | tokens_plain_baseline | 936.2 | 0.495 | 0.525 | -0.0302 | [-0.0524, -0.0078] | [-0.0596, 0.0000] |
| HotpotQA | P2 | searches | 2.831 | 0.589 | 0.580 | +0.0088 | [-0.0064, 0.0244] | [-0.0114, 0.0298] |
| HotpotQA | P2 | tokens | 3136.0 | 0.589 | 0.593 | -0.0039 | [-0.0186, 0.0106] | [-0.0236, 0.0156] |
| HotpotQA | P2 | tokens_plain_baseline | 3059.0 | 0.589 | 0.593 | -0.0035 | [-0.0182, 0.0110] | [-0.0231, 0.0161] |
| MuSiQue | P1S | searches | 1.984 | 0.229 | 0.242 | -0.0130 | [-0.0365, 0.0108] | [-0.0446, 0.0187] |
| MuSiQue | P1S | tokens | 2224.2 | 0.229 | 0.273 | -0.0445 | [-0.0682, -0.0209] | [-0.0756, -0.0134] |
| MuSiQue | P1S | tokens_plain_baseline | 2224.2 | 0.229 | 0.274 | -0.0453 | [-0.0692, -0.0217] | [-0.0768, -0.0140] |
| MuSiQue | P2 | searches | 3.596 | 0.302 | 0.301 | +0.0010 | [-0.0131, 0.0151] | [-0.0176, 0.0198] |
| MuSiQue | P2 | tokens | 5347.3 | 0.302 | 0.323 | -0.0210 | [-0.0350, -0.0074] | [-0.0390, -0.0034] |
| MuSiQue | P2 | tokens_plain_baseline | 5244.4 | 0.302 | 0.322 | -0.0207 | [-0.0347, -0.0071] | [-0.0387, -0.0029] |

- At equal searches `P1S` is above the mixture on HotpotQA (99% interval above zero) and not different from it on MuSiQue. By the declaration this does not count as an improvement, because the criterion is defined in tokens.
- In tokens the `P1S` gap is negative on both datasets. On MuSiQue the 99% interval is below zero in both token columns. On HotpotQA the 95% interval is below zero in both token columns, and the 99% interval includes zero in `tokens` and only just in `tokens_plain_baseline` (upper bound +0.00002).
- `P2` is not different from the mixture on either dataset at equal searches. At equal tokens its gap on MuSiQue is negative at 95% and at 99%.

## 5. Main and confirm separately (`P1S`)

| Dataset | Split | Cost | P1S gap in F1 | 95% interval | 99% interval |
|---|---|---|---|---|---|
| HotpotQA | main | searches | +0.0393 | [0.0123, 0.0677] | [0.0043, 0.0761] |
| HotpotQA | main | tokens | -0.0504 | [-0.0860, -0.0150] | [-0.0980, -0.0048] |
| HotpotQA | main | tokens_plain_baseline | -0.0581 | [-0.0951, -0.0215] | [-0.1072, -0.0112] |
| HotpotQA | confirm | searches | +0.0474 | [0.0243, 0.0721] | [0.0174, 0.0804] |
| HotpotQA | confirm | tokens | -0.0060 | [-0.0322, 0.0215] | [-0.0410, 0.0302] |
| HotpotQA | confirm | tokens_plain_baseline | -0.0122 | [-0.0392, 0.0161] | [-0.0481, 0.0252] |
| MuSiQue | main | searches | -0.0237 | [-0.0581, 0.0106] | [-0.0691, 0.0219] |
| MuSiQue | main | tokens | -0.0541 | [-0.0898, -0.0192] | [-0.1008, -0.0079] |
| MuSiQue | main | tokens_plain_baseline | -0.0549 | [-0.0911, -0.0196] | [-0.1023, -0.0082] |
| MuSiQue | confirm | searches | -0.0053 | [-0.0374, 0.0267] | [-0.0488, 0.0361] |
| MuSiQue | confirm | tokens | -0.0373 | [-0.0697, -0.0055] | [-0.0803, 0.0048] |
| MuSiQue | confirm | tokens_plain_baseline | -0.0381 | [-0.0707, -0.0061] | [-0.0814, 0.0041] |

On HotpotQA the searches gap is positive in both splits (95% and 99% intervals above zero). The token gap is negative in main (95% and 99% intervals below zero, `tokens` and `tokens_plain_baseline`) and its interval includes zero in confirm. On MuSiQue the searches gap includes zero in both splits and the token gap is negative in both at 95%; at 99% it is below zero in main and includes zero in confirm.

## 6. Secondary analyses

`P1S` against the fixed-budget mixture in EM (pooled):

| Dataset | Cost | P1S gap in EM | 95% interval | 99% interval |
|---|---|---|---|---|
| HotpotQA | searches | +0.0283 | [0.0119, 0.0461] | [0.0066, 0.0510] |
| HotpotQA | tokens | -0.0347 | [-0.0561, -0.0133] | [-0.0634, -0.0062] |
| HotpotQA | tokens_plain_baseline | -0.0411 | [-0.0633, -0.0189] | [-0.0709, -0.0116] |
| MuSiQue | searches | -0.0214 | [-0.0454, 0.0025] | [-0.0524, 0.0096] |
| MuSiQue | tokens | -0.0527 | [-0.0773, -0.0280] | [-0.0856, -0.0208] |
| MuSiQue | tokens_plain_baseline | -0.0536 | [-0.0782, -0.0287] | [-0.0867, -0.0214] |

Shuffled-stop baseline (2,000 permutations, pooled): real score minus the mean of random stops with the same stop-step distribution.

| Dataset | Policy | Metric | Real | Shuffled mean | Difference | p value |
|---|---|---|---|---|---|---|
| HotpotQA | P1S | f1 | 0.495 | 0.434 | +0.0616 | 0.0005 |
| HotpotQA | P1S | em | 0.359 | 0.314 | +0.0447 | 0.0005 |
| HotpotQA | P2 | f1 | 0.589 | 0.576 | +0.0130 | 0.0125 |
| HotpotQA | P2 | em | 0.449 | 0.442 | +0.0063 | 0.1984 |
| MuSiQue | P1S | f1 | 0.229 | 0.190 | +0.0389 | 0.0005 |
| MuSiQue | P1S | em | 0.114 | 0.101 | +0.0134 | 0.0470 |
| MuSiQue | P2 | f1 | 0.302 | 0.291 | +0.0109 | 0.0435 |
| MuSiQue | P2 | em | 0.189 | 0.181 | +0.0078 | 0.1514 |

Stop-step distribution (questions, pooled):

| Dataset | Policy | Step 1 | Step 2 | Step 3 | Step 4 | Step 5 |
|---|---|---|---|---|---|---|
| HotpotQA | P1S | 557 | 94 | 26 | 10 | 13 |
| HotpotQA | P2 | 0 | 358 | 191 | 62 | 89 |
| HotpotQA | Oracle | 441 | 163 | 48 | 26 | 22 |
| MuSiQue | P1S | 384 | 148 | 50 | 31 | 87 |
| MuSiQue | P2 | 0 | 177 | 183 | 86 | 254 |
| MuSiQue | Oracle | 420 | 122 | 58 | 60 | 40 |

Share of questions with flag "Yes" at each step (`P1S`, pooled):

| Dataset | Step 1 | Step 2 | Step 3 | Step 4 | Step 5 | All steps |
|---|---|---|---|---|---|---|
| HotpotQA | 0.796 | 0.911 | 0.944 | 0.966 | 0.964 | 0.916 |
| MuSiQue | 0.549 | 0.706 | 0.767 | 0.817 | 0.820 | 0.732 |

### Error categories (pooled)

| Dataset | Policy | Correct | Over-searching | Premature stop | Not caused by stopping |
|---|---|---|---|---|---|
| HotpotQA | P0_k1 | 197 | 0 | 181 | 322 |
| HotpotQA | P0_k2 | 302 | 17 | 59 | 322 |
| HotpotQA | P0_k3 | 312 | 39 | 27 | 322 |
| HotpotQA | P0_k4 | 319 | 48 | 11 | 322 |
| HotpotQA | P0_k5 | 330 | 48 | 0 | 322 |
| HotpotQA | P1S | 251 | 0 | 127 | 322 |
| HotpotQA | P2 | 314 | 35 | 29 | 322 |
| HotpotQA | Oracle | 378 | 0 | 0 | 322 |
| MuSiQue | P0_k1 | 31 | 0 | 151 | 518 |
| MuSiQue | P0_k2 | 96 | 8 | 78 | 518 |
| MuSiQue | P0_k3 | 119 | 18 | 45 | 518 |
| MuSiQue | P0_k4 | 140 | 22 | 20 | 518 |
| MuSiQue | P0_k5 | 149 | 33 | 0 | 518 |
| MuSiQue | P1S | 80 | 1 | 101 | 518 |
| MuSiQue | P2 | 132 | 16 | 34 | 518 |
| MuSiQue | Oracle | 182 | 0 | 0 | 518 |

`P1S` has 127 premature stops on HotpotQA, against 29 for `P2` and 181 for `P0_k1`, and 101 on MuSiQue. The categories are defined in [evaluation.md](evaluation.md).

## 7. Overhead of the combined call

Mean extra tokens (prompt plus completion) of the combined call over a plain answer call on the same evidence, 20 evidence sets per step, 100 per dataset:

| Dataset | Step 1 | Step 2 | Step 3 | Step 4 | Step 5 | All (n = 100) | Prompt part | Completion part |
|---|---|---|---|---|---|---|---|---|
| HotpotQA | 26.20 | 26.50 | 27.65 | 28.40 | 27.10 | 27.17 | 23.00 | 4.17 |
| MuSiQue | 28.70 | 28.45 | 28.60 | 27.30 | 30.05 | 28.62 | 23.00 | 5.62 |

One HotpotQA evidence set (`5a84b2995542994c784dda11`, step 4) hit the cap in both calls. The combined reply was cut inside the second line and has no `Enough:` line; the plain reply stopped at 48 tokens. No MuSiQue reply hit a cap.

### Replies that could not be parsed

| Dataset | Steps (main and confirm) | Parse ok | Not parsed | Question and step |
|---|---|---|---|---|
| HotpotQA | 3500 | 3496 | 4 | `5a84b2995542994c784dda11` step 4, `5a84b2995542994c784dda11` step 5, `5adcdf455542994ed6169c11` step 5, `5ab7f22a5542991d322237d4` step 5 |
| MuSiQue | 3500 | 3497 | 3 | `4hop3__152056_698586_91248_54362` step 4, `4hop1__455862_508773_85832_745702` step 5, `3hop1__483843_40769_64047` step 4 |

All 7 replies reached the 64-token cap before an `Enough:` line. The flag of such a step is "No", so it never stops the agent. The HotpotQA question `5a84b2995542994c784dda11` is the one in the overhead sample above.

## 8. Comparison with the frozen study

The shared run is a separate run on the same question ids. Its fixed-budget scores are lower than those of the frozen study, for example HotpotQA `P0_k5` 0.611 against 0.649. **Compare policies only within the shared run.** This design does not separate the effect of the combined prompt from the effect of different retrieved evidence.

Fixed budgets, F1, shared minus frozen (pooled, paired):

| Dataset | Budget | Shared run F1 | Frozen run F1 | Difference | 95% interval |
|---|---|---|---|---|---|
| HotpotQA | P0_k1 | 0.398 | 0.427 | -0.0294 | [-0.0475, -0.0114] |
| HotpotQA | P0_k2 | 0.560 | 0.592 | -0.0327 | [-0.0543, -0.0114] |
| HotpotQA | P0_k3 | 0.585 | 0.628 | -0.0437 | [-0.0643, -0.0240] |
| HotpotQA | P0_k4 | 0.599 | 0.651 | -0.0528 | [-0.0746, -0.0309] |
| HotpotQA | P0_k5 | 0.611 | 0.649 | -0.0378 | [-0.0588, -0.0174] |
| MuSiQue | P0_k1 | 0.116 | 0.138 | -0.0221 | [-0.0344, -0.0100] |
| MuSiQue | P0_k2 | 0.244 | 0.260 | -0.0162 | [-0.0298, -0.0024] |
| MuSiQue | P0_k3 | 0.276 | 0.301 | -0.0249 | [-0.0415, -0.0084] |
| MuSiQue | P0_k4 | 0.317 | 0.328 | -0.0103 | [-0.0265, 0.0063] |
| MuSiQue | P0_k5 | 0.326 | 0.348 | -0.0225 | [-0.0407, -0.0040] |

`P1S` minus the frozen `P1` (pooled, paired):

| Dataset | Quantity | P1S | Frozen P1 | Difference | 95% interval |
|---|---|---|---|---|---|
| HotpotQA | f1 | 0.4951 | 0.6348 | -0.1396 | [-0.1698, -0.1101] |
| HotpotQA | searches | 1.326 | 2.423 | -1.097 | [-1.201, -0.993] |
| HotpotQA | tokens | 936.2 | 3432.9 | -2496.7 | [-2743.2, -2258.1] |
| MuSiQue | f1 | 0.2286 | 0.3307 | -0.1021 | [-0.1276, -0.0769] |
| MuSiQue | searches | 1.984 | 3.936 | -1.951 | [-2.074, -1.830] |
| MuSiQue | tokens | 2224.2 | 7577.7 | -5353.5 | [-5693.3, -5016.4] |

`P1S` against the fixed-budget mixture built from the frozen `P0_k` at the average tokens of `P1S` (two separate runs):

| Dataset | Level | P1S tokens | P1S F1 | Frozen fixed mixture F1 | Gap | Interval |
|---|---|---|---|---|---|---|
| HotpotQA | 95% | 936.2 | 0.495 | 0.558 | -0.0633 | [-0.0889, -0.0378] |
| HotpotQA | 99% | 936.2 | 0.495 | 0.558 | -0.0633 | [-0.0973, -0.0296] |
| MuSiQue | 95% | 2224.2 | 0.229 | 0.298 | -0.0696 | [-0.0944, -0.0453] |
| MuSiQue | 99% | 2224.2 | 0.229 | 0.298 | -0.0696 | [-0.1017, -0.0373] |

Share of steps with the same query and passages as the frozen trajectory:

| Dataset | Split | Same query | Same retrieved | Same query and retrieved |
|---|---|---|---|---|
| HotpotQA | main | 0.669 | 0.721 | 0.661 |
| HotpotQA | confirm | 0.551 | 0.616 | 0.542 |
| HotpotQA | pooled | 0.602 | 0.661 | 0.593 |
| MuSiQue | main | 0.957 | 0.963 | 0.957 |
| MuSiQue | confirm | 1.000 | 1.000 | 1.000 |
| MuSiQue | pooled | 0.982 | 0.984 | 0.981 |

## 9. Cache provenance

The run script uses the response cache file of the frozen runs (`results/cache/llm_cache.jsonl`, not in git). The manifests record the cache use of every run:

| Run | Time | Minutes | Cache entries at start | Calls: query / retry / answer_enough | Served from cache | New entries |
|---|---|---|---|---|---|---|
| HotpotQA main | 05 Dec 21:02 to 22:02 UTC | 60 | 8401 | 1500 / 508 / 1500 | 0 / 0 / 0 | 3508 |
| HotpotQA confirm | 06 Dec 09:04 to 10:29 UTC | 85 | 12495 | 2000 / 687 / 2000 | 0 / 0 / 0 | 4687 |
| MuSiQue main | 06 Dec 07:58 to 08:54 UTC | 56 | 9079 | 1500 / 440 / 1500 | 10 / 4 / 10 | 3416 |
| MuSiQue confirm | 06 Dec 10:49 to 11:20 UTC | 31 | 17182 | 2000 / 679 / 2000 | 2000 / 679 / 0 | 2000 |

- The query and retry prompts are the frozen ones (`src/prompts.py` is unchanged since `freeze-v1`), so entries written by earlier runs can match them. The combined prompt is new at `shared-v1`.
- A cached call returns the reply, token counts and time recorded by the earlier call. For served calls the recorded tokens are those of the earlier run, and the recorded seconds are not times of this run.
- `answer_enough` calls were fresh in HotpotQA main, HotpotQA confirm and MuSiQue confirm. In MuSiQue main 10 `answer_enough` calls were served from the cache: all five steps of two questions (`2hop__683203_72813`, `3hop1__64957_87694_64412`), which also had cached query calls (24 served calls in total).
- Which earlier run populated the cache is unknown; the manifests record only the number of entries at the start.
- The entry counts chain from MuSiQue main (9079 entries, 3416 new) to HotpotQA confirm (12495, 4687 new) to MuSiQue confirm (17182), so the cache is one file shared by both datasets. The 3508 new entries of HotpotQA main (which started with 8401) are not in that chain; the manifests do not explain this.
- In MuSiQue confirm all queries were replayed, so the share of steps equal to the frozen trajectory is 1.000 by construction. In HotpotQA main, HotpotQA confirm and MuSiQue main the queries were generated again, except 10 query and 4 retry calls of MuSiQue main; the share is 0.669 (HotpotQA main), 0.551 (HotpotQA confirm) and 0.957 (MuSiQue main).
- Wall-clock time of MuSiQue confirm is not comparable with the other runs, because 2,679 of its 4,679 calls were served from the cache.

## 10. Manifests

- All manifests record `git.dirty: true`. Colab replaces the tracked `results/` folder with a link to Google Drive, so git reports the committed result files as deleted.
- The `sources_sha256` values of every run manifest (pilot, main, confirm and the two overhead manifests) equal the hashes of the same files at tag `shared-v1`.
- The overhead manifests hold a `run start` event only; `measure_shared_overhead.py` does not write a `run end` event. The trajectory manifests hold one `run start` and one `run end` event each.

## 11. Departures from the declaration

No departure was found. Compared with [shared_call_preregistration.md](shared_call_preregistration.md): the combined prompt text, the settings in `configs/shared_call.yaml`, the stop rules and cost rules of each policy (`src/shared_policies.py`), the `tokens_plain_baseline` rule, the overhead sample (checked by `load_overhead` against the declared 100 evidence sets, 20 per step) and its timing after tag `shared-v1`, the question counts and ids, the pilot gate, the criterion and the statistics (10,000 resamples, 2,000 permutations, seed 42), and the reporting of cache use. The declaration expected the same queries and passages as the frozen trajectories apart from model nondeterminism; the observed shares are in section 8.

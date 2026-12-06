# Stopping policies

What each policy does, how its cost is counted, and what limits the comparison. Implementation: `src/policies.py`. Workflow context: [workflow.md](workflow.md).

## 1. Policies

A policy returns the search step `s` (1 to 5) at which it stops; the final answer is the draft answer of step `s`. If a rule never fires, the policy stops at step 5.

| Policy | Idea | Stops at the first step `s` where | Signal source |
|---|---|---|---|
| `P0_k1` to `P0_k5` | Fixed budget | `s = k` | none |
| `P1` | Self-decided | the model answers Yes to "do the passages contain all the information needed?" | `p1_enough` |
| `P2` | Answer stability | the draft equals the previous draft after normalisation, and is not an abstention (so `s >= 2`) | `draft_answer` |
| `P3` | Sub-question coverage | every sub-question from the decomposition is marked covered | `p3_covered` |
| `Oracle` | Reference | the draft is an exact match with the gold answer; if no step is correct, the step with the best F1 | gold answer |

Notes:

- **P0** is the baseline curve. Adaptive policies are judged against it ([evaluation.md](evaluation.md#3-statistical-methods)).
- **P2** treats a draft as an abstention if it is empty, "none", "na", or at most ten words containing a phrase such as "unknown", "not enough information", "insufficient" or "cannot be determined". Two identical abstentions do not trigger a stop.
- **Oracle** uses gold answers and is not a deployable policy. It shows how much room a perfect stopping rule would have on the same trajectories.

## 2. Post-hoc variants and thresholds

These were defined after looking at the main set and are judged on the confirm set only. The declaration, written before the confirm results were generated, is [variants_preregistration.md](variants_preregistration.md).

| Name | Stops at the first `s` where |
|---|---|
| `P1_min2` | `s >= 2` and P1 says Yes |
| `P3_min2` | `s >= 2` and P3 says all covered |
| `P1_c2` | `s >= 2` and P1 says Yes at `s` and `s-1` |
| `P1&P3` | P1 says Yes and P3 says all covered |
| `P3&P2` | P3 says all covered and the P2 rule holds |
| `P1_t<tau>` | `P(yes) >= tau`, with tau in 0.5, 0.8, 0.9, 0.95, 0.99, 0.999, 0.9999 (from the P(yes) replay) |

## 3. Cost accounting

The agent made every call at every step, but a policy is charged only for the calls it would have needed. Cost has two forms: `tokens` (Ollama prompt plus completion tokens) and `calls`. `searches` is the stop step `s`.

| Policy | Calls charged (`policy_cost`) |
|---|---|
| `P0_k`, `Oracle` | queries and retries of steps `1..s`, plus the answer call of step `s` |
| `P1` | as P0, plus the P1 check of every step `1..s` |
| `P2` | queries and retries of `1..s`, plus the answer call of every step `1..s` (it needs the drafts, so there is no separate final call) |
| `P3` | as P0, plus the decomposition call and the P3 check of every step `1..s` |
| `P1_min2`, `P3_min2` | as P1 and P3, without the check of step 1 |
| `P1_c2` | as P1 |
| `P1&P3` | as P0, plus the decomposition call and both checks of every step |
| `P3&P2` | queries and retries, the decomposition call, the P3 check and the answer of every step |

A check re-sends the retrieved passages as prompt tokens, so it costs nearly as much as a search step even though its output is a few tokens.

`tokens_shared` (in `src/analysis.py`) is a sensitivity analysis: the P0 cost at the stop step plus only the completion tokens of the checks (plus the decomposition call for P3). It is a lower bound that an implementation with one combined call per step cannot reach, because reaching it would require the passages to be processed only once across steps. It is not the cost of the agent that was run.

## 4. Limitations of the comparison

- **No feedback.** In a deployed agent the check result could steer the next query. Here it cannot, which keeps trajectories identical across policies but may understate what a live policy could do.
- **Checks are separate calls.** Merging a check into the answer call would make P1 and P3 cheaper. `tokens_shared` is a lower bound for this case that an implementation with one combined call per step cannot reach, because it would require the passages to be processed only once across steps. This was tested for P1 with an agent that makes one combined call per step ([section 5](#5-shared-call-policies), [shared_call_results.md](shared_call_results.md)); P3 was not tested.
- **Prompt sensitivity.** The P1 and P3 checks depend on one prompt each, on one 4B model. Other prompts or models can give different signals; this was not tested.
- **Verdict noise.** Replaying the P1 check on the saved passages gives a different verdict than the stored one for roughly 3% of steps ([reproduction.md](reproduction.md#6-reproducibility-notes)).
- **Post-hoc rules.** Variants and thresholds were chosen after seeing the main set, which is why they are judged on held-out questions with 99% intervals.
- **Oracle.** It is computed from exact match on drafts, not from any deployable signal.

## 5. Shared-call policies

The shared-call agent makes one combined call per step that returns the draft answer and an `Enough: Yes|No` flag; there is no decomposition call, so P3 does not exist there. The policies are applied offline to its trajectories (`src/shared_policies.py`). The full declaration is in [shared_call_preregistration.md](shared_call_preregistration.md); results are in [shared_call_results.md](shared_call_results.md).

| Policy | Stops at the first step `s` where | Calls charged |
|---|---|---|
| `P0_k1` to `P0_k5` | `s = k` | queries and retries of steps `1..s`, plus the combined call of step `s` |
| `P1S` | the `Enough` flag is Yes (step 5 if it never is) | queries and retries of `1..s`, plus the combined call of every step `1..s` |
| `P2` | the existing P2 rule on the drafts | as `P1S` |
| `Oracle` | the existing oracle rule (reference only) | as `P0_k` |

`P1S` and `P2` need a draft at every step, so they cost the same at the same stop step. A reply without a readable `Enough:` line counts as "No", so it never stops the agent.

The combined call is longer than a plain answer call, which raises the cost of `P0_k` and favours `P1S`. `tokens_plain_baseline` is `tokens` minus `n` times the overhead, the mean token difference between the combined and the plain answer call on the same evidence, measured once per dataset. `n` is 1 for `P0_k` and `Oracle`, the stop step `s` for `P2` and 0 for `P1S`.

# CLAUDE.md

Research project: \_Comparing Stopping Policies for Search Agents in Multi-Hop Question Answering with Small Open-Weight Models. A search agent (Qwen3.5-4B via Ollama, BM25, HotpotQA and MuSiQue-Ans) always runs 5 steps and saves a trajectory. Stopping policies P0 (fixed k=1..5), P1, P2, P3 and Oracle are applied offline to the saved trajectories and charged only for the model calls they need. Docs: `README.md` and `docs/`.

## Hard rules

- **Frozen code, never edit:** `src/agent.py`, `src/prompts.py`, `src/llm.py`, `src/retriever.py`, and the existing values in `configs/default.yaml`. They produced the saved trajectories (tags `freeze-v1`, `confirm-v2`). The shared-call experiment froze its own files at tag `shared-v1`; they are listed in the Pilot log of `docs/shared_call_preregistration.md`. New experiments go in new files (new modules, new scripts, new config files).
- **Saved results are immutable:** never edit, overwrite or regenerate files in `results/trajectories/`, `results/tables/`, `results/figures/` that already exist. New experiments use distinct file names.
- Never move, delete or re-create the tags `freeze-v1`, `confirm-v2` and `shared-v1`.
- `results/` is immutable: existing files are never edited, overwritten or regenerated.
- The frozen files are listed in `docs/shared_call_preregistration.md`.
- The user does all git commits and tags.
- Changes to existing modules (`src/policies.py`, `src/evaluate.py`, `src/analysis.py`, `src/plots.py`, existing scripts) must be additive, with defaults that keep current behaviour. All existing tests must pass, and the existing tables must still be reproduced exactly (`tests/test_reproduce.py`).
- **No model runs.** Ollama is not available in this environment and runs happen on Colab (T4), done by the user. Never invent, estimate or hand-write experimental results. If something was not verified, say so.
- No new dependencies. Python 3.11, versions pinned in `requirements.txt`.
- Do not change anything in the paper or `docs/results.md` unless asked.

## Working agreement

- Read the relevant code first. For any change touching more than one file, show a short plan and wait for approval.
- Ask which files you need if they are not in the repository, and wait for them.
- **Never commit, tag or push, and never run `git add`, `git commit`, `git tag`, `git push`, `git stash`, `git reset`, `git checkout` or `git rebase`.** The user makes every commit and tag. Only read-only git commands are allowed (`git status`, `git diff`, `git log`, `git show`, `git ls-files`). Leave changes uncommitted in the working tree.
- At the end of each phase give a **commit plan** as plain text, in the order I should commit. For each commit: the exact copy-pastable `git add <files>` line and ONE short message with a conventional prefix (`feat:`, `fix:`, `docs:`, `test:`, `refactor:`, `chore:`). Split logically (for example docs, code, tests, config in separate commits), never mix unrelated changes, and list any untracked files so none is forgotten. No year, no trailers, no body unless essential.
- Code style: match the existing code (type hints, small functions, pandas/numpy, no docstrings). Do not add comments unless the reason is non-obvious.
- Docs are short and factual, in English, with no year in timeline text and no marketing language.

## Commands

```bash
docker compose build                       # required after code changes: code is baked into the image
docker compose run --rm --no-deps app python -m pytest tests -q
docker compose run --rm --no-deps app python scripts/run_eval.py --dataset <hotpotqa|musique> --split <pilot|main|confirm>
docker compose run --rm --no-deps app python scripts/run_analysis.py --dataset <d> --split <s>
docker compose run --rm --no-deps app python scripts/run_pooled.py --dataset <d>
docker compose run --rm app python scripts/run_agent.py --dataset <d> --split <s>   # needs Ollama; user runs this on Colab
```

Locally without Docker: `python -m pytest tests -q`.

## Map

| Path                                                                | Role                                                                                                   |
| ------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------ |
| `src/agent.py`, `src/prompts.py`, `src/llm.py`, `src/retriever.py`  | Frozen: agent loop, prompts, Ollama wrapper with sha256 cache, BM25                                    |
| `src/policies.py`                                                   | Stop rules and per-policy cost accounting (`stop_step`, `policy_cost`)                                 |
| `src/evaluate.py`, `src/metrics.py`, `src/stats.py`                 | Per-question evaluation, EM/F1, bootstrap                                                              |
| `src/analysis.py`                                                   | Matched-cost comparison, shuffled-stop baseline, signals, thresholds                                   |
| `src/plots.py`, `src/pooled.py`, `src/manifest.py`, `src/replay.py` | Figures, pooling, run manifests, P(yes) replay                                                         |
| `scripts/`                                                          | `run_agent`, `run_eval`, `run_analysis`, `run_pooled`, `run_variants`, `run_p1_logprobs`, data scripts |
| `src/shared_agent.py`, `src/shared_prompts.py`, `configs/shared_call.yaml` | Shared-call agent (one combined call per step), combined prompt, settings; frozen at `shared-v1`        |
| `src/shared_policies.py`, `src/shared_analysis.py`                  | Shared-call stop rules and cost, `tokens_plain_baseline`, matched-cost tables, pilot gate, overhead     |
| `scripts/run_shared_agent.py`, `scripts/measure_shared_overhead.py`, `scripts/run_shared_eval.py` | Shared-call run (needs Ollama, on Colab), overhead measurement (needs Ollama), evaluation |
| `notebooks/run_on_colab.ipynb`, `notebooks/run_shared_on_colab.ipynb` | Colab notebooks for the frozen study and the shared-call experiment                                 |
| `tests/`, `tests/helpers.py`                                        | pytest suite (`test_shared_*.py` for the shared-call code); `make_traj` builds synthetic trajectories                                                |
| `docs/`                                                             | workflow, stopping_policies, methodology, evaluation, reproduction, results                            |

## Domain invariants

- **No-feedback rule:** stopping checks are recorded but never enter the agent's prompts, so one trajectory serves every policy.
- **Cost accounting:** a policy is charged queries and retries up to its stop step, plus the answer calls and checks it needs (P0 and Oracle: last answer; P1: sufficiency check at every step; P2: draft at every step; P3: decomposition and coverage check at every step). Tokens are Ollama prompt plus completion tokens.
- **Matched-cost comparison:** an adaptive policy is compared with a mixture of the two neighbouring fixed budgets with equal average cost (`compare_to_curve`).
- **Statistics:** paired bootstrap, 10,000 resamples, seed 42; 95% and 99% intervals. Shuffled-stop baseline uses 2,000 permutations.
- **Splits:** pilot 30, main 300, confirm 400 per dataset, same seed 42, disjoint. Pooled results (700) exist for the frozen policies (`*_pooled_*` tables) and for the shared-call experiment (`*_pooled_shared_*` tables); variants and thresholds are never pooled.
- **Pre-declaration discipline:** any new variant or experiment is declared in `docs/` (rules, cost, decision criterion) and committed before the data used to judge it is evaluated. All results are reported, including negative ones.
- Oracle uses gold answers: it is a reference, not a policy.

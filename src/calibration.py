import numpy as np
import pandas as pd

from src.evaluate import answers_of
from src.metrics import best_over_answers, exact_match

N_BINS = 10
LABELS = ("em", "all_gold")
SUMMARY_COLUMNS = (
    "label", "signal", "n_questions", "n_steps",
    "base_rate", "base_rate_lo", "base_rate_hi",
    "brier", "brier_lo", "brier_hi",
    "ece", "ece_lo", "ece_hi",
    "auroc", "auroc_lo", "auroc_hi",
    "tp", "fp", "fn", "tn",
    "share_yes", "share_yes_lo", "share_yes_hi",
    "precision", "precision_lo", "precision_hi",
    "recall", "recall_lo", "recall_hi",
    "replay_mismatch",
)
BY_STEP_COLUMNS = (
    "label", "step", "n",
    "base_rate", "base_rate_lo", "base_rate_hi",
    "share_yes", "share_yes_lo", "share_yes_hi",
    "mean_p_yes", "mean_p_yes_lo", "mean_p_yes_hi",
    "auroc", "auroc_lo", "auroc_hi",
)
FLAG_COLUMNS = (
    "label", "step", "n_steps", "tp", "fp", "fn", "tn",
    "base_rate", "base_rate_lo", "base_rate_hi",
    "share_yes", "share_yes_lo", "share_yes_hi",
    "precision", "precision_lo", "precision_hi",
    "recall", "recall_lo", "recall_hi",
)


def replay_index(rows: list[dict]) -> dict:
    index = {}
    for row in rows:
        if row["id"] in index:
            raise ValueError(f"question {row['id']} appears twice in the replay file")
        index[row["id"]] = row["steps"]
    return index


def step_frame(trajectories: list[dict], replay: dict | None = None) -> pd.DataFrame:
    rows = []
    for traj in trajectories:
        answers = answers_of(traj)
        gold = set(traj["gold_pids"])
        replayed = replay[traj["id"]] if replay is not None else None
        if replayed is not None and [r["step"] for r in replayed] != [s["step"] for s in traj["steps"]]:
            raise ValueError(f"question {traj['id']}: replay steps do not match the trajectory")
        seen = set()
        for i, step in enumerate(traj["steps"]):
            seen |= {r["pid"] for r in step["retrieved"]}
            row = {
                "id": traj["id"],
                "step": step["step"],
                "yes": bool(step["p1_enough"]),
                "em": best_over_answers(exact_match, step["draft_answer"], answers) == 1.0,
                "all_gold": gold <= seen,
            }
            if replayed is not None:
                row["p_yes"] = replayed[i]["p_yes"]
                row["matches_stored"] = replayed[i]["matches_stored"]
            rows.append(row)
    return pd.DataFrame(rows)


def to_matrices(frame: pd.DataFrame) -> dict:
    columns = [c for c in ("p_yes", "yes", "em", "all_gold", "matches_stored") if c in frame.columns]
    return {c: frame.pivot(index="id", columns="step", values=c).to_numpy(dtype=float) for c in columns}


def _bin_index(p: np.ndarray, n_bins: int) -> np.ndarray:
    return np.minimum((p * n_bins).astype(int), n_bins - 1)


def brier(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


def ece(p: np.ndarray, y: np.ndarray, n_bins: int = N_BINS) -> float:
    idx = _bin_index(p, n_bins)
    sum_p = np.bincount(idx, weights=p, minlength=n_bins)
    sum_y = np.bincount(idx, weights=y, minlength=n_bins)
    return float(np.abs(sum_p - sum_y).sum() / len(p))


def auroc(p: np.ndarray, y: np.ndarray) -> float:
    positive = y == 1
    n_pos = int(positive.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = pd.Series(p).rank().to_numpy()
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def bin_table(p: np.ndarray, y: np.ndarray, n_bins: int = N_BINS) -> pd.DataFrame:
    idx = _bin_index(p, n_bins)
    n = np.bincount(idx, minlength=n_bins)
    sum_p = np.bincount(idx, weights=p, minlength=n_bins)
    sum_y = np.bincount(idx, weights=y, minlength=n_bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_p = np.where(n > 0, sum_p / n, np.nan)
        rate = np.where(n > 0, sum_y / n, np.nan)
    edges = np.linspace(0, 1, n_bins + 1)
    return pd.DataFrame({"bin_lo": edges[:-1], "bin_hi": edges[1:], "n": n, "mean_p_yes": mean_p, "observed_rate": rate})


def signal_metrics(p: np.ndarray, y: np.ndarray, n_bins: int = N_BINS) -> dict:
    return {"brier": brier(p, y), "ece": ece(p, y, n_bins), "auroc": auroc(p, y)}


def constant_metrics(y: np.ndarray) -> dict:
    rate = float(np.mean(y))
    return {"base_rate": rate, "brier": rate * (1 - rate)}


def confusion(verdict: np.ndarray, y: np.ndarray) -> dict:
    yes, positive = verdict == 1, y == 1
    tp, fp = int((yes & positive).sum()), int((yes & ~positive).sum())
    fn, tn = int((~yes & positive).sum()), int((~yes & ~positive).sum())
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "base_rate": (tp + fn) / len(y),
        "share_yes": (tp + fp) / len(y),
        "precision": tp / (tp + fp) if tp + fp else float("nan"),
        "recall": tp / (tp + fn) if tp + fn else float("nan"),
    }


def resample_index(n_questions: int, n_boot: int, seed: int = 42) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n_questions, size=(n_boot, n_questions))


def _interval(fn, idx: np.ndarray, keys, alpha: float = 0.05) -> dict:
    point = fn(np.arange(idx.shape[1]))
    samples = pd.DataFrame([fn(rows) for rows in idx])
    out = dict(point)
    for key in keys:
        out[f"{key}_lo"] = float(samples[key].quantile(alpha / 2))
        out[f"{key}_hi"] = float(samples[key].quantile(1 - alpha / 2))
    return out


def summary_table(m: dict, n_boot: int = 10000, seed: int = 42, n_bins: int = N_BINS) -> pd.DataFrame:
    p, verdict = m["p_yes"], m["yes"]
    n_questions = p.shape[0]
    idx = resample_index(n_questions, n_boot, seed)
    mismatch = float(1 - m["matches_stored"].mean()) if "matches_stored" in m else float("nan")
    rows = []
    for label in LABELS:
        y = m[label]
        head = {"label": label, "n_questions": n_questions, "n_steps": int(y.size)}
        rows.append({**head, "signal": "base_rate", **_interval(lambda q: constant_metrics(y[q].ravel()), idx, ("base_rate", "brier"))})
        rows.append(
            {
                **head,
                "signal": "p_yes",
                **_interval(lambda q: signal_metrics(p[q].ravel(), y[q].ravel(), n_bins), idx, ("brier", "ece", "auroc")),
                "replay_mismatch": mismatch,
            }
        )
        rows.append(
            {
                **head,
                "signal": "stored_verdict",
                **_interval(lambda q: confusion(verdict[q].ravel(), y[q].ravel()), idx, ("base_rate", "share_yes", "precision", "recall")),
            }
        )
    return pd.DataFrame(rows).reindex(columns=list(SUMMARY_COLUMNS))


def bins_table(m: dict, n_bins: int = N_BINS) -> pd.DataFrame:
    parts = [bin_table(m["p_yes"].ravel(), m[label].ravel(), n_bins).assign(label=label) for label in LABELS]
    return pd.concat(parts, ignore_index=True)[["label", "bin_lo", "bin_hi", "n", "mean_p_yes", "observed_rate"]]


def by_step_table(m: dict, n_boot: int = 10000, seed: int = 42) -> pd.DataFrame:
    p, verdict = m["p_yes"], m["yes"]
    n_questions, n_steps = p.shape
    idx = resample_index(n_questions, n_boot, seed)
    keys = ("base_rate", "share_yes", "mean_p_yes", "auroc")
    rows = []
    for label in LABELS:
        y = m[label]
        for s in range(n_steps):
            fn = lambda q: {
                "base_rate": float(y[q, s].mean()),
                "share_yes": float(verdict[q, s].mean()),
                "mean_p_yes": float(p[q, s].mean()),
                "auroc": auroc(p[q, s], y[q, s]),
            }
            rows.append({"label": label, "step": s + 1, "n": n_questions, **_interval(fn, idx, keys)})
    return pd.DataFrame(rows).reindex(columns=list(BY_STEP_COLUMNS))


def flag_quality_table(m: dict, n_boot: int = 10000, seed: int = 42) -> pd.DataFrame:
    verdict = m["yes"]
    n_questions, n_steps = verdict.shape
    idx = resample_index(n_questions, n_boot, seed)
    groups = [(str(s + 1), [s]) for s in range(n_steps)] + [("all", list(range(n_steps)))]
    keys = ("base_rate", "share_yes", "precision", "recall")
    rows = []
    for label in LABELS:
        y = m[label]
        for name, columns in groups:
            fn = lambda q: confusion(verdict[q][:, columns].ravel(), y[q][:, columns].ravel())
            rows.append({"label": label, "step": name, "n_steps": n_questions * len(columns), **_interval(fn, idx, keys)})
    return pd.DataFrame(rows).reindex(columns=list(FLAG_COLUMNS))


def compact_table(summary: pd.DataFrame, flags: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for label in LABELS:
        part = summary[summary["label"] == label].set_index("signal")
        flag = flags[(flags["label"] == label) & (flags["step"] == "all")].iloc[0]
        rows.append(
            {
                "label": label,
                "base_rate": part.loc["base_rate", "base_rate"],
                "brier": part.loc["p_yes", "brier"],
                "ece": part.loc["p_yes", "ece"],
                "auroc": part.loc["p_yes", "auroc"],
                "p1_precision": part.loc["stored_verdict", "precision"],
                "p1_recall": part.loc["stored_verdict", "recall"],
                "shared_base_rate": flag["base_rate"],
                "shared_precision": flag["precision"],
                "shared_recall": flag["recall"],
            }
        )
    return pd.DataFrame(rows)

"""Metrics as reported by Cheng et al. (2025) and the starter notebook.

- accuracy:           share of correct answers (main leaderboard score)
- hedging_rate:       share of not attempted answers
- attempted_accuracy: correct / (correct + incorrect)
- f1:                 harmonic mean of accuracy and attempted accuracy (notebook definition)

The notebook's bootstrap calls `random.seed(0)`, which does not seed `DataFrame.sample`,
so its confidence intervals are not reproducible. Here a seeded numpy Generator is used.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd


def _counts(letters: pd.Series) -> tuple[int, int, int, int]:
    n = len(letters)
    return n, int((letters == "A").sum()), int((letters == "B").sum()), int((letters == "C").sum())


def accuracy(letters: pd.Series) -> float:
    n, c, _, _ = _counts(letters)
    return c / n if n else 0.0


def hedging_rate(letters: pd.Series) -> float:
    n, _, _, na = _counts(letters)
    return na / n if n else 0.0


def attempted_accuracy(letters: pd.Series) -> float:
    _, c, i, _ = _counts(letters)
    return c / (c + i) if (c + i) else 0.0


def f1_score(letters: pd.Series) -> float:
    acc, att = accuracy(letters), attempted_accuracy(letters)
    return 2 * att * acc / (att + acc) if (att + acc) > 0 else 0.0


def bootstrap_ci(
    letters: pd.Series,
    metric: Callable[[pd.Series], float],
    n_iterations: int = 1000,
    confidence_level: float = 0.95,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Returns (lower, upper, radius); radius = max distance to the observed value,
    which is the "±" value the notebook reports."""
    values = letters.to_numpy()
    rng = np.random.default_rng(seed)
    observed = metric(letters)
    scores = [
        metric(pd.Series(values[rng.integers(0, len(values), len(values))]))
        for _ in range(n_iterations)
    ]
    alpha = (1.0 - confidence_level) / 2.0
    lower = float(np.percentile(scores, alpha * 100.0))
    upper = float(np.percentile(scores, (1.0 - alpha) * 100.0))
    return lower, upper, max(observed - lower, upper - observed)


def summarize(letters: pd.Series, n_iterations: int = 1000, seed: int = 0) -> dict:
    n, c, i, na = _counts(letters)
    _, _, f1_ci = bootstrap_ci(letters, f1_score, n_iterations, seed=seed)
    _, _, acc_ci = bootstrap_ci(letters, accuracy, n_iterations, seed=seed)
    return {
        "n": n,
        "correct": c,
        "incorrect": i,
        "not_attempted": na,
        "accuracy": accuracy(letters),
        "accuracy_ci": acc_ci,
        "hedging_rate": hedging_rate(letters),
        "attempted_accuracy": attempted_accuracy(letters),
        "f1": f1_score(letters),
        "f1_ci": f1_ci,
    }


def cohens_kappa(a: pd.Series, b: pd.Series) -> float:
    """Agreement between judge and human grades on the same items."""
    a, b = a.reset_index(drop=True), b.reset_index(drop=True)
    labels = sorted(set(a) | set(b))
    p_o = float((a == b).mean())
    p_e = sum(float((a == lab).mean()) * float((b == lab).mean()) for lab in labels)
    return (p_o - p_e) / (1 - p_e) if p_e < 1 else 1.0

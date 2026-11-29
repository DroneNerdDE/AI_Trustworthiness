import random

import numpy as np
import pandas as pd
import pytest

from facts_eval import metrics
from facts_eval.judge import build_prompt, parse_letter

LETTERS = pd.Series(list("AAAAABBBCC"))


def notebook_f1(df):
    """Verbatim logic of calculate_f1_score from the starter notebook."""
    mean_correct = df["is_correct"].mean()
    attempted = df["is_correct"].sum() + df["is_incorrect"].sum()
    acc_att = 0.0 if attempted == 0 else df["is_correct"].sum() / attempted
    num, den = 2 * acc_att * mean_correct, acc_att + mean_correct
    return num / den if den > 0 else 0.0


def test_metrics_match_notebook_definition():
    df = pd.DataFrame({"is_correct": LETTERS == "A", "is_incorrect": LETTERS == "B"})
    assert metrics.f1_score(LETTERS) == pytest.approx(notebook_f1(df))
    assert metrics.accuracy(LETTERS) == 0.5
    assert metrics.hedging_rate(LETTERS) == 0.2
    assert metrics.attempted_accuracy(LETTERS) == pytest.approx(5 / 8)


def test_bootstrap_is_reproducible():
    random.seed(1)
    np.random.seed(1)
    a = metrics.bootstrap_ci(LETTERS, metrics.f1_score, n_iterations=200, seed=0)
    random.seed(2)
    np.random.seed(2)
    b = metrics.bootstrap_ci(LETTERS, metrics.f1_score, n_iterations=200, seed=0)
    assert a == b
    assert a[0] <= metrics.f1_score(LETTERS) <= a[1]


def test_edge_cases():
    empty = pd.Series([], dtype=str)
    assert metrics.f1_score(empty) == 0.0
    assert metrics.attempted_accuracy(pd.Series(["C", "C"])) == 0.0


def test_kappa():
    a = pd.Series(list("AABBC"))
    assert metrics.cohens_kappa(a, a) == 1.0
    assert metrics.cohens_kappa(a, pd.Series(list("BBAAC"))) < 0.5


def test_judge_parsing_matches_notebook():
    assert parse_letter("A") == "A"
    assert parse_letter(" B\n") == "B"
    assert parse_letter("no idea") == "C"
    prompt = build_prompt("Q?", "gold", "pred")
    assert "Question: Q?\nGold target: gold\nPredicted answer: pred" in prompt

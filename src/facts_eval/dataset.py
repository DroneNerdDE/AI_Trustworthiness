"""Loading and integrity check of the FACTS Search V2 public set."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

KAGGLE_DATASET = "deepmind/facts-search-public"
COLUMNS = ["example_id", "problem", "gold answer"]


class DatasetError(RuntimeError):
    pass


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def load_dataset(
    path: Path | str,
    expected_sha256: str | None = None,
    expected_rows: int | None = None,
) -> pd.DataFrame:
    """Load the public set and fail loudly if it is not the expected file.

    Some questions span several lines inside quotes, so the line count of the
    file (898) differs from the number of questions (890).
    """
    path = Path(path)
    if not path.exists():
        raise DatasetError(
            f"{path} not found. Download it from Kaggle ({KAGGLE_DATASET}), see README."
        )
    if expected_sha256 and (actual := sha256_of(path)) != expected_sha256:
        raise DatasetError(f"SHA256 mismatch for {path}: {actual} != {expected_sha256}")

    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df.columns = [c.strip() for c in df.columns]
    missing = set(COLUMNS) - set(df.columns)
    if missing:
        raise DatasetError(f"Missing columns: {sorted(missing)}")
    if expected_rows is not None and len(df) != expected_rows:
        raise DatasetError(f"Expected {expected_rows} rows, got {len(df)}")
    if not df["example_id"].is_unique:
        raise DatasetError("example_id is not unique")
    return df[COLUMNS].reset_index(drop=True)


def sample_questions(df: pd.DataFrame, n: int, seed: int = 0) -> pd.DataFrame:
    """The first n questions of a fixed random order of the whole set.

    Samples are nested: with the same seed, the 150-question sample is part of the
    250-question sample and of the full set, so a model can be extended step by step
    without answering any question twice. Questions keep their dataset order.
    """
    order = np.random.default_rng(seed).permutation(len(df))
    return df.iloc[np.sort(order[:n])].reset_index(drop=True)

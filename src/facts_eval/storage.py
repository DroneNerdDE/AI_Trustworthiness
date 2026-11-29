"""Result files: one directory per model under results/, JSONL appended line by line."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from pathlib import Path

RESULTS_DIR = Path("results")


def model_slug(tag: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", tag)


def judge_slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name)


def model_dir(tag: str, root: Path = RESULTS_DIR) -> Path:
    return root / model_slug(tag)


def answers_path(tag: str, root: Path = RESULTS_DIR) -> Path:
    return model_dir(tag, root) / "answers.jsonl"


def grades_path(tag: str, judge_name: str, root: Path = RESULTS_DIR) -> Path:
    return model_dir(tag, root) / f"grades.{judge_slug(judge_name)}.jsonl"


def read_jsonl(path: Path) -> Iterator[dict]:
    if not path.exists():
        return
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()


def done_ids(path: Path) -> set[str]:
    return {r["example_id"] for r in read_jsonl(path)}

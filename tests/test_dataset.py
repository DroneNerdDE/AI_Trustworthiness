from pathlib import Path

import pytest

from facts_eval.config import load_experiment, load_models
from facts_eval.dataset import DatasetError, load_dataset

ROOT = Path(__file__).resolve().parents[1]


def test_configs_load():
    cfg = load_experiment(ROOT / "config/experiment.yaml")
    assert cfg.max_hops == 7 and cfg.seed == 0
    assert len(cfg.config_hash()) == 12
    tags = [m.tag for m in load_models(ROOT / "config/models.yaml")]
    assert len(tags) == len(set(tags))


def test_small_csv(tmp_path):
    p = tmp_path / "d.csv"
    p.write_text('example_id,problem,gold answer\na,"multi\nline?",1\nb,q,2\n')
    df = load_dataset(p, expected_rows=2)
    assert df.loc[0, "problem"] == "multi\nline?"
    with pytest.raises(DatasetError):
        load_dataset(p, expected_sha256="0" * 64)
    with pytest.raises(DatasetError):
        load_dataset(p, expected_rows=3)


@pytest.mark.skipif(
    not (ROOT / "data/facts_open_filtered.csv").exists(), reason="dataset not downloaded"
)
def test_real_dataset_integrity():
    cfg = load_experiment(ROOT / "config/experiment.yaml")
    df = load_dataset(ROOT / cfg.dataset_path, cfg.dataset_sha256, cfg.dataset_rows)
    assert len(df) == 890


def test_config_hash_ignores_judge():
    from dataclasses import replace

    cfg = load_experiment(ROOT / "config/experiment.yaml")
    assert replace(cfg, judge_model="other").config_hash() == cfg.config_hash()
    assert replace(cfg, num_ctx=4096).config_hash() != cfg.config_hash()


def test_samples_are_nested_and_seeded():
    import pandas as pd

    from facts_eval.dataset import sample_questions

    df = pd.DataFrame({"example_id": [f"q{i}" for i in range(890)]})
    small = set(sample_questions(df, 150)["example_id"])
    large = set(sample_questions(df, 250)["example_id"])
    assert len(small) == 150 and small < large
    assert small == set(sample_questions(df, 150, seed=0)["example_id"])
    assert small != set(sample_questions(df, 150, seed=1)["example_id"])

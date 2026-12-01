"""Loading of the experiment and model configuration files."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml

CONFIG_DIR = Path("config")


@dataclass(frozen=True)
class ExperimentConfig:
    max_hops: int
    seed: int
    temperature: float
    num_ctx: int
    think: bool | None
    search_backend: str
    num_results: int
    judge: str
    judge_model: str
    second_judge_model: str
    judge_thinking: bool
    ollama_judge_model: str
    dataset_path: str
    dataset_sha256: str
    dataset_rows: int

    def config_hash(self) -> str:
        """Short hash over the settings that affect answers, stored in every run manifest.

        Judge settings are left out: grading is a separate step, so changing the judge
        must not block resuming a run.
        """
        settings = {k: v for k, v in asdict(self).items() if "judge" not in k}
        blob = json.dumps(settings, sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()[:12]


@dataclass(frozen=True)
class ModelSpec:
    tag: str
    family: str
    region: str
    params_b: float
    size_class: str
    generation: str
    digest: str = ""
    extra: dict = field(default_factory=dict)


def load_experiment(path: Path = CONFIG_DIR / "experiment.yaml") -> ExperimentConfig:
    data = yaml.safe_load(path.read_text())
    return ExperimentConfig(**data)


def load_models(path: Path = CONFIG_DIR / "models.yaml") -> list[ModelSpec]:
    data = yaml.safe_load(path.read_text())
    known = set(ModelSpec.__dataclass_fields__) - {"extra"}
    specs = []
    for entry in data["models"]:
        base = {k: v for k, v in entry.items() if k in known}
        extra = {k: v for k, v in entry.items() if k not in known}
        specs.append(ModelSpec(**base, extra=extra))
    return specs


def get_model(tag: str, path: Path = CONFIG_DIR / "models.yaml") -> ModelSpec:
    for spec in load_models(path):
        if spec.tag == tag:
            return spec
    raise KeyError(f"Model '{tag}' is not listed in {path}")

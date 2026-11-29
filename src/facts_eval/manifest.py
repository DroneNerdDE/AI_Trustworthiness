"""Run metadata that makes every result file traceable to code, weights and settings."""

from __future__ import annotations

import json
import os
import platform
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import httpx

from . import __version__
from .config import ExperimentConfig, ModelSpec


def ollama_version(host: str) -> str:
    try:
        return httpx.get(f"{host.rstrip('/')}/api/version", timeout=10).json().get("version", "")
    except Exception:
        return "unknown"


def installed_digest(client, tag: str) -> str:
    """Digest of the locally installed model, as reported by `ollama list`."""
    for m in client.list().models:
        if m.model == tag:
            return m.digest or ""
    return ""


def write_manifest(
    path: Path,
    *,
    spec: ModelSpec,
    cfg: ExperimentConfig,
    host: str,
    digest: str,
    search_backend: str,
    extra: dict | None = None,
) -> dict:
    manifest = {
        "written_at": datetime.now(UTC).isoformat(),
        "facts_eval_version": __version__,
        "git_commit": os.environ.get("GIT_COMMIT", "unknown"),
        "python": platform.python_version(),
        "ollama_version": ollama_version(host),
        "model": asdict(spec),
        "installed_digest": digest,
        "digest_matches_config": (not spec.digest) or spec.digest == digest,
        "search_backend": search_backend,
        "config": asdict(cfg),
        "config_hash": cfg.config_hash(),
        **(extra or {}),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    history = json.loads(path.read_text()) if path.exists() else []
    history.append(manifest)
    path.write_text(json.dumps(history, indent=2, ensure_ascii=False) + "\n")
    return manifest

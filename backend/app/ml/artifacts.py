"""Frozen model artifact loading. Training happens offline (training/);
the live pipeline only ever reads JSON artifacts from ml_artifacts/.

Preference order per model: trained artifact (uncertainty_model.json /
anomaly_model.json) if present, else the shipped physics-motivated prior
(*_prior.json). The prior is honest about what it is — its metadata says
data_source='prior' and every API response carries that provenance."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from ..core.config import ARTIFACT_DIR


def _load(trained: str, prior: str) -> dict:
    for name in (trained, prior):
        path = Path(ARTIFACT_DIR) / name
        if path.exists():
            with open(path, encoding="utf-8") as f:
                art = json.load(f)
            art["_artifact_file"] = name
            return art
    raise FileNotFoundError(
        f"Neither {trained} nor {prior} found in {ARTIFACT_DIR} — "
        "the prior artifact ships with the repo, so this means a broken checkout."
    )


@lru_cache(maxsize=1)
def load_uncertainty_artifact() -> dict:
    return _load("uncertainty_model.json", "uncertainty_prior.json")


@lru_cache(maxsize=1)
def load_anomaly_artifact() -> dict:
    return _load("anomaly_model.json", "anomaly_prior.json")


def reload_artifacts() -> None:
    """Drop caches (e.g. after dropping in freshly trained artifacts)."""
    load_uncertainty_artifact.cache_clear()
    load_anomaly_artifact.cache_clear()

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


PIGAT_ARTIFACT = "pigat_model.json"


@lru_cache(maxsize=1)
def load_pigat_artifact() -> dict | None:
    """The PI-GAT artifact, or None when it has not been trained/dropped in.

    Unlike the two above there is no shipped prior: PI-GAT is opt-in, and
    "absent" is a normal state the dispatcher answers by serving v2."""
    path = Path(ARTIFACT_DIR) / PIGAT_ARTIFACT
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        art = json.load(f)
    art["_artifact_file"] = PIGAT_ARTIFACT
    return art


PIGAT_REPORT = "pigat_report.json"


@lru_cache(maxsize=1)
def load_pigat_report() -> dict | None:
    """The frozen PI-GAT test-benchmark payload (docs/pigat-design.md 6.2),
    or None when no benchmark has been run. Read as-is: these are held-out
    numbers measured once, so the explorer must never recompute them."""
    path = Path(ARTIFACT_DIR) / PIGAT_REPORT
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        rep = json.load(f)
    rep["_report_file"] = PIGAT_REPORT
    return rep


def reload_artifacts() -> None:
    """Drop caches (e.g. after dropping in freshly trained artifacts)."""
    load_uncertainty_artifact.cache_clear()
    load_anomaly_artifact.cache_clear()
    load_pigat_artifact.cache_clear()
    load_pigat_report.cache_clear()
    # The PI-GAT serving caches hold a network and per-day contexts built
    # from the old artifact; drop them too (imported lazily: pigat imports
    # this module).
    from . import pigat
    pigat.clear_caches()

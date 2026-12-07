"""Learned density correction (docs/density.md) and how the planner uses it."""
from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from app.astro import atmosphere
from app.astro.tle import parse_tle
from app.campaign import density as cd
from app.core.config import settings
from app.ml.density_features import FEATURES, feature_rows
from app.ml.density_model import load_density_model

RECORD = Path(__file__).resolve().parents[2] / "data" / "training" / "density_runs" / "test.json"

# FLOCK 4G-15-like sun-synchronous orbit near 475 km (inside the trained altitudes)
SSO_475 = (
    "1 62678U 25009BQ  26207.48166227  .00030000  00000-0  10000-2 0  9990",
    "2 62678  97.4000 300.0000 0005000  90.0000 270.0000 15.30000000 10000",
)
# ISS-like orbit near 416 km (below them)
LOW_416 = (
    "1 25544U 98067A   26207.50000000  .00010000  00000-0  18000-3 0  9990",
    "2 25544  51.6400 200.0000 0005000  90.0000 270.0000 15.50000000 10000",
)

REAL_DAY = {"day": "2026-07-20", "f107": 150.0, "f107_81": 145.0, "ap": 8.0, "data_type": "OBS"}


def _tle(lines):
    return parse_tle(*lines)


@pytest.fixture
def model():
    m = load_density_model()
    if m is None:
        pytest.skip("density_model.json not installed")
    return m


def test_artifact_matches_the_feature_code(model):
    assert model.art["features"] == FEATURES
    assert model.alt_lo < 475 < model.alt_hi
    # the shipped decision came from the read-once test, not from validation alone
    prov = model.art["provenance"]
    assert prov["test_rms_log"]["MLP"] < prov["test_rms_log"]["B1"] < prov["test_rms_log"]["B0"]


def test_trained_record_supports_shipping():
    if not RECORD.exists():
        pytest.skip("training record not present")
    rec = json.loads(RECORD.read_text())
    assert rec["decision"] == "MLP"
    assert rec["differences"]["MLP-B1"]["ci95"][1] < 0          # beats the recalibration, CI clear of 0
    assert abs(rec["coverage_68"]["MLP"]["all"] - 0.683) < 0.03


def test_prediction_is_finite_and_modest(model):
    X = feature_rows([450, 480, 510], [80, 170, 260], [10, 22, 6], [70, 150, 220], [70, 150, 220],
                     [72, 148, 210], [4, 15, 80], [4, 12, 40], [4, 10, 20])
    corr = model.predict(X)
    assert np.all(np.isfinite(corr))
    assert np.all(np.abs(corr) < 1.5)            # a correction, not a different atmosphere


def test_learned_correction_is_used_inside_its_domain(model, monkeypatch):
    monkeypatch.setattr(settings, "density_model", "learned")
    monkeypatch.setattr(cd.spaceweather, "conditions_for", lambda day, conn=None: REAL_DAY)
    d = cd.density(_tle(SSO_475), REAL_DAY)
    assert d["source"] == "learned_correction" and d["reason"] is None
    assert d["rho"] == pytest.approx(d["rho_app"] * math.exp(d["log_correction"]))
    assert d["sigma_frac"] == pytest.approx(model.sigma(REAL_DAY["ap"], "learned"))
    assert d["sigma_frac"] < model.sigma(REAL_DAY["ap"], "app")


def test_outside_the_trained_altitudes_the_app_model_stays(model):
    d = cd.density(_tle(LOW_416), REAL_DAY)
    assert d["source"] == "atmosphere_model" and "outside" in d["reason"]
    assert d["sigma_frac"] is None
    # and the budget keeps the old, assumed term there
    assert cd.uncertainty_factor(_tle(LOW_416), REAL_DAY, 0.0) == pytest.approx(
        atmosphere.density_uncertainty_factor(d["alt_km"], 0.0))


def test_default_weather_falls_back_but_keeps_the_measured_error(model):
    default = {"day": None, "f107": 140.0, "f107_81": 140.0, "ap": 9.0, "data_type": "DEFAULT"}
    d = cd.density(_tle(SSO_475), default)
    assert d["source"] == "atmosphere_model" and "space weather" in d["reason"]
    assert d["sigma_frac"] == pytest.approx(model.sigma(9.0, "app"))


def test_setting_app_keeps_the_app_density(model, monkeypatch):
    monkeypatch.setattr(settings, "density_model", "app")
    d = cd.density(_tle(SSO_475), REAL_DAY)
    assert d["source"] == "atmosphere_model" and d["rho"] == d["rho_app"]


def test_forecast_lead_still_widens_the_budget(model, monkeypatch):
    monkeypatch.setattr(cd.spaceweather, "conditions_for", lambda day, conn=None: REAL_DAY)
    t = _tle(SSO_475)
    assert cd.uncertainty_factor(t, REAL_DAY, 5.0) > cd.uncertainty_factor(t, REAL_DAY, 0.0)


def test_lst_of_the_node_is_ut_plus_its_longitude():
    t = _tle(SSO_475)
    when = datetime(2026, 7, 20, 12, tzinfo=timezone.utc)
    lst = cd.lst_ascending_node_h(t, when)
    assert 0.0 <= lst < 24.0
    # RAAN is held at epoch, so a day later only the sun's daily motion (~4 min) moves it
    later = cd.lst_ascending_node_h(t, datetime(2026, 7, 21, 12, tzinfo=timezone.utc))
    assert abs(((later - lst) + 12) % 24 - 12) < 0.1

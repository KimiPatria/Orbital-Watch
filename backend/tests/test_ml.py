from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
import pytest

from app.ml.anomaly import ManeuverDetector
from app.ml.features import UNCERTAINTY_FEATURES
from app.ml.uncertainty import UncertaintyModel


def _fake_tle(epoch, mean_motion=15.5, ecc=0.0007, incl=51.64, raan=211.2,
              argp=17.7, perigee=420.0, sma=6798.0, bstar=4e-5):
    """anomaly_pair_features only touches attributes, so a namespace works."""
    return SimpleNamespace(
        epoch=epoch, mean_motion_rev_day=mean_motion, ecc=ecc, incl_deg=incl,
        raan_deg=raan, argp_deg=argp, perigee_alt_km=perigee, sma_km=sma,
        bstar=bstar,
    )


def test_uncertainty_model_loads_and_grows_with_age():
    m = UncertaintyModel()
    assert m.provenance["data_source"] in ("prior", "tle_history")
    s0 = m.sigma_rsw_km(0.0, 420.0, 0.0007, 4e-5)
    s5 = m.sigma_rsw_km(5.0, 420.0, 0.0007, 4e-5)
    assert s0.shape == (3,)
    assert np.all(s5 >= s0)          # error never shrinks with staleness
    assert np.all(s0 > 0)
    # along-track (S) should dominate at age — the physics sanity check
    assert s5[1] >= s5[0]


def test_uncertainty_clamped_to_caps():
    m = UncertaintyModel()
    s = m.sigma_rsw_km(500.0, 200.0, 0.01, 1e-2)  # absurd staleness + drag
    assert np.all(s <= m.cap + 1e-9)


def test_anomaly_detector_quiet_series_not_flagged():
    det = ManeuverDetector()
    t0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
    # Smooth decay: mean motion creeping up a little each day, RAAN
    # following its natural J2 drift (which the features subtract out)
    tles = [
        _fake_tle(t0 + timedelta(days=i), mean_motion=15.5 + i * 1e-5,
                  raan=211.2 - i * 4.95)
        for i in range(10)
    ]
    results = det.scan_series(tles)
    assert results
    assert not any(r["flag"] for r in results)


def test_anomaly_detector_flags_injected_burn():
    det = ManeuverDetector()
    t0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
    tles = [_fake_tle(t0 + timedelta(days=i), mean_motion=15.5 + i * 1e-5,
                      raan=211.2 - i * 4.95)
            for i in range(6)]
    # Big in-plane jump: a raise/deorbit-scale mean-motion change in one day
    tles.append(_fake_tle(t0 + timedelta(days=6), mean_motion=15.62,
                          raan=211.2 - 6 * 4.95))
    results = det.scan_series(tles)
    assert results[-1]["flag"]
    assert results[-1]["kind"] == "maneuver"
    assert not any(r["flag"] for r in results[:-1])


# --------------------------------------------------------------------------
# v2: calibrated quantiles, and the guarantee that the shipped artifact still
# meets the coverage it claims. These are the tests that would have caught the
# v1 defect: 2-sigma coverage of 0.77 against a 0.954 target, sitting unnoticed
# inside the artifact's own metrics block.
# --------------------------------------------------------------------------

V1_ARTIFACT = {
    "kind": "uncertainty_growth",
    "version": 1,
    "data_source": "prior",
    "features": UNCERTAINTY_FEATURES,
    "coef": {"R": [1.0, 0.0, 0.0, 0.0, -3.0],
             "S": [2.0, 0.0, 0.0, 0.0, -1.0],
             "W": [1.5, 0.0, 0.0, 0.0, -3.0]},
    "sigma_floor_km": [0.02, 0.02, 0.02],
    "sigma_cap_km": [100.0, 2000.0, 100.0],
    "_artifact_file": "test_v1.json",
}


def test_v1_artifact_still_loads_and_reports_no_calibration():
    """The shipped physics prior is a v1. It must keep working, and must not
    claim a coverage guarantee it never measured."""
    m = UncertaintyModel(dict(V1_ARTIFACT))
    assert m.version == 1
    assert m.calibration == "none"
    assert m.provenance["calibration"] == "none"
    s = m.sigma_rsw_km(2.0, 500.0, 0.001, 5e-5)
    assert s.shape == (3,) and np.all(s > 0)
    # and it cannot pretend to a band it has no basis for
    band = m.sigma_band_rsw_km(2.0, 500.0, 0.001, 5e-5)
    assert band["spread"] is False
    assert np.allclose(band["lo"], band["hi"])


def test_v2_quantiles_increase_with_level_and_with_age():
    m = UncertaintyModel()
    if m.version < 2:
        pytest.skip("shipped artifact is not v2")
    prev = None
    for level in sorted(m.levels):
        q = m.quantile_rsw_km(level, 2.0, 500.0, 0.001, 5e-5)
        assert np.all(q > 0)
        if prev is not None:
            assert np.all(q >= prev - 1e-9), "a higher level must not be a tighter bound"
        prev = q
    young = m.quantile_rsw_km(0.954, 0.5, 500.0, 0.001, 5e-5)
    old = m.quantile_rsw_km(0.954, 6.0, 500.0, 0.001, 5e-5)
    assert np.all(old >= young)


def test_v2_refuses_an_uncalibrated_level():
    """Interpolating between trained levels would report a guarantee that was
    never measured, so it raises instead."""
    m = UncertaintyModel()
    if m.version < 2:
        pytest.skip("shipped artifact is not v2")
    with pytest.raises(ValueError, match="never measured|not trained"):
        m.quantile_rsw_km(0.80, 1.0, 500.0, 0.001, 5e-5)


def test_sigma_is_the_calibrated_anchor_quantile():
    """sigma is defined as the equivalent Gaussian matched in the body of the
    error distribution, not an arbitrary rescaling."""
    m = UncertaintyModel()
    if m.version < 2:
        pytest.skip("shipped artifact is not v2")
    q = m.quantile_rsw_km(m.anchor_level, 3.0, 500.0, 0.001, 5e-5)
    s = m.sigma_rsw_km(3.0, 500.0, 0.001, 5e-5)
    assert np.allclose(s, np.clip(q / m.anchor_z, m.floor, m.cap))


def test_shipped_artifact_meets_the_coverage_it_advertises():
    """Regression guard on model quality itself.

    The v1 model shipped with 2-sigma holdout coverage of 0.77-0.84 against a
    0.954 target, recorded in its own metrics and checked by nothing. This
    fails CI if a retrain regresses that.
    """
    m = UncertaintyModel()
    if m.version < 2:
        pytest.skip("shipped artifact is not v2")
    metrics = m.art["metrics"]
    for comp in ("R", "S", "W"):
        for level, floor in (("0.954", 0.93), ("0.997", 0.98)):
            got = metrics[comp][level]["coverage"]
            assert got >= floor, f"{comp} at {level}: coverage {got} below {floor}"


def test_shipped_artifact_beats_the_v1_baseline_it_records():
    """The artifact carries the old estimator's score on the same holdout, so
    the improvement is a measurement rather than a claim."""
    m = UncertaintyModel()
    if m.version < 2:
        pytest.skip("shipped artifact is not v2")
    for comp in ("R", "S", "W"):
        new = m.art["metrics"][comp]["0.954"]["pinball"]
        old = m.art["baseline_metrics"][comp]["0.954"]["pinball"]
        assert new < old, f"{comp}: pinball {new} did not beat v1's {old}"


def test_anomaly_v2_uses_the_joint_score_and_v1_falls_back():
    """The threshold ships with the statistics it was calibrated against, so a
    v1 artifact must keep its max-z score rather than silently getting a
    threshold applied to a different quantity."""
    det = ManeuverDetector()
    assert det.scoring in ("max_z", "mahalanobis")
    v1 = dict(det.art)
    v1["regimes"] = [{k: v for k, v in r.items() if k != "corr"} for r in v1["regimes"]]
    v1["version"] = 1
    assert ManeuverDetector(v1).scoring == "max_z"

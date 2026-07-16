from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np

from app.ml.anomaly import ManeuverDetector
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

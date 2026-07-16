from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from app.astro.frames import ecef_to_geodetic, gmst_rad, rsw_matrix, teme_to_ecef
from app.astro.propagate import ground_track, propagate_one, time_grid
from app.astro.tle import R_EARTH, datetime_to_jd, jd_to_datetime, parse_tle

from conftest import ISS_TLE


def test_parse_tle_derived_elements():
    tle = parse_tle(*ISS_TLE, name="ISS (ZARYA)")
    assert tle.norad_id == 25544
    assert tle.name == "ISS (ZARYA)"
    assert 51.0 < tle.incl_deg < 52.0
    assert 15.0 < tle.mean_motion_rev_day < 16.0
    # ISS altitude band
    assert 380 < tle.perigee_alt_km < 460
    assert 380 < tle.apogee_alt_km < 460
    assert tle.epoch.year == 2019 and tle.epoch.month == 12


def test_jd_round_trip():
    dt = datetime(2026, 7, 16, 12, 34, 56, tzinfo=timezone.utc)
    jd, fr = datetime_to_jd(dt)
    back = jd_to_datetime(jd, fr)
    assert abs((back - dt).total_seconds()) < 1e-3


def test_propagation_stays_in_leo():
    tle = parse_tle(*ISS_TLE)
    jd, fr, dts = time_grid(tle.epoch, 3 * 3600.0, 60.0)
    e, r, v = propagate_one(tle.satrec, jd, fr)
    assert (e == 0).all()
    radii = np.linalg.norm(r, axis=1)
    assert np.all(radii > R_EARTH + 300)
    assert np.all(radii < R_EARTH + 500)
    speeds = np.linalg.norm(v, axis=1)
    assert np.all((speeds > 7.4) & (speeds < 7.9))


def test_rsw_matrix_orthonormal():
    tle = parse_tle(*ISS_TLE)
    jd, fr = datetime_to_jd(tle.epoch)
    _, r, v = tle.satrec.sgp4(jd, fr)
    m = rsw_matrix(np.array(r), np.array(v))
    assert np.allclose(m.T @ m, np.eye(3), atol=1e-12)
    assert np.isclose(np.linalg.det(m), 1.0)


def test_geodetic_sane():
    tle = parse_tle(*ISS_TLE)
    jd, fr = datetime_to_jd(tle.epoch)
    _, r, _ = tle.satrec.sgp4(jd, fr)
    lat, lon, alt = ecef_to_geodetic(teme_to_ecef(np.array(r), tle.epoch))
    assert -52 <= lat <= 52          # bounded by inclination
    assert -180 <= lon <= 180
    assert 380 < alt < 460


def test_gmst_advances_with_time():
    t0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
    g0 = gmst_rad(t0)
    g6 = gmst_rad(t0 + timedelta(hours=6))
    # 6 sidereal-ish hours ~ pi/2 advance
    delta = (g6 - g0) % (2 * np.pi)
    assert delta == pytest.approx(np.pi / 2, rel=0.02)


def test_ground_track_shape():
    tle = parse_tle(*ISS_TLE)
    track = ground_track(tle.satrec, tle.epoch, minutes=95, step_s=60)
    assert len(track) >= 90
    lons = [p["lon"] for p in track]
    assert max(lons) - min(lons) > 90  # one orbit sweeps a wide lon range

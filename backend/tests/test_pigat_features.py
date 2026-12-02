"""PI-GAT feature and graph-construction tests (numpy only; never imports torch).

The causality tests run the real `pigat_features` pipeline over a small
synthetic SQLite archive (built per test in the tmp DB from conftest), because
the leakage rules are properties of the whole construction, not of one
function: a context node must never carry a TLE from on/after the snapshot,
weather must come from the day before, and queries must never feed anything.
"""
import math
import sys
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pytest
from sgp4 import exporter
from sgp4.api import WGS72, Satrec

from app.astro import atmosphere
from app.astro.tle import MU_EARTH, R_EARTH, datetime_to_jd, parse_tle
from app.core.db import get_conn, tx
from app.ml import pigat_features as pf
from app.ml.anomaly import ManeuverDetector

BASE = datetime(2026, 3, 1, tzinfo=timezone.utc)


# ----------------------------------------------------------- contract ---

def test_feature_lists_match_the_design_contract():
    assert pf.NODE_FEATURES == [
        "perigee_alt_norm", "apo_minus_peri_log", "ecc_log", "cos_inc", "sin_inc",
        "bstar_norm", "bstar_sign", "mean_motion_norm", "ndot_slog", "staleness_log",
        "type_pay", "type_deb", "type_rb", "type_unk", "has_prev", "dn_rev_day2_slog",
        "de_per_day_slog", "dinc_deg_day_slog", "draan_resid_slog", "dargp_resid_slog",
        "prev_dt_log", "maneuver_last_log", "drag_accel_log", "drag_accel_valid",
        "f107_norm", "f107_trail81_norm", "ap_log", "dap_log", "rho_ratio_log",
    ]
    assert pf.EDGE_FEATURES == [
        "dperigee", "dapogee", "dinc", "sin_draan", "cos_draan", "dmean_motion",
        "is_shell", "is_conj", "conj_dr_r", "conj_dr_s", "conj_dr_w", "conj_dv_r",
        "conj_dv_s", "conj_dv_w", "conj_tca_frac", "conj_vrel", "src_staleness_log",
    ]
    assert pf.QUERY_PHYSICS == [
        "n_rad_day", "sma_km", "inc_rad", "ecc", "h_mean_km", "a_drag_kmday2",
        "drag_valid", "T_now_K", "T_fit_K", "regime",
    ]
    assert (len(pf.NODE_FEATURES), len(pf.EDGE_FEATURES), len(pf.QUERY_PHYSICS)) == (29, 17, 10)


def test_module_stays_numpy_only():
    assert "torch" not in sys.modules


# ---------------------------------------------------- synthetic archive ---

def _n_rev_day(alt_km: float) -> float:
    a = R_EARTH + alt_km
    return math.sqrt(MU_EARTH / a**3) * 86400.0 / (2 * math.pi)


def _tle_lines(norad, epoch, alt_km, inc, raan, ecc=0.0008, argp=30.0, ma=0.0, bstar=3e-4):
    jd, fr = datetime_to_jd(epoch)
    s = Satrec()
    s.sgp4init(WGS72, "i", norad, (jd + fr) - 2433281.5, bstar, 0.0, 0.0, ecc,
               math.radians(argp), math.radians(inc), math.radians(ma % 360.0),
               _n_rev_day(alt_km) * 2 * math.pi / 1440.0, math.radians(raan % 360.0))
    return exporter.export_tle(s)


def _build_archive(rng):
    """~30 objects in three shells, irregular update cadence, one object that
    goes stale, plus space weather with poisoned forecast/centred columns."""
    shells = [(550.0, 53.0), (560.0, 97.6), (800.0, 98.5)]
    types = ["PAY", "DEB", "R/B", "UNK"]
    now = datetime.now(timezone.utc).isoformat()
    tle_rows, obj_rows = [], []
    norad = 90000
    for alt, inc in shells:
        for k in range(10):
            norad += 1
            obj_rows.append((norad, types[k % 4]))
            alt_k = alt + rng.uniform(-15, 15)
            inc_k = inc + rng.uniform(-1, 1)
            raan0 = rng.uniform(0, 360)
            days = range(0, 3) if k == 9 else range(0, 15)  # k == 9 goes stale
            for d in days:
                for _ in range(rng.integers(1, 3)):
                    ep = BASE + timedelta(days=d, hours=float(rng.uniform(0, 23.9)))
                    l1, l2 = _tle_lines(norad, ep, alt_k - 0.01 * d, inc_k,
                                        raan0 - 5.0 * d, ma=rng.uniform(0, 360))
                    t = parse_tle(l1, l2)
                    tle_rows.append((norad, t.epoch.isoformat(), l1, l2, "test", now))
    sw_rows = []
    for d in range(-120, 21):
        day = (BASE + timedelta(days=d)).date().isoformat()
        f107 = 120.0 + 20.0 * math.sin(d / 9.0)
        # f107_c81 deliberately absurd: the centred mean must never be read
        sw_rows.append((day, f107, f107, 999.0, 5.0 + (d % 7), 20.0, "OBS", now))
    for d in range(21, 40):  # forecast rows with absurd values: never read
        day = (BASE + timedelta(days=d)).date().isoformat()
        sw_rows.append((day, 500.0, 500.0, 500.0, 300.0, 90.0, "PRD", now))
    with tx() as c:
        c.executemany("INSERT INTO objects (norad_id, object_type) VALUES (?, ?)", obj_rows)
        c.executemany("INSERT OR IGNORE INTO tle_history (norad_id, epoch, line1, line2,"
                      " source, fetched_at) VALUES (?,?,?,?,?,?)", tle_rows)
        c.executemany("INSERT INTO space_weather (day, f107_obs, f107_adj, f107_c81,"
                      " ap_avg, kp_sum, data_type, fetched_at) VALUES (?,?,?,?,?,?,?,?)",
                      sw_rows)


def _load_table(conn):
    det = ManeuverDetector()
    drag = pf.DragCache()
    types = {r["norad_id"]: r["object_type"] for r in conn.execute("SELECT * FROM objects")}
    recs = []
    for (norad,) in conn.execute("SELECT DISTINCT norad_id FROM tle_history ORDER BY 1"):
        tles = [parse_tle(r["line1"], r["line2"]) for r in conn.execute(
            "SELECT line1, line2 FROM tle_history WHERE norad_id=? ORDER BY epoch", (norad,))]
        for k, t in enumerate(tles):
            recs.append(pf.tle_record(t, tles[k - 1] if k else None, types.get(norad), det, drag))
    return pf.NodeTable.from_records(recs)


@pytest.fixture
def archive():
    _build_archive(np.random.default_rng(3))
    conn = get_conn()
    return _load_table(conn), pf.SpaceWeatherHistory.from_db(conn)


def _snapshot_days(table):
    return sorted(set(np.floor(table.epoch_day).astype(int).tolist()))[1:]


# ---------------------------------------------------------- causality ---

def test_context_is_causal_and_queries_never_feed(archive):
    table, sw = archive
    checked = 0
    for T in _snapshot_days(table):
        w = sw.terms(pf.weather_day(T))
        assert w.day < T and not w.defaulted
        ctx = pf.build_context(table, float(T), w)
        assert len(ctx.nodes) > 0
        # every context state strictly before T, and not too stale
        assert np.all(ctx.nodes.epoch_day < T)
        assert np.all(T - ctx.nodes.epoch_day <= pf.CONTEXT_MAX_STALENESS_DAYS)
        assert len(np.unique(ctx.nodes.norad)) == len(ctx.nodes)
        # ... and it is each object's latest such TLE
        for n, ep in zip(ctx.nodes.norad, ctx.nodes.epoch_day):
            cand = table.epoch_day[(table.norad == n) & (table.epoch_day < T)]
            assert ep == cand.max()
        s, d = ctx.edge_index
        assert np.all(s != d)
        assert np.all(ctx.nodes.norad[s] != ctx.nodes.norad[d])

        qmask = (table.epoch_day >= T) & (table.epoch_day < T + 1)
        q = table.take(np.flatnonzero(qmask))
        qx, qei, qea = pf.link_queries(ctx, q)
        # sources index the context array (whose epochs are < T <= every
        # query epoch), so no query can be a source: no query->query edges
        assert qei.shape[0] == 2
        assert np.all((qei[0] >= 0) & (qei[0] < len(ctx.nodes)))
        assert np.all((qei[1] >= 0) & (qei[1] < len(q)))
        assert np.all(ctx.nodes.epoch_day[qei[0]] < q.epoch_day[qei[1]])
        assert np.all(ctx.nodes.norad[qei[0]] != q.norad[qei[1]])
        for arr in (ctx.x, ctx.edge_attr, qx, qea, pf.query_physics(q, w)):
            assert np.all(np.isfinite(arr))
        assert qx.shape[1] == len(pf.NODE_FEATURES)
        assert qea.shape[1] == len(pf.EDGE_FEATURES)
        assert np.all(qx[:, pf.NODE_FEATURES.index("staleness_log")] == 0)
        checked += 1
    assert checked >= 10


def test_context_is_invariant_to_the_future(archive):
    """Deleting every TLE on/after T must not change the context at T."""
    table, sw = archive
    T = _snapshot_days(table)[7]
    w = sw.terms(pf.weather_day(T))
    full = pf.build_context(table, float(T), w)
    past = pf.build_context(table.take(np.flatnonzero(table.epoch_day < T)), float(T), w)
    np.testing.assert_array_equal(full.x, past.x)
    np.testing.assert_array_equal(full.edge_index, past.edge_index)
    np.testing.assert_array_equal(full.edge_attr, past.edge_attr)


def test_stale_objects_drop_out_of_the_context(archive):
    table, sw = archive
    T = _snapshot_days(table)[-1]
    ctx = pf.build_context(table, float(T), sw.terms(pf.weather_day(T)))
    last_epoch = {n: table.epoch_day[table.norad == n].max() for n in np.unique(table.norad)}
    stale = [n for n, e in last_epoch.items() if T - e > pf.CONTEXT_MAX_STALENESS_DAYS]
    assert stale, "fixture should contain an object that stopped updating"
    assert not set(stale) & set(ctx.nodes.norad.tolist())


def test_build_context_refuses_same_day_weather(archive):
    table, sw = archive
    T = _snapshot_days(table)[3]
    with pytest.raises(ValueError):
        pf.build_context(table, float(T), sw.terms(T))


# ------------------------------------------------------- space weather ---

def test_space_weather_observed_trailing_only():
    _build_archive(np.random.default_rng(5))
    sw = pf.SpaceWeatherHistory.from_db(get_conn())
    epoch0 = date(1970, 1, 1)
    D = ((BASE + timedelta(days=10)).date() - epoch0).days
    w = sw.terms(D)
    expect = np.mean([120.0 + 20.0 * math.sin(d / 9.0)
                      for d in range(10 - 80, 11)])
    assert w.f107_trail81 == pytest.approx(expect)   # trailing, not the (999) c81 column
    assert w.trail_days == 81
    assert w.ap_prior == pytest.approx(np.mean([5.0 + (d % 7) for d in (7, 8, 9)]))
    # forecast rows (PRD) are never loaded
    D_prd = ((BASE + timedelta(days=25)).date() - epoch0).days
    assert D_prd not in sw.rows
    wd = sw.terms(D_prd)
    assert wd.defaulted
    assert wd.f107 == atmosphere.REFERENCE_F107 and wd.ap == atmosphere.REFERENCE_AP
    np.testing.assert_allclose(wd.density_ratio(np.array([400.0, 36000.0])), 1.0)
    # extreme altitudes stay finite (GEO would underflow the profile)
    assert np.all(np.isfinite(np.log(w.density_ratio(np.array([150.0, 800.0, 35786.0])))))


def test_weather_day_is_the_day_before():
    t = pf.epoch_day(datetime(2026, 7, 16, 13, 30, tzinfo=timezone.utc))
    assert pf.day_to_date(pf.floor_day(t)) == date(2026, 7, 16)
    assert pf.day_to_date(pf.weather_day(t)) == date(2026, 7, 15)


# ------------------------------------------------------------- physics ---

def test_query_physics_units(archive):
    table, sw = archive
    q = table.take(np.flatnonzero(table.drag_valid)[:5])
    w = sw.terms(pf.weather_day(float(np.floor(q.epoch_day.max())) + 1))
    p = pf.query_physics(q, w)
    col = pf.QUERY_PHYSICS.index
    np.testing.assert_allclose(p[:, col("a_drag_kmday2")], q.drag_accel * 1e-3 * 86400.0**2)
    np.testing.assert_allclose(p[:, col("n_rad_day")], q.n_rev_day * 2 * math.pi)
    assert np.all(p[:, col("drag_valid")] == 1.0)
    assert p[0, col("T_now_K")] == pytest.approx(
        atmosphere._exospheric_temperature(w.f107, w.f107_trail81, w.ap))


# --------------------------------------------------------------- kNN ---

def _random_nodes(rng, n, offset=0):
    peri = np.concatenate([rng.normal(550, 12, n // 2), rng.uniform(300, 1200, n - n // 2)])
    apo = peri + rng.exponential(15, n)
    arrays = {name: np.zeros(n) for name in pf.NodeTable.FIELDS}
    arrays.update(
        norad=np.arange(n) + offset, perigee=peri, apogee=apo,
        inc_deg=np.where(rng.random(n) < 0.5, 53.0, 97.5) + rng.normal(0, 2, n),
        type_code=np.zeros(n, np.int64), has_prev=np.zeros(n, bool),
        drag_valid=np.zeros(n, bool), rates=np.zeros((n, 5)),
    )
    return pf.NodeTable(**arrays)


def _brute_knn(src, dst, k):
    out = {}
    for i in range(len(dst)):
        dp = src.perigee - dst.perigee[i]
        di = src.inc_deg - dst.inc_deg[i]
        ok = (np.abs(dp) <= 30) & (np.abs(di) <= 5) & (src.norad != dst.norad[i])
        idx = np.flatnonzero(ok)
        da = src.apogee[idx] - dst.apogee[i]
        d = np.sqrt((dp[idx] / 30) ** 2 + (da / 30) ** 2 + (di[idx] / 5) ** 2)
        out[i] = set(idx[np.argsort(d, kind="stable")[:k]].tolist())
    return out


def test_shell_knn_matches_brute_force():
    rng = np.random.default_rng(11)
    src = _random_nodes(rng, 600)
    dst = _random_nodes(rng, 200, offset=10_000)
    dst.norad[:20] = src.norad[:20]      # some targets share an object with a source
    s, d = pf.shell_knn(src, dst)
    got = {i: set(s[d == i].tolist()) for i in range(len(dst))}
    want = _brute_knn(src, dst, pf.SHELL_K)
    for i in range(len(dst)):
        assert got.get(i, set()) == want[i], i
    assert np.all(src.norad[s] != dst.norad[d])
    assert np.bincount(d, minlength=len(dst)).max() <= pf.SHELL_K


def test_shell_knn_self_mode_has_no_self_edges():
    rng = np.random.default_rng(12)
    nodes = _random_nodes(rng, 400)
    s, d = pf.shell_knn(nodes, nodes)
    assert np.all(s != d)
    want = _brute_knn(nodes, nodes, pf.SHELL_K)
    for i in range(len(nodes)):
        assert set(s[d == i].tolist()) == want[i]


def test_edge_features_shell_vs_conj_fields():
    rng = np.random.default_rng(13)
    nodes = _random_nodes(rng, 50)
    s, d = pf.shell_knn(nodes, nodes)
    ea = pf.edge_features(nodes, s, nodes, d, 0.0)
    col = pf.EDGE_FEATURES.index
    assert np.all(ea[:, col("is_shell")] == 1) and np.all(ea[:, col("is_conj")] == 0)
    conj_cols = [c for c in pf.EDGE_FEATURES if c.startswith("conj_")]
    assert np.all(ea[:, [col(c) for c in conj_cols]] == 0)
    assert np.all(np.abs(ea[:, col("dperigee")]) <= 1.0 + 1e-6)
    e = len(s)
    conj = {"dr_rsw": np.ones((e, 3)) * 10, "dv_rsw": np.ones((e, 3)),
            "tca_day": np.full(e, 1.0), "horizon_days": 2.0}
    ec = pf.edge_features(nodes, s, nodes, d, 0.0, conj)
    assert np.all(ec[:, col("is_conj")] == 1) and np.all(ec[:, col("is_shell")] == 0)
    np.testing.assert_allclose(ec[:, col("conj_tca_frac")], 0.5)
    np.testing.assert_allclose(ec[:, col("conj_vrel")], math.sqrt(3) / 15, rtol=1e-6)


def test_band_sieve_matches_screening_rule():
    qp, qa = np.array([500.0]), np.array([520.0])
    cp = np.array([560.0, 571.0, 400.0, 440.0, 449.0])
    ca = np.array([600.0, 600.0, 460.0, 449.0, 449.5])
    m = pf.band_sieve(qp, qa, cp, ca, pad_km=50.0)
    assert m[0].tolist() == [True, False, True, False, False]


# ------------------------------------------- audit: weather and serving ---

def test_interpolated_day_is_never_day_d():
    """An INT row interpolates towards D + 1 (measured after T = D + 1), so it
    may sit inside a later trailing window but never serve as D itself."""
    rows = {d: (100.0 + d % 5, 6.0) for d in range(0, 120)}
    sw = pf.SpaceWeatherHistory(rows, interpolated=[100])
    strict = sw.terms(100)
    assert strict.defaulted                          # strict rule: unusable
    carried = sw.terms(100, max_carry_days=pf.WEATHER_MAX_CARRY_DAYS)
    assert not carried.defaulted and carried.day == 99 and carried.carried_days == 1
    assert carried.f107 == rows[99][0]
    # day 101: the INT day is in the past and counts inside the windows
    w = sw.terms(101)
    assert not w.defaulted and w.carried_days == 0 and w.trail_days == 81
    assert w.f107_trail81 == pytest.approx(np.mean([rows[d][0] for d in range(21, 102)]))


def test_weather_carry_forward_is_bounded_and_causal():
    rows = {d: (120.0, 5.0) for d in range(0, 90)}
    sw = pf.SpaceWeatherHistory(rows)
    w = sw.terms(91, max_carry_days=3)               # 90, 91 missing -> 89
    assert (w.day, w.carried_days, w.defaulted) == (89, 2, False)
    assert sw.terms(94, max_carry_days=3).defaulted  # 91..93 empty -> reference
    # the snapshot check still holds for a carried day
    assert w.day < pf.floor_day(92.0)


def test_from_db_marks_interpolated_rows():
    _build_archive(np.random.default_rng(5))
    day = (BASE + timedelta(days=5)).date().isoformat()
    with tx() as c:
        c.execute("UPDATE space_weather SET data_type='INT' WHERE day=?", (day,))
    sw = pf.SpaceWeatherHistory.from_db(get_conn())
    D = (date.fromisoformat(day) - date(1970, 1, 1)).days
    assert D in sw.rows and D in sw.interpolated
    assert sw.terms(D).defaulted
    assert pf.snapshot_weather(get_conn(), float(D + 1)).carried_days == 1


def test_db_loaders_reproduce_the_whole_archive_build(archive):
    """Serving path (catalog_nodes / query_nodes straight from the DB, which
    read only epochs < T) == the builder's whole-archive table, including when
    tle_current duplicates history rows."""
    table, sw = archive
    conn = get_conn()
    with tx() as c:   # tle_current = each object's latest TLE, duplicating history
        c.execute("INSERT INTO tle_current (norad_id, name, epoch, line1, line2)"
                  " SELECT h.norad_id, '', h.epoch, h.line1, h.line2 FROM tle_history h"
                  " WHERE h.epoch = (SELECT MAX(epoch) FROM tle_history WHERE norad_id=h.norad_id)")
    det = ManeuverDetector()
    for T in _snapshot_days(table)[::3]:
        w = pf.snapshot_weather(conn, float(T), history=sw)
        full = pf.build_context(table, float(T), w)
        nodes, tles = pf.catalog_nodes(conn, float(T), det)
        assert [pf.epoch_day(t.epoch) for t in tles] == nodes.epoch_day.tolist()
        db = pf.build_context(nodes, float(T), w)
        np.testing.assert_array_equal(full.nodes.norad, db.nodes.norad)
        np.testing.assert_array_equal(full.x, db.x)
        np.testing.assert_array_equal(full.edge_index, db.edge_index)
        np.testing.assert_array_equal(full.edge_attr, db.edge_attr)
        qmask = (table.epoch_day >= T) & (table.epoch_day < T + 1)
        qt = [parse_tle(r["line1"], r["line2"]) for r in conn.execute(
            "SELECT line1, line2 FROM tle_history WHERE epoch >= ? AND epoch < ?"
            " ORDER BY norad_id, epoch", (pf._iso(T), pf._iso(T + 1)))]
        assert all(pf.snapshot_day(pf.epoch_day(t.epoch)) == T for t in qt)
        a = pf.link_queries(full, table.take(np.flatnonzero(qmask)))
        b = pf.link_queries(db, pf.query_nodes(conn, qt, det))
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x, y)

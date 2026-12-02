"""PI-GAT node/edge features and causal catalog-graph construction.

This module is the train/serve parity guarantee for the graph uncertainty
model, the same rule `features.py` follows for v2: the offline dataset builder
(training/build_graph_dataset.py) and the backend's numpy forward pass
(app/ml/pigat.py) both build their graphs by calling the functions here, so a
feature cannot mean one thing at training time and another in production. It
is numpy only -- importing it must never pull in torch.

What a graph is (docs/pigat-design.md sections 1.3 and 2)
---------------------------------------------------------
A snapshot is taken at `T`, 00:00 UTC of a day. **Context** nodes are, for
every object, its latest TLE with epoch strictly before `T` and at most
`CONTEXT_MAX_STALENESS_DAYS` old; their features use only TLEs before `T`.
**Query** nodes are the TLEs whose position error is being predicted (in
training, the older TLE of a labelled pair, epoch `t0` in `[T, T + 1 d)`).
Edges run context -> context and context -> query only. A query never feeds
anything, because its TLE can postdate `T`, and a query never links to its own
object -- that object's earlier TLE sitting in the context would otherwise be a
near-copy of the query, which is not information about the *environment*.

Shell edges join orbits that share an atmosphere: perigee within
`SHELL_DPERIGEE_KM`, inclination within `SHELL_DINC_DEG`, then the `SHELL_K`
nearest under a scaled (perigee, apogee, inclination) distance. All object
types are eligible sources -- type is a node feature, so attention can learn
that debris, which cannot maneuver, is a clean probe of the density the target
is flying through. Found with sort-by-perigee windows, never an N x N matrix
(the full catalog is ~18k nodes).

Space weather is read at `D = floor_day(T) - 1`: the last full day whose
*observed* F10.7/Ap a forecaster at `T` could actually have. The DB's
`f107_c81` column is a *centred* 81-day mean -- it contains ~40 days of the
future -- so it is never read; the 81-day mean here is trailing.

An interpolated (INT) row is never used as day `D`: CelesTrak fills a
missing F10.7 day with the mean of its neighbours, so it contains the flux of
`D + 1`, measured after `T` (`SpaceWeatherHistory`).

Missing space weather: if day `D` has no usable row, the latest observed day
in `D - 3 .. D - 1` is used (`WeatherTerms.carried_days`). At serving time
this is the normal case -- the cached CelesTrak file usually ends one or two
days before yesterday -- and the training builder applies the identical rule
(`snapshot_weather`; it fires once in the archive, for the INT day). With
nothing in that window, the atmosphere reference conditions (F10.7 = 140,
Ap = 9) make every weather feature neutral and `rho_ratio_log` exactly 0, and
`WeatherTerms.defaulted` is set so the caller can say so in provenance. Both
flags are deliberately *not* network inputs (they are not in the contract's
feature list); the reference fallback exists for replay epochs (2009), a stale
cache and an empty DB.

Serving builds the same graphs from the database with `catalog_nodes`,
`query_nodes` and `snapshot_weather` (numpy + sqlite only, no training code),
using T = `snapshot_day(query epoch)` exactly as training does; on the real
archive this reproduces the stored training snapshots bit for bit.

Every transform is fixed (no fitted scalers): the artifact needs no scaler and
parity is by code. The scales below are physical yardsticks picked from the
domain (e.g. the anomaly detector's per-regime MAD orders of magnitude), not
statistics fitted to the training set. Every output is checked finite.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta, timezone

import numpy as np

from ..astro import atmosphere
from ..astro.drag import measure_sgp4_drag_accel
from ..astro.frames import rsw_matrix
from ..astro.tle import ParsedTLE, parse_tle
from .features import (
    ANOMALY_FEATURES,
    UNCERTAINTY_REGIMES,
    _j2_rates_deg_day,
    anomaly_pair_features,
    uncertainty_regime,
)

# ------------------------------------------------------------ contract ---

NODE_FEATURES = [
    "perigee_alt_norm",
    "apo_minus_peri_log",
    "ecc_log",
    "cos_inc",
    "sin_inc",
    "bstar_norm",
    "bstar_sign",
    "mean_motion_norm",
    "ndot_slog",
    "staleness_log",
    "type_pay",
    "type_deb",
    "type_rb",
    "type_unk",
    "has_prev",
    "dn_rev_day2_slog",
    "de_per_day_slog",
    "dinc_deg_day_slog",
    "draan_resid_slog",
    "dargp_resid_slog",
    "prev_dt_log",
    "maneuver_last_log",
    "drag_accel_log",
    "drag_accel_valid",
    "f107_norm",
    "f107_trail81_norm",
    "ap_log",
    "dap_log",
    "rho_ratio_log",
]

EDGE_FEATURES = [
    "dperigee",
    "dapogee",
    "dinc",
    "sin_draan",
    "cos_draan",
    "dmean_motion",
    "is_shell",
    "is_conj",
    "conj_dr_r",
    "conj_dr_s",
    "conj_dr_w",
    "conj_dv_r",
    "conj_dv_s",
    "conj_dv_w",
    "conj_tca_frac",
    "conj_vrel",
    "src_staleness_log",
]

QUERY_PHYSICS = [
    "n_rad_day",
    "sma_km",
    "inc_rad",
    "ecc",
    "h_mean_km",
    "a_drag_kmday2",
    "drag_valid",
    "T_now_K",
    "T_fit_K",
    "regime",
]

REGIME_NAMES = [r["name"] for r in UNCERTAINTY_REGIMES]
TYPE_NAMES = ["PAY", "DEB", "R/B", "UNK"]

# ---------------------------------------------------------- parameters ---

DAY_S = 86400.0
CONTEXT_MAX_STALENESS_DAYS = 10.0
SHELL_K = 8
SHELL_DPERIGEE_KM = 30.0
SHELL_DAPOGEE_KM = 30.0
SHELL_DINC_DEG = 5.0
CONJ_K = 8
WEATHER_LAG_DAYS = 1          # D = floor_day(T) - 1
WEATHER_MAX_CARRY_DAYS = 3    # D unusable -> latest observed day in D-3..D-1
TRAIL_WINDOW_DAYS = 81        # trailing F10.7 mean over D-80..D
FIT_WINDOW_DAYS = 4           # "the weather B* was fitted under": D-3..D
AP_PRIOR_DAYS = 3             # dap baseline: mean Ap over D-3..D-1
# Above this the reference profile's top-layer extrapolation underflows
# (GEO at 35,786 km would give 0/0), and drag is irrelevant there anyway.
RHO_ALT_CAP_KM = 1500.0
M_S2_TO_KM_DAY2 = 1e-3 * DAY_S * DAY_S

# Signed-log scales for the anomaly rates, one per ANOMALY_FEATURES entry:
# roughly the quiet-orbit robust spread of each rate in LEO, so a quiet orbit
# sits near +-1 and a burn several units out.
RATE_SLOG_SCALES = (1e-4, 1e-5, 5e-4, 3e-3, 5.0)
NDOT_SLOG_SCALE = 1e-5        # TLE ndot field, rev/day^2
FEATURE_CLIP = 10.0

# Edge scales (the contract's): /30 km, /5 deg, /100 km, /10 km/s, /15 km/s.
DMEAN_MOTION_SCALE = 0.1      # rev/day
CONJ_DR_SCALE_KM = 100.0
CONJ_DV_SCALE_KMS = 10.0
CONJ_VREL_SCALE_KMS = 15.0
EDGE_CLIP = 20.0             # dperigee, dapogee (600 km), dmean_motion (2 rev/day)
# dinc is bounded by construction (|dinc| <= 180/5 = 36) and is not clipped:
# on conjunction edges the prograde-vs-retrograde crossings live above 100 deg.


def _slog(x: np.ndarray, scale: float) -> np.ndarray:
    return np.sign(x) * np.log1p(np.abs(x) / scale)


def _check_finite(name: str, arr: np.ndarray) -> np.ndarray:
    if not np.all(np.isfinite(arr)):
        bad = np.argwhere(~np.isfinite(arr))[:5].tolist()
        raise ValueError(f"non-finite values in {name} at {bad}")
    return arr


def type_code(object_type: str | None) -> int:
    t = (object_type or "").strip().upper()
    if t in TYPE_NAMES:
        return TYPE_NAMES.index(t)
    return TYPE_NAMES.index("UNK")


# -------------------------------------------------------------- time ---

def epoch_day(dt: datetime) -> float:
    """Unix days (float). Every time inside this module is in this unit."""
    return dt.timestamp() / DAY_S


def floor_day(t_day: float) -> int:
    """00:00 UTC of the day containing `t_day`, as integer unix days."""
    return int(math.floor(t_day))


def day_to_date(day: int) -> date:
    return (datetime(1970, 1, 1, tzinfo=timezone.utc) + timedelta(days=int(day))).date()


def weather_day(T_day: float) -> int:
    """The space-weather day a snapshot at T may use: the day before T's day."""
    return floor_day(T_day) - WEATHER_LAG_DAYS


# ------------------------------------------------------- space weather ---

@dataclass(frozen=True)
class WeatherTerms:
    """Space weather at one day D, everything derived from observed rows only."""

    day: int                  # D, unix days
    f107: float               # F10.7(D)
    f107_trail81: float       # trailing observed mean over D-80..D
    ap: float                 # Ap(D)
    ap_prior: float           # mean Ap over D-3..D-1
    f107_fit: float           # means over D-3..D, i.e. the weather the TLE fit saw
    f107_trail81_fit: float
    ap_fit: float
    t_now_k: float            # exospheric temperature at D
    t_fit_k: float            # ... at the D-3..D mean weather
    defaulted: bool           # D had no observed row: reference conditions used
    trail_days: int           # observed days actually inside the 81-day window
    carried_days: int = 0     # > 0: D unobserved, terms are from day D - carried_days

    def density_ratio(self, h_mean_km: np.ndarray) -> np.ndarray:
        """rho(h, weather at D) / rho(h, mean weather of D-3..D), per altitude.

        The density change that SGP4's frozen B* cannot see: B* was fitted
        under roughly the fit-window conditions.
        """
        h = np.clip(np.asarray(h_mean_km, float), 0.0, RHO_ALT_CAP_KM)
        uniq, inv = np.unique(h.ravel(), return_inverse=True)
        ratio = np.array([
            atmosphere.density_kg_m3(float(hi), self.f107, self.f107_trail81, self.ap)
            / atmosphere.density_kg_m3(float(hi), self.f107_fit, self.f107_trail81_fit,
                                       self.ap_fit)
            for hi in uniq
        ])
        return ratio[inv].reshape(h.shape) if len(uniq) else np.ones(h.shape)


class SpaceWeatherHistory:
    """Observed (OBS/INT) daily F10.7 and Ap, keyed by unix day.

    Forecast rows (PRD/PRM) are never loaded, and neither is the centred
    `f107_c81` column. An INT row is CelesTrak's *interpolation* over a missing
    F10.7 day -- in this archive 2026-05-09 = mean(05-08, 05-10) to the 0.1 sfu
    -- so it contains the next day's measurement. It is therefore usable as a
    past value (inside trailing windows of a later D) but never as day D
    itself: at T = D + 1 the D + 1 flux it interpolates towards is still in the
    future. `terms` treats an INT day D as unobserved.
    """

    OBSERVED_TYPES = ("OBS", "INT")

    def __init__(self, rows: dict[int, tuple[float, float]], interpolated=()):
        self.rows = dict(rows)
        self.interpolated = frozenset(int(d) for d in interpolated)

    @classmethod
    def from_db(cls, conn) -> "SpaceWeatherHistory":
        rows, interp = {}, []
        for r in conn.execute(
            "SELECT day, f107_obs, f107_adj, ap_avg, data_type FROM space_weather"
            " WHERE data_type IN ('OBS', 'INT')"
        ):
            f107 = r["f107_obs"] if r["f107_obs"] is not None else r["f107_adj"]
            if f107 is None or r["ap_avg"] is None:
                continue
            d = date.fromisoformat(r["day"])
            key = (d - date(1970, 1, 1)).days
            rows[key] = (float(f107), float(r["ap_avg"]))
            if r["data_type"] == "INT":
                interp.append(key)
        return cls(rows, interp)

    def _trail81(self, day: int) -> tuple[float, int]:
        vals = [self.rows[d][0] for d in range(day - TRAIL_WINDOW_DAYS + 1, day + 1)
                if d in self.rows]
        return (float(np.mean(vals)), len(vals)) if vals else (float("nan"), 0)

    def terms(self, day: int, max_carry_days: int = 0) -> WeatherTerms:
        """Weather terms for day D (unix days).

        When D itself is not observed (no row, or an INT row -- see the class
        docstring), the latest day with a row in [D - max_carry_days, D) is
        used instead and `carried_days` says how far back; that day is < D,
        so even an INT row there is knowable at T = D + 1. Failing that, the
        atmosphere reference conditions (`defaulted`). The builder and serving
        both pass WEATHER_MAX_CARRY_DAYS (`snapshot_weather`): at "now"
        CelesTrak's file -- or the local cache of it -- routinely ends a day or
        two before yesterday, and dropping to F10.7 = 140 there is a far larger
        skew than a one-day-older observation. The default (0) is strict.
        """
        day = int(day)
        if day not in self.rows or day in self.interpolated:
            for back in range(1, int(max_carry_days) + 1):
                if day - back in self.rows:
                    return replace(self._terms_at(day - back), carried_days=back)
            f, a = atmosphere.REFERENCE_F107, atmosphere.REFERENCE_AP
            t = atmosphere._exospheric_temperature(f, f, a)
            return WeatherTerms(day, f, f, a, a, f, f, a, t, t, True, 0)
        return self._terms_at(day)

    def _terms_at(self, day: int) -> WeatherTerms:
        f107, ap = self.rows[day]
        trail, n_trail = self._trail81(day)
        prior = [self.rows[d][1] for d in range(day - AP_PRIOR_DAYS, day) if d in self.rows]
        ap_prior = float(np.mean(prior)) if prior else ap
        fit_days = [d for d in range(day - FIT_WINDOW_DAYS + 1, day + 1) if d in self.rows]
        f_fit = float(np.mean([self.rows[d][0] for d in fit_days]))
        a_fit = float(np.mean([self.rows[d][1] for d in fit_days]))
        tr_fit = float(np.mean([self._trail81(d)[0] for d in fit_days]))
        return WeatherTerms(
            day=day, f107=f107, f107_trail81=trail, ap=ap, ap_prior=ap_prior,
            f107_fit=f_fit, f107_trail81_fit=tr_fit, ap_fit=a_fit,
            t_now_k=atmosphere._exospheric_temperature(f107, trail, ap),
            t_fit_k=atmosphere._exospheric_temperature(f_fit, tr_fit, a_fit),
            defaulted=False, trail_days=n_trail,
        )


# ------------------------------------------------------------- nodes ---

class DragCache:
    """measure_sgp4_drag_accel is deterministic per TLE and costs ~0.1 ms
    (two short SGP4 arcs), so it is memoised on the TLE text."""

    def __init__(self):
        self._d: dict[tuple[str, str], float | None] = {}

    def __call__(self, tle: ParsedTLE) -> float | None:
        key = (tle.line1, tle.line2)
        if key not in self._d:
            r = measure_sgp4_drag_accel(tle)
            self._d[key] = float(r[0]) if r is not None else None
        return self._d[key]


def _ndot_rev_day2(tle: ParsedTLE) -> float:
    """The TLE's first-derivative field as printed (rev/day^2; by TLE convention
    it is ndot/2). sgp4 stores it in rad/min^2."""
    return float(tle.satrec.ndot) * 1440.0 * 1440.0 / (2.0 * math.pi)


def tle_record(
    tle: ParsedTLE,
    prev: ParsedTLE | None,
    object_type: str | None,
    detector,
    drag: DragCache | None = None,
) -> dict:
    """Everything a node needs from one TLE and its predecessor (epoch < this
    TLE's epoch). Independent of the snapshot time, so it is computed once per
    TLE. `detector` is a frozen `ManeuverDetector` (score_pair + threshold)."""
    feats = anomaly_pair_features(prev, tle) if prev is not None else None
    if feats is not None:
        rates = [feats[name] for name in ANOMALY_FEATURES]
        scored = detector.score_pair(prev, tle)
        manv = float(scored["score"]) if scored else 0.0
        prev_dt = feats["dt_days"]
    else:
        rates, manv, prev_dt = [0.0] * len(ANOMALY_FEATURES), 0.0, 0.0
    accel = (drag or DragCache())(tle)
    draan_j2, _ = _j2_rates_deg_day(tle)
    return {
        "norad": int(tle.norad_id),
        "epoch_day": epoch_day(tle.epoch),
        "type_code": type_code(object_type),
        "perigee": float(tle.perigee_alt_km),
        "apogee": float(tle.apogee_alt_km),
        "ecc": float(tle.ecc),
        "inc_deg": float(tle.incl_deg),
        "raan_deg": float(tle.raan_deg),
        "raan_rate": float(draan_j2),
        "n_rev_day": float(tle.mean_motion_rev_day),
        "sma": float(tle.sma_km),
        "bstar": float(tle.bstar),
        "ndot": _ndot_rev_day2(tle),
        "rates": rates,
        "has_prev": feats is not None,
        "prev_dt": float(prev_dt),
        "manv_last": manv,
        "manv_threshold": float(detector.threshold),
        "drag_accel": accel if accel is not None else 0.0,
        "drag_valid": accel is not None,
    }


_SCALAR_FIELDS = (
    ("norad", np.int64), ("epoch_day", float), ("type_code", np.int64),
    ("perigee", float), ("apogee", float), ("ecc", float), ("inc_deg", float),
    ("raan_deg", float), ("raan_rate", float), ("n_rev_day", float), ("sma", float),
    ("bstar", float), ("ndot", float), ("has_prev", bool), ("prev_dt", float),
    ("manv_last", float), ("manv_threshold", float), ("drag_accel", float),
    ("drag_valid", bool),
)


class NodeTable:
    """Struct-of-arrays over TLE records, so features and edges vectorise."""

    FIELDS = tuple(name for name, _ in _SCALAR_FIELDS) + ("rates",)

    def __init__(self, **arrays):
        for name in self.FIELDS:
            setattr(self, name, np.asarray(arrays[name]))

    @classmethod
    def from_records(cls, records: list[dict]) -> "NodeTable":
        cols = {name: np.array([r[name] for r in records], dtype=dt)
                for name, dt in _SCALAR_FIELDS}
        cols["rates"] = np.array([r["rates"] for r in records], float).reshape(
            len(records), len(ANOMALY_FEATURES))
        return cls(**cols)

    def __len__(self) -> int:
        return len(self.norad)

    def take(self, idx) -> "NodeTable":
        idx = np.asarray(idx, np.int64)
        return NodeTable(**{name: getattr(self, name)[idx] for name in self.FIELDS})

    @property
    def h_mean(self) -> np.ndarray:
        return 0.5 * (self.perigee + self.apogee)

    def raan_at(self, T_day: float) -> np.ndarray:
        """RAAN moved to time T along its J2 secular drift. A context TLE can be
        up to 10 days old, by which time LEO nodes have drifted tens of degrees;
        comparing raw RAANs would compare planes at different times."""
        return self.raan_deg + self.raan_rate * (T_day - self.epoch_day)


def node_features(nodes: NodeTable, T_day: float, weather: WeatherTerms,
                  is_query: bool) -> np.ndarray:
    """[N, len(NODE_FEATURES)] float32, columns in NODE_FEATURES order.

    Queries get staleness 0 (they are the TLE being propagated); context nodes
    get T - epoch, which is > 0 by construction.
    """
    n = len(nodes)
    inc = np.radians(nodes.inc_deg)
    stale = np.zeros(n) if is_query else np.maximum(T_day - nodes.epoch_day, 0.0)
    hp = nodes.has_prev.astype(float)
    onehot = np.zeros((n, len(TYPE_NAMES)))
    onehot[np.arange(n), nodes.type_code] = 1.0
    rates = np.column_stack([
        np.clip(_slog(nodes.rates[:, k], s), -FEATURE_CLIP, FEATURE_CLIP) * hp
        for k, s in enumerate(RATE_SLOG_SCALES)
    ]) if n else np.zeros((0, len(RATE_SLOG_SCALES)))
    thr = np.maximum(nodes.manv_threshold, 1e-9)
    valid = nodes.drag_valid.astype(float)
    accel_log = np.where(
        nodes.drag_valid,
        np.clip(np.log10(np.maximum(nodes.drag_accel, 1e-30)) + 7.0, -6.0, 6.0),
        0.0,
    )
    rho_ratio = weather.density_ratio(nodes.h_mean) if n else np.zeros(0)
    ones = np.ones(n)
    cols = [
        np.clip((nodes.perigee - 800.0) / 400.0, -2.5, 5.0),
        np.log1p(np.maximum(nodes.apogee - nodes.perigee, 0.0) / 10.0),
        np.log10(np.maximum(nodes.ecc, 0.0) + 1e-5) + 3.0,
        np.cos(inc),
        np.sin(inc),
        np.clip((np.log10(np.abs(nodes.bstar) + 1e-9) + 5.0) / 2.0, -3.0, 3.0),
        np.sign(nodes.bstar),
        np.clip((nodes.n_rev_day - 12.0) / 4.0, -3.0, 2.0),
        np.clip(_slog(nodes.ndot, NDOT_SLOG_SCALE), -FEATURE_CLIP, FEATURE_CLIP),
        np.log1p(stale),
        onehot[:, 0], onehot[:, 1], onehot[:, 2], onehot[:, 3],
        hp,
        rates[:, 0], rates[:, 1], rates[:, 2], rates[:, 3], rates[:, 4],
        np.log1p(nodes.prev_dt) * hp,
        np.clip(np.log1p(nodes.manv_last / thr), 0.0, FEATURE_CLIP) * hp,
        accel_log,
        valid,
        ones * ((weather.f107 - 140.0) / 50.0),
        ones * ((weather.f107_trail81 - 140.0) / 50.0),
        ones * (math.log1p(weather.ap) - math.log1p(atmosphere.REFERENCE_AP)),
        ones * (math.log1p(weather.ap) - math.log1p(weather.ap_prior)),
        np.log(rho_ratio),
    ]
    x = np.column_stack(cols).astype(np.float32) if n else np.zeros(
        (0, len(NODE_FEATURES)), np.float32)
    assert x.shape[1] == len(NODE_FEATURES)
    return _check_finite("node_features", x)


def query_physics(nodes: NodeTable, weather: WeatherTerms) -> np.ndarray:
    """[N, len(QUERY_PHYSICS)] float64: physics-loss inputs, not network inputs.

    `regime` is the index into UNCERTAINTY_REGIMES of the TLE's (unrounded)
    perigee, i.e. what serving computes. `h_mean_km` is unclipped; a torch
    density port must clip it (RHO_ALT_CAP_KM) exactly as `density_ratio` does.
    """
    reg = np.array([REGIME_NAMES.index(uncertainty_regime(p)) for p in nodes.perigee],
                   float)
    n = len(nodes)
    p = np.column_stack([
        nodes.n_rev_day * 2.0 * math.pi,
        nodes.sma,
        np.radians(nodes.inc_deg),
        nodes.ecc,
        nodes.h_mean,
        np.where(nodes.drag_valid, nodes.drag_accel * M_S2_TO_KM_DAY2, 0.0),
        nodes.drag_valid.astype(float),
        np.full(n, weather.t_now_k),
        np.full(n, weather.t_fit_k),
        reg,
    ]) if n else np.zeros((0, len(QUERY_PHYSICS)))
    assert p.shape[1] == len(QUERY_PHYSICS)
    return _check_finite("query_physics", p)


# ------------------------------------------------------------- edges ---

def edge_features(src: NodeTable, si: np.ndarray, dst: NodeTable, di: np.ndarray,
                  T_day: float, conj: dict | None = None) -> np.ndarray:
    """[E, len(EDGE_FEATURES)] float32 for edges src[si] -> dst[di].

    `conj` (conjunction edges only) holds per-edge arrays: `dr_rsw` and `dv_rsw`
    [E, 3] (source minus target, in the target's RSW frame at TCA, km and
    km/s), `tca_day` [E] and `horizon_days` (scalar). Absent -> a shell edge,
    whose conjunction fields are 0.
    """
    si = np.asarray(si, np.int64)
    di = np.asarray(di, np.int64)
    e = len(si)
    out = np.zeros((e, len(EDGE_FEATURES)), np.float32)
    if e == 0:
        return out
    draan = np.radians(src.raan_at(T_day)[si] - dst.raan_at(T_day)[di])
    cols = {
        "dperigee": (src.perigee[si] - dst.perigee[di]) / SHELL_DPERIGEE_KM,
        "dapogee": (src.apogee[si] - dst.apogee[di]) / SHELL_DAPOGEE_KM,
        "dinc": (src.inc_deg[si] - dst.inc_deg[di]) / SHELL_DINC_DEG,
        "sin_draan": np.sin(draan),
        "cos_draan": np.cos(draan),
        "dmean_motion": (src.n_rev_day[si] - dst.n_rev_day[di]) / DMEAN_MOTION_SCALE,
        "src_staleness_log": np.log1p(np.maximum(T_day - src.epoch_day[si], 0.0)),
    }
    if conj is None:
        cols["is_shell"] = np.ones(e)
    else:
        dr = np.asarray(conj["dr_rsw"], float)
        dv = np.asarray(conj["dv_rsw"], float)
        cols["is_conj"] = np.ones(e)
        for k, c in enumerate("rsw"):
            cols[f"conj_dr_{c}"] = dr[:, k] / CONJ_DR_SCALE_KM
            cols[f"conj_dv_{c}"] = dv[:, k] / CONJ_DV_SCALE_KMS
        cols["conj_tca_frac"] = (np.asarray(conj["tca_day"], float) - T_day) / float(
            conj["horizon_days"])
        cols["conj_vrel"] = np.linalg.norm(dv, axis=1) / CONJ_VREL_SCALE_KMS
    for name, v in cols.items():
        lim = 180.0 / SHELL_DINC_DEG if name == "dinc" else EDGE_CLIP
        out[:, EDGE_FEATURES.index(name)] = np.clip(v, -lim, lim)
    return _check_finite("edge_features", out)


def shell_knn(src: NodeTable, dst: NodeTable, k: int = SHELL_K) -> tuple[np.ndarray, np.ndarray]:
    """k nearest shell neighbours in `src` for every node of `dst`.

    Candidates: |dperigee| <= 30 km and |dinc| <= 5 deg, never the same object
    (which also excludes self-edges when src is dst). Distance
    sqrt((dperi/30)^2 + (dapo/30)^2 + (dinc/5)^2); ties broken by source index
    so the result is deterministic. The perigee window comes from a sorted
    index and two binary searches per target, so cost is O(N log N + sum of
    window sizes), never N x N. Returns (src_idx, dst_idx), grouped by target.
    """
    order = np.argsort(src.perigee, kind="stable")
    sp = src.perigee[order]
    pad = 1e-6  # widen the binary search; the exact test below decides
    lo = np.searchsorted(sp, dst.perigee - SHELL_DPERIGEE_KM - pad, "left")
    hi = np.searchsorted(sp, dst.perigee + SHELL_DPERIGEE_KM + pad, "right")
    out_s: list[np.ndarray] = []
    out_d: list[np.ndarray] = []
    for i in range(len(dst)):
        if hi[i] <= lo[i]:
            continue
        cand = order[lo[i]:hi[i]]
        dp = src.perigee[cand] - dst.perigee[i]
        dinc = src.inc_deg[cand] - dst.inc_deg[i]
        ok = ((np.abs(dp) <= SHELL_DPERIGEE_KM) & (np.abs(dinc) <= SHELL_DINC_DEG)
              & (src.norad[cand] != dst.norad[i]))
        if not ok.any():
            continue
        cand, dp, dinc = cand[ok], dp[ok], dinc[ok]
        da = src.apogee[cand] - dst.apogee[i]
        d2 = ((dp / SHELL_DPERIGEE_KM) ** 2 + (da / SHELL_DAPOGEE_KM) ** 2
              + (dinc / SHELL_DINC_DEG) ** 2)
        sel = cand[np.lexsort((cand, d2))[:k]]
        out_s.append(sel)
        out_d.append(np.full(len(sel), i, np.int64))
    if not out_s:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    return np.concatenate(out_s).astype(np.int64), np.concatenate(out_d)


# ------------------------------------------------------------- graph ---

def select_context(nodes: NodeTable, T_day: float,
                   max_staleness_days: float = CONTEXT_MAX_STALENESS_DAYS) -> np.ndarray:
    """Indices into `nodes` of each object's latest TLE with epoch < T and
    T - epoch <= max_staleness. `nodes` may be a whole archive (training) or
    one TLE per object (serving's current catalog); the rule is the same.
    Returned sorted by NORAD id."""
    m = (nodes.epoch_day < T_day) & (T_day - nodes.epoch_day <= max_staleness_days)
    idx = np.flatnonzero(m)
    if len(idx) == 0:
        return idx.astype(np.int64)
    o = np.lexsort((nodes.epoch_day[idx], nodes.norad[idx]))
    idx = idx[o]
    nor = nodes.norad[idx]
    last = np.r_[nor[1:] != nor[:-1], True]
    return idx[last].astype(np.int64)


@dataclass
class Context:
    """The catalog side of one snapshot."""

    T_day: float
    weather: WeatherTerms
    nodes: NodeTable          # one row per context object
    x: np.ndarray             # [Nc, F] float32
    edge_index: np.ndarray    # [2, Ec] int64, row0 = src, row1 = dst (both context)
    edge_attr: np.ndarray     # [Ec, Fe] float32
    source_index: np.ndarray  # [Nc] row of each context node in the input table

    @property
    def staleness(self) -> np.ndarray:
        return self.T_day - self.nodes.epoch_day


def build_context(nodes: NodeTable, T_day: float, weather: WeatherTerms) -> Context:
    """Select the causal context at T from `nodes` and wire its shell edges."""
    if weather.day >= floor_day(T_day):
        raise ValueError("space weather must come from a day before the snapshot day")
    sel = select_context(nodes, T_day)
    ctx = nodes.take(sel)
    x = node_features(ctx, T_day, weather, is_query=False)
    s, d = shell_knn(ctx, ctx)
    ea = edge_features(ctx, s, ctx, d, T_day)
    return Context(T_day, weather, ctx, x, np.vstack([s, d]).astype(np.int64), ea, sel)


def link_queries(context: Context, queries: NodeTable
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Query features and context -> query shell edges.

    Returns (q_x [Nq, F], q_edge_index [2, Eq] with row0 = context index and
    row1 = query index, q_edge_attr [Eq, Fe]). A query never receives an edge
    from its own object and never sends one.
    """
    qx = node_features(queries, context.T_day, context.weather, is_query=True)
    s, d = shell_knn(context.nodes, queries)
    ea = edge_features(context.nodes, s, queries, d, context.T_day)
    return qx, np.vstack([s, d]).astype(np.int64), ea


# ------------------------------------------------------- catalog (DB) ---
# Serving builds the same graphs from the database directly, without the
# training builder's whole-archive pass. Training snapshots are
# T = floor_day(t0) of the query TLE (the builder groups pairs that way), so
# serving must use the same rule: `snapshot_day(query epoch)`, not "now". A
# query TLE that is days old sees the catalog as it was on its own day -- the
# environment its error grows in, and the only T the model was trained on.
#
# Only rows with epoch < T are ever selected. The look-back is the staleness
# cap plus the anomaly-rate gap limit (15 d): a context TLE at T - 10 d whose
# predecessor is more than 15 d older gets has_prev = 0 whether or not that
# predecessor is loaded, so the result is identical to the whole-archive
# table (checked against the stored training snapshots).

PREV_MAX_GAP_DAYS = 15.0      # anomaly_pair_features rejects longer gaps


def snapshot_day(query_epoch_day: float) -> int:
    """The snapshot a query TLE belongs to: 00:00 UTC of its own epoch day."""
    return floor_day(query_epoch_day)


def _object_types(conn) -> dict[int, str]:
    return {int(r["norad_id"]): (r["object_type"] or "UNK")
            for r in conn.execute("SELECT norad_id, object_type FROM objects")}


def _iso(t_day: float) -> str:
    return (datetime(1970, 1, 1, tzinfo=timezone.utc) + timedelta(days=float(t_day))).isoformat()


def _parsed_rows(conn, lo_day: float, hi_day: float, norad: int | None = None,
                 include_current: bool = True) -> dict[int, list[ParsedTLE]]:
    """Parsed TLEs with lo <= epoch < hi, per object, epoch-ordered.

    tle_history first, then tle_current rows whose (object, epoch) the
    history does not already hold. The SQL bound is padded by a second and
    the exact test is on the parsed epoch, so string formatting of the epoch
    column cannot move a TLE across T. Unparseable rows are skipped, as in
    build_error_dataset.iter_object_series.
    """
    lo, hi = _iso(lo_day - 1.0 / DAY_S), _iso(hi_day + 1.0 / DAY_S)
    where, args = "epoch >= ? AND epoch < ?", [lo, hi]
    if norad is not None:
        where += " AND norad_id = ?"
        args.append(int(norad))
    tables = ("tle_history", "tle_current") if include_current else ("tle_history",)
    out: dict[int, dict[float, ParsedTLE]] = {}
    for table in tables:
        for r in conn.execute(f"SELECT norad_id, line1, line2 FROM {table} WHERE {where}", args):
            try:
                t = parse_tle(r["line1"], r["line2"])
            except Exception:
                continue
            e = epoch_day(t.epoch)
            if lo_day <= e < hi_day:
                out.setdefault(int(r["norad_id"]), {}).setdefault(e, t)
    return {n: [byep[e] for e in sorted(byep)] for n, byep in out.items()}


def catalog_nodes(conn, T_day: float, detector, drag: DragCache | None = None,
                  include_current: bool = True,
                  max_staleness_days: float = CONTEXT_MAX_STALENESS_DAYS
                  ) -> tuple[NodeTable, list[ParsedTLE]]:
    """Context candidates at T straight from the DB: per object, its latest TLE
    with epoch in [T - max_staleness, T) and that TLE's predecessor for the
    rates. Returns (nodes sorted by NORAD id, their ParsedTLEs). Feed the
    nodes to `build_context`, which applies the same selection again."""
    drag = drag or DragCache()
    types = _object_types(conn)
    series = _parsed_rows(conn, T_day - max_staleness_days - PREV_MAX_GAP_DAYS, T_day,
                          include_current=include_current)
    recs, tles = [], []
    for norad in sorted(series):
        s = series[norad]
        if T_day - epoch_day(s[-1].epoch) > max_staleness_days:
            continue
        recs.append(tle_record(s[-1], s[-2] if len(s) > 1 else None,
                               types.get(norad, "UNK"), detector, drag))
        tles.append(s[-1])
    return NodeTable.from_records(recs), tles


def query_nodes(conn, tles: list[ParsedTLE], detector, drag: DragCache | None = None,
                include_current: bool = True, types: dict[int, str] | None = None
                ) -> NodeTable:
    """Query records for TLEs being propagated: each with its own predecessor
    (latest TLE of the same object with an earlier epoch), as in training.

    `types` is an optional pre-loaded `{norad: object_type}` map (what
    `_object_types(conn)` returns); serving passes a cached one because
    reading the whole objects table costs ~50 ms per call on a full SATCAT."""
    drag = drag or DragCache()
    types = _object_types(conn) if types is None else types
    recs = []
    for t in tles:
        e = epoch_day(t.epoch)
        prev = _parsed_rows(conn, e - PREV_MAX_GAP_DAYS, e, norad=t.norad_id,
                            include_current=include_current).get(int(t.norad_id))
        recs.append(tle_record(t, prev[-1] if prev else None,
                               types.get(int(t.norad_id), "UNK"), detector, drag))
    return NodeTable.from_records(recs)


def snapshot_weather(conn, T_day: float, max_carry_days: int = WEATHER_MAX_CARRY_DAYS,
                     history: SpaceWeatherHistory | None = None) -> WeatherTerms:
    """Serving's weather for snapshot T: day floor(T) - 1, carried back at most
    `max_carry_days` to the latest observed day, else reference (flagged)."""
    history = history or SpaceWeatherHistory.from_db(conn)
    return history.terms(weather_day(T_day), max_carry_days=max_carry_days)


# ------------------------------------------------ conjunction helpers ---
# Conjunction edges are an ablation only: production screening never computes
# the secondaries' own conjunctions, so they cannot be served. The coarse
# all-pairs scan lives in the (training-only) builder; the pieces with a
# meaning of their own -- the Stage 1 sieve and the TCA refinement -- live here.

def band_sieve(q_perigee: np.ndarray, q_apogee: np.ndarray, c_perigee: np.ndarray,
               c_apogee: np.ndarray, pad_km: float) -> np.ndarray:
    """Screening Stage 1: [Nq, Nc] mask of radial bands that can intersect.
    The query band is padded, the candidate band is not -- as screening.py."""
    lo_q = (q_perigee - pad_km)[:, None]
    hi_q = (q_apogee + pad_km)[:, None]
    return (c_perigee[None, :] <= hi_q) & (lo_q <= c_apogee[None, :])


def capture_radius_km(threshold_km: float, max_rel_speed_kms: float, step_s: float) -> float:
    """Coarse-sampling capture radius (screening.py): a true sub-threshold
    approach cannot hide between samples."""
    return threshold_km + max_rel_speed_kms * step_s / 2.0


def _state(sat, t_day: float) -> tuple[np.ndarray, np.ndarray] | None:
    e, r, v = sat.sgp4(2440587.5, float(t_day))
    if e != 0:
        return None
    return np.asarray(r), np.asarray(v)


def refine_tca(sat_q, sat_c, t_guess_day: float, max_step_s: float = 120.0,
               iters: int = 6) -> dict | None:
    """Time of closest approach near a coarse minimum, by Newton iteration on
    d/dt |dr|^2 = 2 dr.dv with SGP4 re-evaluated at every iterate.

    Relative motion is nearly rectilinear over a minute, so this converges in
    2-3 steps; each step is capped at `max_step_s` and the total excursion at
    two steps so a bad guess cannot wander to a different encounter.
    Returns states of both objects at TCA, or None on an SGP4 error.
    """
    t = float(t_guess_day)
    t0 = t
    for _ in range(iters):
        a = _state(sat_q, t)
        b = _state(sat_c, t)
        if a is None or b is None:
            return None
        dr, dv = b[0] - a[0], b[1] - a[1]
        vv = float(dv @ dv)
        if vv < 1e-12:
            break
        step_s = float(np.clip(-(dr @ dv) / vv, -max_step_s, max_step_s))
        t_new = float(np.clip(t + step_s / DAY_S, t0 - 2 * max_step_s / DAY_S,
                              t0 + 2 * max_step_s / DAY_S))
        if abs(t_new - t) * DAY_S < 1e-3:
            t = t_new
            break
        t = t_new
    a = _state(sat_q, t)
    b = _state(sat_c, t)
    if a is None or b is None:
        return None
    return {"tca_day": t, "r_q": a[0], "v_q": a[1], "r_c": b[0], "v_c": b[1],
            "miss_km": float(np.linalg.norm(b[0] - a[0])),
            "vrel_kms": float(np.linalg.norm(b[1] - a[1]))}


def conj_relative_rsw(r_q, v_q, r_c, v_c) -> tuple[np.ndarray, np.ndarray]:
    """Source (context) minus target (query) state, in the query's RSW frame."""
    m = rsw_matrix(np.asarray(r_q, float), np.asarray(v_q, float))
    return m.T @ (np.asarray(r_c) - np.asarray(r_q)), m.T @ (np.asarray(v_c) - np.asarray(v_q))

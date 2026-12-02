"""PI-GAT position-uncertainty model -- serving (numpy only, no torch).

Wraps the numpy forward pass (`pigat_nn.PigatNet`) and the conformal tables of
`backend/ml_artifacts/pigat_model.json` behind the interface screening,
replay and the campaign already call on `UncertaintyModel`
(`sigma_for_tle`, `sigma_band_for_tle`, `provenance`, `growth_curve`), so it
is picked up by `UncertaintyModel()` dispatch (`settings.uncertainty_model ==
"pigat"`) with no change to those modules. Contract: docs/pigat-design.md
sections 5.1 and 7.

The graph context (design 1.3, 7)
---------------------------------
A query TLE belongs to snapshot `T = pigat_features.snapshot_day(epoch)` --
the only `T` the network was trained on -- and sees the catalog as the DB
held it before `T`: `catalog_nodes` + `snapshot_weather` + `build_context`,
the same `pigat_features` code the training builder uses. Queries feed
nothing, so the context half of the network (node encoder, L1, L2) depends
on `T` alone; it is computed once per `T` and cached in-process together with
the context graph. A query then costs its own node record, its shell links
(`query_nodes` + `link_queries`), L3 and the head. Its encoding `h_q` is cached
too (per TLE text), and the head is re-run per requested time, because only
`tau` changes between calls for the same TLE.

Isolated mode: `pigat_context` off, nothing in the DB within the staleness
window before `T` (empty DB, replay epochs, a stale archive), or any failure
building the context -> the query gets zero edges (self-loop only, the A7
mode the network was trained for under neighbour dropout) and the
`conformal_isolated` tables, which were calibrated in that mode. A query whose
context *was* built but that happens to have no shell neighbours stays on the
graph tables: the graph calibration set contains such queries with their
natural (zero) neighbour count, which is exactly its population.

Calibration (design 5.1): the set is `uncorrected` (residual e = y, covariance
S = Sigma + mu mu^T) unless `pigat_mean_correction` is on, then `corrected`
(e = y - mu, S = Sigma) plus `mean_rsw_km` in the band, which `pc.pc_band`
applies as a position shift. The two sets are never mixed. Per end L of
(lo, nominal, hi) = (0.5, 0.683, 0.997):
`cov_<end> = clip(S q_joint[r][L]^2 / chi2_3(L))` and
`sigma_k = clip(sqrt(S_kk) q_marg[r][L][k] / z(L))`.

Scalar-input methods (`quantile_rsw_km`, `sigma_rsw_km`,
`sigma_band_rsw_km`) take no TLE, so no graph and no epoch: they are served
by the v2 quantile model and say so (`provenance["scalar_methods"]`).
`quantile_for_tle` is the PI-GAT marginal quantile for a real TLE.
"""
from __future__ import annotations

import logging
import sqlite3
import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field

import numpy as np

from ..astro.tle import ParsedTLE, tle_age_days
from ..core.config import settings
from . import pigat_features as pf
from .artifacts import load_anomaly_artifact
from .features import SIGMA_ANCHOR_LEVEL, SIGMA_ANCHOR_Z, SIGMA_BAND_ENDS, uncertainty_regime
from .pigat_nn import (
    PigatNet,
    clip_sigma,
    conformal_table_regime,
    scale_sigma,
    uncorrected_covariance,
)

log = logging.getLogger(__name__)

CALIBRATION = "pigat_conformal"
MODE_GRAPH = "catalog_graph"
MODE_ISOLATED = "isolated"
MODE_NO_GRAPH = "mlp_no_graph"      # an MLP-arm artifact: there is no graph to use
CONFORMAL_SETS = ("uncorrected", "corrected")
TABLE_KEYS = ("joint", "marginal")

# Snapshot contexts kept in memory. A screening run asks for T = the epoch
# day of every event's TLEs, and screening keeps catalog TLEs up to 30 days
# old, so one run can touch ~30 snapshot days in no particular order: an
# 8-entry LRU thrashed (audit: 22 builds for 15 distinct days on the real DB,
# 261 s of builds). Bounded by a day count *and* a total context-node budget
# (measured ~33 MB retained per 18.4k-node full-catalog day, so 300k nodes is
# ~0.55 GB at most; small early-archive days cost little).
CONTEXT_CACHE_DAYS = 32
CONTEXT_CACHE_NODES = 300_000
# A context that could not be built because of an error (DB locked, I/O) is
# served isolated, but retried after this long instead of being cached for good.
FAILED_SNAPSHOT_RETRY_S = 300.0
QUERY_CACHE_PER_DAY = 50_000         # cached query encodings per snapshot day
# A snapshot whose day is this close to wall-clock now can still gain context
# TLEs (an ingest backfilling epochs just before T), so it is rebuilt after
# this long. Older snapshot days are immutable for practical purposes.
RECENT_SNAPSHOT_DAYS = 2.0
RECENT_SNAPSHOT_TTL_S = 6 * 3600.0
RECENT_QUERIES_KEPT = 2              # screening asks asset then object per event

SCALAR_METHODS_NOTE = (
    "quantile_rsw_km / sigma_rsw_km / sigma_band_rsw_km take scalar orbit "
    "inputs, not a TLE, so PI-GAT cannot build a graph or a snapshot for them: "
    "they are served by the v2 quantile model"
)


def _level_str(level: float) -> str:
    return str(float(level))


def validate_artifact(art: dict) -> None:
    """Raise ValueError unless `art` carries everything serving needs (5.1).

    An artifact without conformal tables is a network, not a calibrated model;
    serving it would report a coverage nobody measured, so it is refused (the
    dispatcher then serves v2 with this message as the reason)."""
    if not isinstance(art, dict):
        raise ValueError("pigat artifact is not a JSON object")
    need = [_level_str(L) for _, L, _ in SIGMA_BAND_ENDS] + [
        _level_str(art.get("sigma_anchor_level", SIGMA_ANCHOR_LEVEL))]
    for block in ("conformal", "conformal_isolated"):
        if block not in art:
            raise ValueError(f"pigat artifact has no '{block}' tables (design 5.1)")
        for cs in CONFORMAL_SETS:
            tab = art[block].get(cs)
            if not isinstance(tab, dict):
                raise ValueError(f"pigat artifact '{block}' has no '{cs}' set")
            for key in TABLE_KEYS:
                glob = tab.get(key, {}).get("_global")
                if glob is None:
                    raise ValueError(f"pigat artifact '{block}.{cs}.{key}' has no _global entry")
                missing = [lv for lv in need if lv not in glob]
                if missing:
                    raise ValueError(
                        f"pigat artifact '{block}.{cs}.{key}' lacks levels {missing}")
                # Every regime entry serving can select (audit fix: only _global
                # was checked, so a regime table missing a level passed and then
                # raised KeyError inside screening).
                fallbacks = set(tab.get("fallbacks", []))
                for regime, entry in tab[key].items():
                    if regime != "_global" and regime in fallbacks:
                        continue
                    for lv in need:
                        val = entry.get(lv) if isinstance(entry, dict) else None
                        arr = np.asarray(val if val is not None else np.nan, float)
                        shape_ok = arr.shape == (() if key == "joint" else (3,))
                        if not (shape_ok and np.all(np.isfinite(arr)) and np.all(arr > 0)):
                            raise ValueError(
                                f"pigat artifact '{block}.{cs}.{key}.{regime}' level {lv}: "
                                f"need a positive finite {'scalar' if key == 'joint' else '3-vector'}")


# ------------------------------------------------------- process caches ---
# Module level, not per instance: screening, replay, routes and the campaign
# each construct `UncertaintyModel()` per run/request, and a full-catalog
# context costs ~8 s to build. One lock serialises builds (sqlite connections
# are per thread; the cached arrays are read-only once stored).

_LOCK = threading.RLock()
_NETS: dict[int, tuple[dict, PigatNet]] = {}
_SNAPSHOTS: "OrderedDict[tuple, _Snapshot]" = OrderedDict()
_DETECTOR = None


def clear_caches() -> None:
    """Drop the cached networks, snapshot contexts and query encodings."""
    global _DETECTOR
    with _LOCK:
        _NETS.clear()
        _SNAPSHOTS.clear()
        _DETECTOR = None


def cache_info() -> dict:
    with _LOCK:
        return {
            "snapshots": [
                {"db": k[1], "snapshot_day": pf.day_to_date(k[2]).isoformat(),
                 "mode": s.mode, "n_context": s.n_context, "n_queries_cached": len(s.queries),
                 "build_s": round(s.build_s, 3)}
                for k, s in _SNAPSHOTS.items()
            ],
        }


def _net_for(art: dict) -> PigatNet:
    with _LOCK:
        hit = _NETS.get(id(art))
        if hit is not None and hit[0] is art:
            return hit[1]
        net = PigatNet(art, pf.NODE_FEATURES, pf.EDGE_FEATURES, pf.QUERY_PHYSICS)
        _NETS[id(art)] = (art, net)
        return net


def _detector():
    global _DETECTOR
    with _LOCK:
        if _DETECTOR is None:
            from .anomaly import ManeuverDetector
            _DETECTOR = ManeuverDetector(load_anomaly_artifact())
        return _DETECTOR


@dataclass
class _Query:
    h_q: np.ndarray                  # [1, d]
    norad: int
    regime: str
    n_neighbours: int
    neighbours: list[int]            # NORAD ids of the context sources
    history: str                     # "db" | "unavailable: ..."


@dataclass
class _Snapshot:
    T: int                           # unix day
    mode: str
    reason: str | None
    weather: pf.WeatherTerms
    context: pf.Context | None
    h_c: np.ndarray                  # [Nc, d] after L1-L2 (empty when isolated)
    build_s: float
    forward_s: float
    built_at: float
    drag: pf.DragCache = field(default_factory=pf.DragCache)
    failed: bool = False             # isolated because of an error -> retried later
    queries: "OrderedDict[tuple[str, str], _Query]" = field(default_factory=OrderedDict)
    types: dict | None = None        # {norad: object_type}, loaded on first query

    @property
    def n_context(self) -> int:
        return 0 if self.context is None else len(self.context.nodes)

    @property
    def n_context_edges(self) -> int:
        return 0 if self.context is None else int(self.context.edge_index.shape[1])


def _reference_weather(T: int) -> pf.WeatherTerms:
    """Reference conditions, flagged `defaulted` (no usable weather source)."""
    return pf.SpaceWeatherHistory({}).terms(pf.weather_day(T))


# ------------------------------------------------------------------ model --
class PigatUncertaintyModel:
    """`UncertaintyModel`-compatible PI-GAT serving model (see module doc)."""

    kind = "pigat"

    def __init__(self, artifact: dict | None = None, *, v2=None, db_path=None,
                 mean_correction: bool | None = None, context: bool | None = None):
        from . import artifacts
        from .uncertainty import quantile_model

        art = artifact if artifact is not None else artifacts.load_pigat_artifact()
        if art is None:
            raise FileNotFoundError("pigat_model.json not found in ml_artifacts")
        validate_artifact(art)
        self.art = art
        self.net = _net_for(art)
        self.v2 = v2 if v2 is not None else quantile_model()
        self.version = int(art.get("version", 1))
        self.levels = [float(v) for v in art.get("levels", [0.5, 0.683, 0.954, 0.997])]
        self.anchor_level = float(art.get("sigma_anchor_level", SIGMA_ANCHOR_LEVEL))
        self.anchor_z = float(SIGMA_ANCHOR_Z)
        # 5.1 copies the floor/cap from the v2 artifact; use v2's if absent.
        self.floor = np.asarray(art.get("sigma_floor_km", self.v2.floor), float)
        self.cap = np.asarray(art.get("sigma_cap_km", self.v2.cap), float)
        self.mean_correction = bool(settings.pigat_mean_correction
                                    if mean_correction is None else mean_correction)
        self.context_enabled = bool(settings.pigat_context if context is None else context)
        self._db_path = db_path
        self.conformal_set = "corrected" if self.mean_correction else "uncorrected"
        self._ends = (("lo", SIGMA_BAND_ENDS[0][1], SIGMA_BAND_ENDS[0][2]),
                      ("nominal", self.anchor_level, self.anchor_z),
                      ("hi", SIGMA_BAND_ENDS[1][1], SIGMA_BAND_ENDS[1][2]))
        self._recent: deque = deque(maxlen=RECENT_QUERIES_KEPT)
        self._served = {MODE_GRAPH: 0, MODE_ISOLATED: 0, MODE_NO_GRAPH: 0}

    # ------------------------------------------------------------ metadata --
    @property
    def calibration(self) -> str:
        return CALIBRATION

    @property
    def db_path(self):
        return self._db_path or settings.db_path

    @property
    def provenance(self) -> dict:
        """Static artifact facts plus the context mode of the most recent
        queries (screening reads this right after asking asset then object,
        so for an event `recent_queries` is [asset, object])."""
        recent = list(self._recent)
        modes = {q["context_mode"] for q in recent}
        if not recent:
            mode = MODE_GRAPH if (self.context_enabled and self.net.use_graph) else (
                MODE_ISOLATED if self.net.use_graph else MODE_NO_GRAPH)
            mode_note = "configured (no query served yet)"
        else:
            mode = modes.pop() if len(modes) == 1 else "mixed"
            mode_note = "of the most recent queries"
        return {
            "model": "pigat",
            "artifact": self.art.get("_artifact_file"),
            "kind": self.art.get("kind"),
            "arm": self.art.get("arm"),
            "seed": self.art.get("seed"),
            "selected_by": self.art.get("selected_by"),
            "data_source": self.art.get("data_source", "tle_history_pairs"),
            "trained_at": self.art.get("trained_at"),
            # The artifact has no top-level n_samples: the fit-split row count
            # (what v2 reports as its training rows). Calibration used the
            # separate cal split. None, not 0, if the artifact lacks it.
            "n_samples": self.art.get("n_samples") or (
                ((self.art.get("training") or {}).get("dataset") or {})
                .get("rows", {}).get("fit")),
            "notes": self.art.get("notes", ""),
            "version": self.version,
            "calibration": CALIBRATION,
            "levels": self.levels,
            "sigma_anchor_level": self.anchor_level,
            "maneuver_screening": self.art.get("maneuver_screening", {}),
            "conformal_set": self.conformal_set,
            "mean_correction": self.mean_correction,
            "context_mode": mode,
            "context_mode_basis": mode_note,
            "context": {
                "enabled": self.context_enabled,
                "uses_graph": self.net.use_graph,
                "queries_served": dict(self._served),
                "recent_queries": recent,
            },
            "scalar_methods": SCALAR_METHODS_NOTE,
            "scalar_methods_provenance": {
                "artifact": self.v2.art.get("_artifact_file"),
                "calibration": self.v2.calibration,
            },
        }

    # -------------------------------------------------------- the context --
    def _conn(self):
        from ..core.db import get_conn
        return get_conn(self.db_path)

    def _snapshot(self, T: int) -> _Snapshot:
        key = (id(self.net), str(self.db_path), int(T), self.context_enabled)
        with _LOCK:
            snap = _SNAPSHOTS.get(key)
            if snap is not None and not self._expired(snap):
                _SNAPSHOTS.move_to_end(key)
                return snap
            snap = self._build_snapshot(int(T))
            _SNAPSHOTS[key] = snap
            _SNAPSHOTS.move_to_end(key)
            while len(_SNAPSHOTS) > 1 and (
                    len(_SNAPSHOTS) > CONTEXT_CACHE_DAYS
                    or sum(s.n_context for s in _SNAPSHOTS.values()) > CONTEXT_CACHE_NODES):
                _SNAPSHOTS.popitem(last=False)
            return snap

    @staticmethod
    def _expired(snap: _Snapshot, now: float | None = None) -> bool:
        """A snapshot is final once it was built more than RECENT_SNAPSHOT_DAYS
        after T (the DB then holds the epochs before T). One built earlier --
        while an ingest could still add epochs just before T -- is rebuilt
        after RECENT_SNAPSHOT_TTL_S; one that failed, after
        FAILED_SNAPSHOT_RETRY_S. (Audit fix: the test was on wall-clock now,
        so a context built at T + 0.1 d and next asked for at T + 2.5 d was
        kept for good.)"""
        now = time.time() if now is None else now
        age = now - snap.built_at
        if snap.failed:
            return age > FAILED_SNAPSHOT_RETRY_S
        if snap.built_at / pf.DAY_S - snap.T > RECENT_SNAPSHOT_DAYS:
            return False
        return age > RECENT_SNAPSHOT_TTL_S

    def _build_snapshot(self, T: int) -> _Snapshot:
        t0 = time.perf_counter()
        d = self.net.d
        empty = np.zeros((0, d))
        try:
            conn = self._conn()
            weather = pf.snapshot_weather(conn, float(T))
        except Exception as exc:  # noqa: BLE001 -- any DB failure -> isolated
            log.warning("pigat: database unavailable for snapshot %s (%s); isolated mode",
                        T, type(exc).__name__)
            return _Snapshot(T, MODE_ISOLATED if self.net.use_graph else MODE_NO_GRAPH,
                             f"database unavailable: {type(exc).__name__}: {exc}",
                             _reference_weather(T), None, empty,
                             time.perf_counter() - t0, 0.0, time.time(), failed=True)

        def isolated(reason: str, failed: bool = False) -> _Snapshot:
            mode = MODE_ISOLATED if self.net.use_graph else MODE_NO_GRAPH
            return _Snapshot(T, mode, reason, weather, None, empty,
                             time.perf_counter() - t0, 0.0, time.time(), failed=failed)

        if not self.net.use_graph:
            return isolated("artifact is an MLP arm (no graph layers)")
        if not self.context_enabled:
            return isolated("pigat_context disabled")
        snap_drag = pf.DragCache()
        try:
            nodes, _tles = pf.catalog_nodes(conn, float(T), _detector(), drag=snap_drag)
            if len(nodes) == 0:
                return isolated(
                    f"no catalog TLEs with epoch in [T - {pf.CONTEXT_MAX_STALENESS_DAYS:g} d, T)")
            ctx = pf.build_context(nodes, float(T), weather)
            if len(ctx.nodes) == 0:
                return isolated("context selection is empty")
            build_s = time.perf_counter() - t0
            t1 = time.perf_counter()
            h_c = self.net.encode_context(ctx.x, ctx.edge_index, ctx.edge_attr)
            forward_s = time.perf_counter() - t1
        except Exception as exc:  # noqa: BLE001 -- never fail a screening over context
            log.warning("pigat: context build failed for snapshot %s (%s); isolated mode",
                        T, type(exc).__name__)
            return isolated(f"context build failed: {type(exc).__name__}: {exc}", failed=True)
        return _Snapshot(T, MODE_GRAPH, None, weather, ctx, h_c, build_s, forward_s,
                         time.time(), drag=snap_drag)

    def _query_table(self, snap: _Snapshot, tle: ParsedTLE) -> tuple[pf.NodeTable, str]:
        try:
            conn = self._conn()
            if snap.types is None:
                snap.types = pf._object_types(conn)
            return pf.query_nodes(conn, [tle], _detector(), drag=snap.drag,
                                  types=snap.types), "db"
        except (sqlite3.Error, OSError) as exc:  # DB trouble only; a code bug raises
            log.warning("pigat: history lookup failed for %s (%s); node without rates, "
                        "not cached", tle.norad_id, type(exc).__name__)
            rec = pf.tle_record(tle, None, None, _detector(), snap.drag)
            return pf.NodeTable.from_records([rec]), f"unavailable: {type(exc).__name__}"

    def _query(self, tle: ParsedTLE) -> tuple[_Snapshot, _Query]:
        T = pf.snapshot_day(pf.epoch_day(tle.epoch))
        snap = self._snapshot(T)
        key = (tle.line1, tle.line2)
        with _LOCK:
            q = snap.queries.get(key)
            if q is not None:
                snap.queries.move_to_end(key)
                return snap, q
            table, history = self._query_table(snap, tle)
            if snap.mode == MODE_GRAPH:
                qx, qei, qea = pf.link_queries(snap.context, table)
                neighbours = snap.context.nodes.norad[qei[0]].astype(int).tolist()
            else:
                qx = pf.node_features(table, float(T), snap.weather, is_query=True)
                qei = np.zeros((2, 0), np.int64)
                qea = np.zeros((0, len(pf.EDGE_FEATURES)), np.float32)
                neighbours = []
            # L3 only reads h_c at the query's source rows, so pass just those
            # (re-indexed): the same arithmetic per edge, without projecting
            # all ~18k context embeddings for every new query.
            src, inv = np.unique(qei[0], return_inverse=True)
            sub_ei = np.vstack([inv.reshape(-1), qei[1]]).astype(np.int64)
            h_q = self.net.encode_queries(snap.h_c[src], qx, sub_ei, qea)
            q = _Query(h_q=h_q, norad=int(tle.norad_id),
                       regime=uncertainty_regime(float(tle.perigee_alt_km)),
                       n_neighbours=int(qei.shape[1]), neighbours=neighbours,
                       history=history)
            # A query built without its history (a transient DB failure) is
            # served once but not cached: snapshots older than
            # RECENT_SNAPSHOT_DAYS never expire, so caching it would keep the
            # degraded features -- a ~2.5x wider S sigma in the review's test --
            # for the life of the process. The next call retries the DB.
            if history != "db":
                return snap, q
            snap.queries[key] = q
            while len(snap.queries) > QUERY_CACHE_PER_DAY:
                snap.queries.popitem(last=False)
            return snap, q

    def _note(self, snap: _Snapshot, q: _Query) -> dict:
        w = snap.weather
        rec = {
            "norad_id": q.norad,
            "snapshot_day": pf.day_to_date(snap.T).isoformat(),
            "context_mode": snap.mode,
            "calibration_table": self._table_name(snap),
            "n_neighbours": q.n_neighbours,
            "n_context": snap.n_context,
            "weather_day": pf.day_to_date(w.day).isoformat(),
            "weather_carried_days": int(w.carried_days),
            "weather_defaulted": bool(w.defaulted),
            "query_history": q.history,
        }
        if snap.reason:
            rec["isolated_reason"] = snap.reason
        self._recent.append(rec)
        self._served[snap.mode] = self._served.get(snap.mode, 0) + 1
        return rec

    @staticmethod
    def _table_name(snap: _Snapshot) -> str:
        return "conformal_isolated" if snap.mode == MODE_ISOLATED else "conformal"

    # ---------------------------------------------------------- calibration --
    def _tables(self, snap: _Snapshot, regime: str) -> tuple[dict, dict, str]:
        tab = self.art[self._table_name(snap)][self.conformal_set]
        use = conformal_table_regime(tab, regime)    # the trainer's val metrics use it too
        return tab["joint"][use], tab["marginal"][use], use

    def _calibrate(self, mu: np.ndarray, sigma: np.ndarray, qj: dict, qm: dict) -> dict:
        """One age: network (mu, Sigma) -> calibrated band (design 5.1)."""
        S = sigma if self.mean_correction else uncorrected_covariance(sigma, mu)
        S = 0.5 * (S + S.T)
        sd = np.sqrt(np.diagonal(S))
        out: dict = {"spread": True}
        for end, level, z in self._ends:
            key = _level_str(level)
            cov = clip_sigma(scale_sigma(S, float(qj[key]), level), self.floor, self.cap)
            out[f"cov_{end}"] = 0.5 * (cov + cov.T)
            out[end] = np.clip(sd * np.asarray(qm[key], float) / z, self.floor, self.cap)
        if self.mean_correction:
            out["mean_rsw_km"] = np.asarray(mu, float).copy()
        return out

    def _band(self, tle: ParsedTLE, at) -> tuple[dict, _Snapshot, _Query, dict]:
        snap, q = self._query(tle)
        tau = float(tle_age_days(tle.epoch, at))
        dist = self.net.distribution(q.h_q, np.array([tau]))
        qj, qm, used = self._tables(snap, q.regime)
        band = self._calibrate(dist["mu"][0], dist["Sigma"][0], qj, qm)
        band["model"] = "pigat"
        band["context_mode"] = snap.mode
        note = self._note(snap, q)
        note["regime_table"] = used
        return band, snap, q, dist

    # ------------------------------------------------------------ interface --
    def sigma_band_for_tle(self, tle: ParsedTLE, at) -> dict:
        """lo / nominal / hi sigma vectors (marginal, uncorrected set unless the
        mean correction is on) plus cov_lo / cov_nominal / cov_hi (3x3 RSW, km^2)
        and, only with the mean correction, mean_rsw_km. Always spread=True."""
        return self._band(tle, at)[0]

    def sigma_for_tle(self, tle: ParsedTLE, at) -> np.ndarray:
        return self.sigma_band_for_tle(tle, at)["nominal"]

    def quantile_for_tle(self, tle: ParsedTLE, at, level: float) -> np.ndarray:
        """PI-GAT marginal `level` quantile of |position error| (km) in [R, S, W]
        for a real TLE: sqrt(S_kk) * q_marg[r][level][k], clipped as v2 clips."""
        key = _level_str(level)
        snap, q = self._query(tle)
        qj, qm, _ = self._tables(snap, q.regime)
        if key not in qm:
            raise ValueError(f"level {level} was not calibrated -- artifact has {sorted(qm)}")
        tau = float(tle_age_days(tle.epoch, at))
        dist = self.net.distribution(q.h_q, np.array([tau]))
        mu, sig = dist["mu"][0], dist["Sigma"][0]
        S = sig if self.mean_correction else uncorrected_covariance(sig, mu)
        self._note(snap, q)
        return np.clip(np.sqrt(np.diagonal(S)) * np.asarray(qm[key], float),
                       self.floor, self.cap)

    def growth_curve(self, tle: ParsedTLE, max_age_days: float = 10.0, n: int = 60) -> list[dict]:
        """Nominal sigma vs age for one TLE (graph encoded once, head per age)."""
        snap, q = self._query(tle)
        ages = np.linspace(0.0, max_age_days, n)
        dist = self.net.distribution(q.h_q, ages[None, :])
        qj, qm, _ = self._tables(snap, q.regime)
        self._note(snap, q)
        out = []
        for k, a in enumerate(ages):
            s = self._calibrate(dist["mu"][0, k], dist["Sigma"][0, k], qj, qm)["nominal"]
            out.append({"age_days": float(a), "sigma_r_km": float(s[0]),
                        "sigma_s_km": float(s[1]), "sigma_w_km": float(s[2])})
        return out

    def diagnostics_for_tle(self, tle: ParsedTLE, at) -> dict:
        """Everything behind one query, for the explorer route: network mean,
        covariance and correlation, drag latents, the context it saw, and the
        calibrated band it produced."""
        band, snap, q, dist = self._band(tle, at)
        dT, g_free = self.net.drag_latents(q.h_q)
        w = snap.weather
        return {
            "norad_id": q.norad,
            "tle_epoch": tle.epoch.isoformat(),
            "at": at.isoformat() if hasattr(at, "isoformat") else str(at),
            "tau_days": float(tle_age_days(tle.epoch, at)),
            "snapshot_day": pf.day_to_date(snap.T).isoformat(),
            "mode": snap.mode,
            "isolated_reason": snap.reason,
            "calibration_table": self._table_name(snap),
            "conformal_set": self.conformal_set,
            "regime": q.regime,
            "n_neighbours": q.n_neighbours,
            "neighbours": q.neighbours,
            "n_context": snap.n_context,
            "n_context_edges": snap.n_context_edges,
            "context_build_s": round(snap.build_s, 4),
            "context_forward_s": round(snap.forward_s, 4),
            "query_history": q.history,
            "weather": {"day": pf.day_to_date(w.day).isoformat(), "f107": w.f107,
                        "f107_trail81": w.f107_trail81, "ap": w.ap,
                        "carried_days": int(w.carried_days), "defaulted": bool(w.defaulted)},
            "mu_km": dist["mu"][0].tolist(),
            "Sigma_km2": dist["Sigma"][0].tolist(),
            "corr": dist["C"][0].tolist(),
            "sigma_km": dist["sigma"][0].tolist(),
            "dT_K": float(dT[0]),
            "g_free_kmday2": float(g_free[0]),
            "band": {k: (v.tolist() if isinstance(v, np.ndarray) else v)
                     for k, v in band.items()},
        }

    # --------------------------------------- scalar inputs: v2 delegation --
    def quantile_rsw_km(self, level: float, age_days: float, perigee_alt_km: float,
                        ecc: float, bstar: float) -> np.ndarray:
        """Delegated to the v2 quantile model (no TLE -> no graph); see
        `quantile_for_tle` for PI-GAT's own quantile."""
        return self.v2.quantile_rsw_km(level, age_days, perigee_alt_km, ecc, bstar)

    def sigma_rsw_km(self, age_days: float, perigee_alt_km: float, ecc: float,
                     bstar: float) -> np.ndarray:
        """Delegated to the v2 quantile model (no TLE -> no graph)."""
        return self.v2.sigma_rsw_km(age_days, perigee_alt_km, ecc, bstar)

    def sigma_band_rsw_km(self, age_days: float, perigee_alt_km: float, ecc: float,
                          bstar: float) -> dict:
        """Delegated to the v2 quantile model (no TLE -> no graph)."""
        return self.v2.sigma_band_rsw_km(age_days, perigee_alt_km, ecc, bstar)

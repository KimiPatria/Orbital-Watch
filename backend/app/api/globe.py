"""Bulk, columnar payloads for the globe console (the app's landing page).

The console propagates the whole catalogue in the browser, so it can scrub
its scene clock to any moment without a round trip per frame. That needs three
things the row-shaped routes are too heavy for: every current TLE with its
SATCAT class, every screened event, and a modelled uncertainty per object at a
given time. All three are columnar (parallel arrays), which keeps ~19k objects
and ~12k events to a few MB.

Nothing here is a new model or a new estimate: the uncertainty column is the
v2 quantile model's own along-track sigma, evaluated per TLE.
"""
from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from fastapi import APIRouter, HTTPException, Query, Response

from ..astro.propagate import propagate_one, time_grid
from ..astro.tle import parse_tle, tle_age_days
from ..core.config import settings
from ..core.db import get_conn
from ..ml.uncertainty import UncertaintyModel, quantile_model
from ..services import encounter_view, maneuvers, risk_history
from ..services import replay as replay_svc
from .routes import MODEL_MAX_TRAINED_AGE_DAYS, _get_tle, _json_clean, track_uncertainty

router = APIRouter(prefix="/api/globe")

# The same encounter screened twice from different TLEs keeps its pair and
# lands within seconds of the same TCA. A pair meets at most twice per
# revolution (~45 min apart in LEO), so anything inside this gap is a re-screen.
RESCREEN_GAP_S = 600.0

# How far a cleared pass may have moved in time and still be found by the check.
CLEAR_HALF_S = 600.0
CLEAR_STEP_S = 30.0

# One lock for both bulk builds. SQLite hands the GIL back on every row it
# steps, so two of these running at once (a page load asks for both) starve each
# other: ~0.8 s of work took 8 s.
_bulk_lock = threading.RLock()
_catalog_cache: dict = {"key": None, "body": None, "orbits": None}
_sigma_cache: dict = {"key": None, "payload": None}
_events_cache: dict = {"key": None, "body": None}


def _encode(payload: dict) -> bytes:
    """Encoded once and cached: re-encoding megabytes of plain columns through
    FastAPI's model encoder costs more than the query behind them."""
    return json.dumps(payload, separators=(",", ":")).encode()


def _json(body: bytes) -> Response:
    return Response(content=body, media_type="application/json")


def _db_stamp(conn) -> tuple:
    """Changes whenever anything was written to the database (rows here are
    also updated in place, so counts and max ids are not enough)."""
    path = conn.execute("PRAGMA database_list").fetchone()["file"]
    return (path, *(p.stat().st_mtime_ns if p.exists() else 0
                    for p in (Path(path), Path(f"{path}-wal"))))


def parse_at(at: str | None) -> datetime:
    """ISO time query parameter -> aware UTC datetime (default: now)."""
    if at is None:
        return datetime.now(timezone.utc)
    try:
        t = datetime.fromisoformat(at.replace("Z", "+00:00"))
    except ValueError:
        raise HTTPException(422, f"'{at}' is not an ISO 8601 time")
    return t if t.tzinfo else t.replace(tzinfo=timezone.utc)


def _catalog() -> dict:
    """Catalogue payload + parsed orbit scalars, rebuilt only on a new ingest."""
    conn = get_conn()
    head = conn.execute("SELECT COUNT(*) c, MAX(epoch) e FROM tle_current").fetchone()
    stamp = conn.execute("SELECT value FROM meta WHERE key='last_ingest'").fetchone()
    db = conn.execute("PRAGMA database_list").fetchone()["file"]
    key = (db, head["c"], head["e"], stamp["value"] if stamp else None)
    with _bulk_lock:
        if _catalog_cache["key"] == key:
            return _catalog_cache
        cols: dict[str, list] = {k: [] for k in (
            "norad", "name", "line1", "line2", "type", "country", "perigee_km", "apogee_km")}
        orbits = []
        for r in conn.execute(
            """SELECT t.norad_id, t.name, t.line1, t.line2, o.object_type, o.country
               FROM tle_current t LEFT JOIN objects o ON o.norad_id = t.norad_id
               ORDER BY t.norad_id"""
        ):
            try:
                tle = parse_tle(r["line1"], r["line2"])
            except Exception:  # noqa: BLE001 -- one unparseable TLE must not cost the catalogue
                continue
            cols["norad"].append(r["norad_id"])
            cols["name"].append(r["name"] or str(r["norad_id"]))
            cols["line1"].append(r["line1"])
            cols["line2"].append(r["line2"])
            cols["type"].append(r["object_type"] or "UNK")
            cols["country"].append(r["country"] or "")
            cols["perigee_km"].append(round(tle.perigee_alt_km, 1))
            cols["apogee_km"].append(round(tle.apogee_alt_km, 1))
            orbits.append((tle.epoch, tle.perigee_alt_km, tle.ecc, tle.bstar))
        payload = {
            "count": len(orbits),
            "epoch_max": max((o[0] for o in orbits), default=None),
            "last_ingest": key[3],
            **cols,
        }
        if payload["epoch_max"] is not None:
            payload["epoch_max"] = payload["epoch_max"].isoformat()
        _catalog_cache.update(key=key, body=_encode(payload), orbits=orbits)
        return _catalog_cache


@router.get("/catalog")
def globe_catalog() -> Response:
    """Every current TLE with its SATCAT class, columnar."""
    return _json(_catalog()["body"])


@router.get("/sigma")
def globe_sigma(at: str | None = None) -> dict:
    """Modelled 1-sigma along-track position error (km) for every catalogue
    object at `at`, in `/globe/catalog` order. Null where the TLE is older than
    the ages the model was fitted on, or newer than `at` (no forecast to score).

    Always the v2 quantile model: it needs four orbit scalars per object, so
    the whole catalogue takes a second. PI-GAT is per-object, on selection."""
    t = parse_at(at).replace(minute=0, second=0, microsecond=0)
    cat = _catalog()
    key = (cat["key"], t)
    if _sigma_cache["key"] != key:
        model = quantile_model()
        out: list[float | None] = []
        floor = float(np.broadcast_to(model.floor, 3)[1])
        for epoch, perigee, ecc, bstar in cat["orbits"]:
            age = tle_age_days(epoch, t)
            s = None
            if 0.0 <= age <= MODEL_MAX_TRAINED_AGE_DAYS:
                s = float(model.sigma_rsw_km(age, perigee, ecc, bstar)[1])
                if s <= floor * 1.001:  # clipped: an orbit the model cannot describe
                    s = None
            out.append(None if s is None else round(s, 2))
        _sigma_cache.update(key=key, payload={
            "at": t.isoformat(), "model": "v2", "component": "along-track",
            "sigma_s_km": out,
        })
    return _sigma_cache["payload"]


@router.get("/uncertainty")
def globe_uncertainty(
    ids: str = Query(description="comma-separated NORAD ids"),
    at: str | None = None,
) -> dict:
    """The served model's nominal RSW covariance for a few objects at `at` --
    what the ellipsoids riding the watchlist are drawn from."""
    t = parse_at(at)
    conn = get_conn()
    umodel = UncertaintyModel()
    out = {}
    for raw in ids.split(","):
        try:
            norad = int(raw)
        except ValueError:
            continue
        tle = _get_tle(conn, norad)
        if tle is not None:
            out[norad] = track_uncertainty(umodel, tle, t)
    return _json_clean({
        "at": t.isoformat(),
        "model": umodel.provenance.get("model", "quantile"),
        "objects": out,
    })


@router.get("/events")
def globe_events() -> Response:
    """Every screened conjunction, columnar, oldest TCA first.

    `superseded` marks a row whose encounter was screened again later from
    fresher TLEs: the console hides it and shows the latest screening, with
    `screenings` counting how many times the encounter was seen. `cleared`
    marks a pass a later run covered and no longer finds (see `_cleared`).
    `coverage` is the time actually screened, so that an empty stretch can be
    told from one nobody looked at."""
    conn = get_conn()
    with _bulk_lock:
        key = _db_stamp(conn)
        if _events_cache["key"] != key:
            _events_cache.update(key=key, body=_encode(_build_events(conn)))
        return _json(_events_cache["body"])


def _build_events(conn) -> dict:
    rows = conn.execute(
        """SELECT c.id, c.run_id, c.asset_norad, c.object_norad, c.tca, c.miss_km, c.rel_speed_kms,
                  c.pc, c.pc_lo, c.pc_hi, c.alerted,
                  COALESCE(a.name, w.label) AS asset_name,
                  o.name AS object_name, o.object_type,
                  json_extract(c.geometry, '$.asset_r_teme[0]') AS x,
                  json_extract(c.geometry, '$.asset_r_teme[1]') AS y,
                  json_extract(c.geometry, '$.asset_r_teme[2]') AS z
           FROM conjunctions c
           LEFT JOIN objects a ON a.norad_id = c.asset_norad
           LEFT JOIN objects o ON o.norad_id = c.object_norad
           LEFT JOIN watchlist w ON w.norad_id = c.asset_norad
           ORDER BY c.asset_norad, c.object_norad, c.tca, c.id"""
    ).fetchall()

    groups: list[list[tuple]] = []
    prev = None
    for r in rows:
        t = _unix(r["tca"])
        pair = (r["asset_norad"], r["object_norad"])
        if prev is not None and prev[0] == pair and t - prev[1] <= RESCREEN_GAP_S:
            groups[-1].append((r, t))
        else:
            groups.append([(r, t)])
        prev = (pair, t)

    flat = []
    for g in groups:
        latest = max(r["id"] for r, _ in g)
        flat.extend((r, t, r["id"] != latest, len(g)) for r, t in g)
    flat.sort(key=lambda x: x[1])
    runs = _run_spans(conn)
    cleared = _cleared(conn, [(r, t) for r, t, old, _ in flat if not old], runs)

    out: dict[str, list] = {k: [] for k in (
        "id", "asset", "object", "tca", "miss_km", "rel_speed_kms", "pc", "pc_lo", "pc_hi",
        "alerted", "asset_name", "object_name", "object_type", "r", "superseded", "screenings",
        "cleared")}
    for r, t, superseded, n in flat:
        out["id"].append(r["id"])
        out["asset"].append(r["asset_norad"])
        out["object"].append(r["object_norad"])
        out["tca"].append(round(t, 3))
        out["miss_km"].append(r["miss_km"])
        out["rel_speed_kms"].append(r["rel_speed_kms"])
        out["pc"].append(r["pc"])
        out["pc_lo"].append(r["pc_lo"])
        out["pc_hi"].append(r["pc_hi"])
        out["alerted"].append(r["alerted"])
        out["asset_name"].append(r["asset_name"])
        out["object_name"].append(r["object_name"])
        out["object_type"].append(r["object_type"])
        # where the asset was at TCA (TEME km), as screened: the marker's place
        out["r"].append([round(r["x"]), round(r["y"]), round(r["z"])] if r["x"] is not None else None)
        out["superseded"].append(superseded)
        out["screenings"].append(n)
        out["cleared"].append(r["id"] in cleared)
    out["coverage"] = _merge([(a, b) for _, a, b in runs])
    return out


def _run_spans(conn) -> list[tuple[int, float, float]]:
    """(run id, start, end) of the time each screening run covered, Unix s.
    The horizon is a setting that has changed, so the end is the last event found."""
    return [
        (r["id"], _unix(r["started_at"]), _unix(r["last"]))
        for r in conn.execute(
            """SELECT s.id, s.started_at, MAX(c.tca) AS last FROM screening_runs s
               JOIN conjunctions c ON c.run_id = s.id WHERE s.status='done' GROUP BY s.id""")
    ]


def _unix(iso: str) -> float:
    t = datetime.fromisoformat(iso)
    return (t if t.tzinfo else t.replace(tzinfo=timezone.utc)).timestamp()


def _merge(spans: list[tuple[float, float]]) -> list[list[float]]:
    out: list[list[float]] = []
    for a, b in sorted(spans):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


# (event id, run id) -> was it cleared; a stored TLE never changes, so neither does this
_cleared_memo: dict[tuple, bool] = {}


def _cleared(conn, live: list[tuple], runs: list[tuple[int, float, float]]) -> set[int]:
    """Events a later screening looked for and did not find.

    Screening only ever adds rows, so a pass that fresher TLEs moved a hundred
    kilometres apart keeps its old alert for good. Not being found again is not
    proof (a re-found pass on the same whole second is dropped as a duplicate),
    so the pair is re-propagated from the TLEs that later run had, and cleared
    only when it no longer comes within the screening threshold."""
    db = conn.execute("PRAGMA database_list").fetchone()["file"]
    out: set[int] = set()
    tles: dict[tuple, object] = {}

    def tle_at(norad: int, when: datetime):
        key = (norad, when)
        if key not in tles:
            r = conn.execute(
                "SELECT line1, line2 FROM tle_history WHERE norad_id=? AND epoch<=?"
                " ORDER BY epoch DESC LIMIT 1", (norad, when.isoformat())).fetchone()
            tles[key] = parse_tle(r["line1"], r["line2"]) if r else None
        return tles[key]

    for row, t in live:
        later = [(i, a) for i, a, b in runs if i > (row["run_id"] or 0) and a <= t <= b]
        if not later:
            continue
        run_id, started = max(later)
        key = (db, row["id"], run_id)
        if key not in _cleared_memo:
            at = datetime.fromtimestamp(started, timezone.utc)
            a, b = tle_at(row["asset_norad"], at), tle_at(row["object_norad"], at)
            gone = False
            if a is not None and b is not None:
                t0 = datetime.fromtimestamp(t - CLEAR_HALF_S, timezone.utc)
                jd, fr, _ = time_grid(t0, 2 * CLEAR_HALF_S, CLEAR_STEP_S)
                ea, ra, va = propagate_one(a.satrec, jd, fr)
                eb, rb, vb = propagate_one(b.satrec, jd, fr)
                if not (ea.any() or eb.any()):
                    # straight-line relative motion between samples: ~1 km off over 15 s
                    dr, dv = rb - ra, vb - va
                    tau = -np.einsum("ij,ij->i", dr, dv) / np.maximum(np.einsum("ij,ij->i", dv, dv), 1e-12)
                    tau = np.clip(tau, -CLEAR_STEP_S / 2, CLEAR_STEP_S / 2)
                    miss = np.linalg.norm(dr + dv * tau[:, None], axis=1).min()
                    gone = bool(miss > settings.screen_threshold_km)
            _cleared_memo[key] = gone
        if _cleared_memo[key]:
            out.add(row["id"])
    return out


@router.get("/replay/{scenario_id}/encounter")
def replay_encounter(scenario_id: str, as_of: str | None = None) -> dict:
    """The archival encounter as it was predicted at `as_of` (default: the last
    TLE update before the event): the TLE pair in force at that moment, and
    both uncertainty models evaluated at the closest approach it predicts.

    Same archival TLEs and the same search as the stored replay points;
    tagged historical_replay like everything else in that feature."""
    sc = replay_svc.SCENARIOS.get(scenario_id)
    if sc is None:
        raise HTTPException(404, "unknown replay scenario")
    at = parse_at(as_of) if as_of else sc.outcome_utc
    found = replay_svc.encounter_as_of(get_conn(), sc, at)
    if found is None:
        raise HTTPException(409, "no archival TLE pair cached for this time: run the replay first")
    primary, secondary, tca, hbr_km = found
    tca = encounter_view.refine_tca(primary, secondary, tca)
    return _json_clean({
        "scenario": scenario_id,
        "as_of": at.isoformat(),
        "data_source": "historical_replay",
        "tle_source": "archive",
        "pair": encounter_view.pair_tles(primary, secondary),
        "uncertainty": encounter_view.uncertainty_at_tca(
            primary, secondary, tca, hbr_km, encounter_view.default_models()),
    })


@router.get("/maneuvers/{norad}")
def globe_maneuvers(norad: int) -> dict:
    """Burn timeline of one object from the sequence detector (docs/maneuver.md)."""
    return maneuvers.payload(get_conn(), norad)


@router.get("/events/{event_id}/maneuvers")
def event_maneuvers(event_id: int) -> list[dict]:
    """Whether either object burned around the TLE it was screened with."""
    conn = get_conn()
    row = conn.execute("SELECT * FROM conjunctions WHERE id=?", (event_id,)).fetchone()
    if row is None:
        raise HTTPException(404, "unknown conjunction")
    return maneuvers.for_event(conn, row)


@router.get("/events/{event_id}/outlook")
def event_outlook(event_id: int) -> dict:
    """Forecast of the pass's final collision probability (docs/risk-forecast.md)."""
    conn = get_conn()
    row = conn.execute("SELECT * FROM conjunctions WHERE id=?", (event_id,)).fetchone()
    if row is None:
        raise HTTPException(404, "unknown conjunction")
    return _json_clean(risk_history.event_outlook(conn, row))

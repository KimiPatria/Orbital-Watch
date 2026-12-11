"""Historical replay / backtest: rerun the screening pipeline against
archival TLEs to show what it *would* have reported ahead of a known event.

This is a new ingestion source, not new physics: each replay checkpoint
feeds a historical TLE pair through the exact same refine → uncertainty →
Pc chain the live screening uses (imported unmodified from screening.py),
with the frozen ML artifacts as-is. Nothing here retrains or tunes on
historical data.

Data path, in priority order:
1. replay_tles (SQLite) — already cached, no network.
2. data/replay/<scenario>_<norad>.tle — committed 3LE snapshots, so the
   demo reproduces without a Space-Track account or any API request. A new
   scenario needs its snapshot added by hand (e.g. extracted from Space-Track's
   yearly bulk zips); this module never queries Space-Track.

Archival TLEs live in their own table on purpose: tle_history is the
training corpus, and replay-era data must never leak into model training.
"""
from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

import numpy as np

from ..astro.propagate import propagate_one, time_grid
from ..astro.tle import ParsedTLE, parse_tle, parse_tle_text, tle_age_days
from ..core import events
from ..core.config import DATA_DIR, settings
from ..core.db import get_conn, tx
from ..ml.anomaly import ManeuverDetector
from ..ml.uncertainty import UncertaintyModel
# Same code path as live screening — imported, not copied, so replay and
# live results can never drift apart.
from .screening import _build_event, _refine_window

ProgressCb = Callable[[str], None]

REPLAY_DIR = DATA_DIR / "replay"

# Half-width of the TCA search window around the known event time. Wide
# enough that even month-old TLEs (along-track errors of hundreds of km,
# i.e. tens of seconds of timing error) keep the encounter in view.
SEARCH_HALF_S = 45 * 60.0


@dataclass(frozen=True)
class Scenario:
    id: str
    title: str
    primary_norad: int
    primary_name: str
    secondary_norad: int
    secondary_name: str
    outcome_utc: datetime      # when the real event happened
    outcome: str               # e.g. "collision"
    outcome_note: str
    window_days: int = 30
    # Where the archival TLEs came from, stored on every replay_tles row. It
    # decides whether the scenario may be published: Space-Track's user
    # agreement does not allow redistributing its data (scripts/export_static.py).
    tle_source: str = "spacetrack_gp_history"
    tle_source_label: str = "Space-Track GP history"


# TLE sources whose data may be served to the public site.
PUBLISHABLE_SOURCES = frozenset({"celestrak"})


SCENARIOS: dict[str, Scenario] = {
    s.id: s
    for s in [
        Scenario(
            id="iridium33-cosmos2251",
            title="Iridium 33 / Cosmos 2251",
            primary_norad=24946,
            primary_name="IRIDIUM 33",
            secondary_norad=22675,
            secondary_name="COSMOS 2251",
            outcome_utc=datetime(2009, 2, 10, 16, 56, 0, tzinfo=timezone.utc),
            outcome="collision",
            outcome_note=(
                "First accidental collision between two intact satellites: "
                "an active Iridium communications satellite and a defunct "
                "Russian military comsat struck at ~11.6 km/s, 789 km over "
                "Siberia, producing ~2,300 tracked fragments."
            ),
            window_days=30,
        ),
        # Not a collision: a case study for the two uncertainty models. The
        # README's encounter-plane figure (I.3) is this pass. Live event ids
        # do not survive a database rebuild, so it lives here, from TLEs this
        # pipeline collected from CelesTrak (data/replay/flock4g15-*.tle).
        Scenario(
            id="flock4g15-starlink6194",
            title="FLOCK 4G-15 / STARLINK-6194",
            primary_norad=62678,
            primary_name="FLOCK 4G-15",
            secondary_norad=57077,
            secondary_name="STARLINK-6194",
            # the closest approach the last screening predicted, not an observation
            outcome_utc=datetime(2026, 7, 29, 16, 16, 39, tzinfo=timezone.utc),
            outcome="close approach",
            outcome_note=(
                "A predicted 1.18 km miss at 10.8 km/s between an Earth-imaging "
                "cubesat and a Starlink satellite, screened from public TLEs on "
                "2026-07-27. No collision was reported. It is kept as a case study "
                "because the two uncertainty models disagree about it by about 12x."
            ),
            window_days=15,
            tle_source="celestrak",
            tle_source_label="CelesTrak GP, collected by this pipeline",
        ),
    ]
}

_run_lock = threading.Lock()


def is_running() -> bool:
    return _run_lock.locked()


def _flat_file(scenario: Scenario, norad_id: int) -> Path:
    return REPLAY_DIR / f"{scenario.id}_{norad_id}.tle"


def _cached_count(conn, scenario_id: str, norad_id: int) -> int:
    row = conn.execute(
        "SELECT COUNT(*) c FROM replay_tles WHERE scenario_id=? AND norad_id=?",
        (scenario_id, norad_id),
    ).fetchone()
    return row["c"]


def _store_tles(scenario: Scenario, norad_id: int, text: str) -> int:
    """Parse 3LE text and cache the window's pre-event TLEs in SQLite."""
    window_start = scenario.outcome_utc - timedelta(days=scenario.window_days)
    tles = [
        t for t in parse_tle_text(text)
        if t.norad_id == norad_id and window_start <= t.epoch <= scenario.outcome_utc
    ]
    now = datetime.now(timezone.utc).isoformat()
    with tx() as c:
        c.executemany(
            "INSERT OR IGNORE INTO replay_tles"
            " (scenario_id, norad_id, epoch, line1, line2, source, fetched_at)"
            " VALUES (?,?,?,?,?,?,?)",
            [
                (scenario.id, norad_id, t.epoch.isoformat(), t.line1, t.line2,
                 scenario.tle_source, now)
                for t in tles
            ],
        )
    return len(tles)


def ensure_scenario_tles(scenario: Scenario, progress: ProgressCb = lambda m: None) -> dict:
    """Make sure both objects' archival TLEs are cached locally, loading them
    from the committed flat-file snapshot when the DB doesn't have them yet.
    Never queries Space-Track."""
    conn = get_conn()
    counts: dict[int, int] = {}
    for norad in (scenario.primary_norad, scenario.secondary_norad):
        n = _cached_count(conn, scenario.id, norad)
        if n:
            counts[norad] = n
            continue
        path = _flat_file(scenario, norad)
        if not path.exists():
            raise RuntimeError(
                f"no archival TLE snapshot for {norad}: expected {path}. "
                "Replay never queries Space-Track; add a 3LE snapshot "
                "(e.g. extracted from their yearly bulk zip) at that path."
            )
        progress(f"loading cached archival TLEs for {norad} from {path.name}")
        counts[norad] = _store_tles(scenario, norad, path.read_text())
        progress(f"cached {counts[norad]} archival TLEs for {norad}")
    return counts


def _load_cached(conn, scenario: Scenario) -> tuple[list[ParsedTLE], list[ParsedTLE]]:
    rows = conn.execute(
        "SELECT norad_id, line1, line2 FROM replay_tles WHERE scenario_id=? ORDER BY epoch",
        (scenario.id,),
    ).fetchall()
    primary: list[ParsedTLE] = []
    secondary: list[ParsedTLE] = []
    for r in rows:
        name = (scenario.primary_name if r["norad_id"] == scenario.primary_norad
                else scenario.secondary_name)
        try:
            tle = parse_tle(r["line1"], r["line2"], name)
        except Exception:
            continue
        (primary if r["norad_id"] == scenario.primary_norad else secondary).append(tle)
    return primary, secondary


def _latest_before(tles: list[ParsedTLE], at: datetime) -> ParsedTLE | None:
    """Newest TLE with epoch <= at (input sorted by epoch ascending)."""
    best = None
    for t in tles:
        if t.epoch > at:
            break
        best = t
    return best


def _closest_approach(primary: ParsedTLE, secondary: ParsedTLE, around: datetime) -> datetime | None:
    """TCA of the pair near `around`: coarse grid, then the screening refine."""
    start = around - timedelta(seconds=SEARCH_HALF_S)
    jd, fr, dts = time_grid(start, 2 * SEARCH_HALF_S, settings.coarse_step_s)
    e1, r1, _ = propagate_one(primary.satrec, jd, fr)
    e2, r2, _ = propagate_one(secondary.satrec, jd, fr)
    ok = (e1 == 0) & (e2 == 0)
    if not ok.any():
        return None
    d = np.linalg.norm(r2 - r1, axis=1)
    d[~ok] = np.inf
    i = int(np.argmin(d))
    if not np.isfinite(d[i]):
        return None
    refined = _refine_window(primary, secondary, dts[i])
    return refined[0] if refined else None


def encounter_as_of(conn, scenario: Scenario, as_of: datetime):
    """(primary, secondary, tca, hbr_km) as predicted from the TLEs in force at
    `as_of`, or None when no archival pair is cached for it."""
    primary_tles, secondary_tles = _load_cached(conn, scenario)
    p, s = _latest_before(primary_tles, as_of), _latest_before(secondary_tles, as_of)
    if p is None or s is None:
        return None
    tca = _closest_approach(p, s, scenario.outcome_utc)
    if tca is None:
        return None
    # both objects were intact satellites; same default HBR the screening uses
    return p, s, tca, 2 * settings.hbr_payload_m / 1000.0


def _predict_encounter(
    conn, umodel: UncertaintyModel, asset_row: dict,
    primary: ParsedTLE, secondary: ParsedTLE, around: datetime,
) -> dict | None:
    """Locate the pair's closest approach near the known event time, then
    hand off to the unmodified screening refine + Pc chain."""
    tca = _closest_approach(primary, secondary, around)
    if tca is None:
        return None
    return _build_event(conn, umodel, asset_row, primary, secondary, tca)


def run_replay(scenario_id: str, progress: ProgressCb = lambda m: None) -> dict:
    """Recompute the full lead-up time series for one scenario: at every
    point a new TLE became available, screen the pair exactly as the live
    path would have, and store the miss/Pc evolution."""
    scenario = SCENARIOS[scenario_id]
    counts = ensure_scenario_tles(scenario, progress)

    conn = get_conn()
    primary_tles, secondary_tles = _load_cached(conn, scenario)
    if not primary_tles or not secondary_tles:
        raise RuntimeError(
            f"no archival TLEs cached for scenario '{scenario_id}' — "
            "drop 3LE snapshots into data/replay/"
        )

    umodel = UncertaintyModel()
    asset_row = {"norad_id": scenario.primary_norad,
                 "label": scenario.primary_name, "hbr_m": None}

    # One checkpoint per TLE update for either object: the moments the
    # prediction would actually have changed.
    checkpoints = sorted(
        {t.epoch for t in primary_tles} | {t.epoch for t in secondary_tles}
    )
    progress(f"replaying {len(checkpoints)} TLE updates through the screening chain")

    computed_at = datetime.now(timezone.utc).isoformat()
    rows = []
    for k, as_of in enumerate(checkpoints):
        p = _latest_before(primary_tles, as_of)
        s = _latest_before(secondary_tles, as_of)
        if p is None or s is None:
            continue  # one object has no data yet at this point in time
        ev = _predict_encounter(conn, umodel, asset_row, p, s, scenario.outcome_utc)
        if ev is None:
            continue
        rows.append((
            scenario.id, as_of.isoformat(), ev["tca"], ev["miss_km"],
            ev["rel_speed_kms"], ev["pc"], ev["sigma_asset"], ev["sigma_object"],
            tle_age_days(p.epoch, as_of), tle_age_days(s.epoch, as_of),
            ev["geometry"], "historical_replay", computed_at,
        ))
        if (k + 1) % 40 == 0:
            progress(f"replayed {k + 1}/{len(checkpoints)} checkpoints")

    with tx() as c:
        c.execute("DELETE FROM replay_points WHERE scenario_id=?", (scenario.id,))
        c.executemany(
            "INSERT INTO replay_points (scenario_id, as_of, tca, miss_km,"
            " rel_speed_kms, pc, sigma_primary, sigma_secondary,"
            " primary_age_days, secondary_age_days, geometry, data_source,"
            " computed_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            rows,
        )
    return {"scenario": scenario_id, "tles": {str(k): v for k, v in counts.items()},
            "points": len(rows)}


def run_replay_published(scenario_id: str) -> None:
    """Background-thread entry point: serialize runs and narrate progress on
    the event bus (same pattern as the live pipeline)."""
    if not _run_lock.acquire(blocking=False):
        raise RuntimeError("replay already running")
    try:
        pub = lambda m, **kw: events.publish("replay", m, **kw)  # noqa: E731
        pub(f"replay started: {scenario_id}")
        result = run_replay(scenario_id, progress=pub)
        events.publish("idle", f"replay done: {result['points']} checkpoints",
                       result=result)
    except Exception as exc:
        events.publish("replay", f"FAILED: {exc}", error=True)
        events.publish("idle", "replay failed")
    finally:
        _run_lock.release()


def anomaly_summary(conn, scenario: Scenario) -> list[dict]:
    """Run the frozen maneuver detector over each object's archival TLE
    series — answers "did either object maneuver in the lead-up?". Pure
    inference on cached data, cheap enough to compute per request."""
    detector = ManeuverDetector()
    primary_tles, secondary_tles = _load_cached(conn, scenario)
    out = []
    for norad, name, tles in (
        (scenario.primary_norad, scenario.primary_name, primary_tles),
        (scenario.secondary_norad, scenario.secondary_name, secondary_tles),
    ):
        results = detector.scan_series(tles)
        flags = [
            {"epoch": r["epoch"], "score": round(r["score"], 2), "kind": r["kind"]}
            for r in results if r["flag"]
        ]
        out.append({
            "norad_id": norad,
            "name": name,
            "pairs_scored": len(results),
            "max_score": round(max((r["score"] for r in results), default=0.0), 2),
            "threshold": detector.threshold,
            "flags": flags,
            "data_source": "historical_replay",
        })
    return out


def scenario_status(conn, scenario: Scenario) -> dict:
    """Serializable scenario descriptor + cache/result state for the API."""
    pts = conn.execute(
        "SELECT COUNT(*) c, MAX(computed_at) at FROM replay_points WHERE scenario_id=?",
        (scenario.id,),
    ).fetchone()
    return {
        "id": scenario.id,
        "title": scenario.title,
        "primary": {"norad_id": scenario.primary_norad, "name": scenario.primary_name},
        "secondary": {"norad_id": scenario.secondary_norad, "name": scenario.secondary_name},
        "outcome": scenario.outcome,
        "outcome_utc": scenario.outcome_utc.isoformat(),
        "outcome_note": scenario.outcome_note,
        "window_days": scenario.window_days,
        "tle_source": scenario.tle_source,
        "tle_source_label": scenario.tle_source_label,
        "cached_tles": {
            "primary": _cached_count(conn, scenario.id, scenario.primary_norad),
            "secondary": _cached_count(conn, scenario.id, scenario.secondary_norad),
        },
        "points": pts["c"],
        "computed_at": pts["at"],
        "data_source": "historical_replay",
    }

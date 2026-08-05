"""SQLite storage layer. Plain sqlite3 with WAL — no ORM, the schema is
small and every query is explicit. All timestamps are stored as ISO-8601
UTC strings; all distances in km unless a column name says otherwise."""
from __future__ import annotations

import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path

from .config import settings

_local = threading.local()

SCHEMA = """
CREATE TABLE IF NOT EXISTS objects (
    norad_id     INTEGER PRIMARY KEY,
    name         TEXT,
    intl_des     TEXT,
    object_type  TEXT,          -- PAY / R/B / DEB / UNK
    country      TEXT,
    launch_date  TEXT,
    decay_date   TEXT,
    rcs_size     TEXT,          -- SMALL / MEDIUM / LARGE
    period_min   REAL,
    inclination  REAL,
    apogee_km    REAL,
    perigee_km   REAL
);

-- Every TLE ever seen, keyed by (norad, epoch). This table doubles as the
-- training corpus for the uncertainty and maneuver models.
CREATE TABLE IF NOT EXISTS tle_history (
    norad_id   INTEGER NOT NULL,
    epoch      TEXT    NOT NULL,
    line1      TEXT    NOT NULL,
    line2      TEXT    NOT NULL,
    source     TEXT    NOT NULL DEFAULT 'celestrak',
    fetched_at TEXT    NOT NULL,
    PRIMARY KEY (norad_id, epoch)
);
CREATE INDEX IF NOT EXISTS idx_tle_hist_norad ON tle_history (norad_id, epoch);

-- Latest TLE per object, replaced wholesale on each ingest.
CREATE TABLE IF NOT EXISTS tle_current (
    norad_id INTEGER PRIMARY KEY,
    name     TEXT,
    epoch    TEXT NOT NULL,
    line1    TEXT NOT NULL,
    line2    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS watchlist (
    norad_id INTEGER PRIMARY KEY,
    label    TEXT,
    hbr_m    REAL,              -- override hard-body radius; NULL = by type
    added_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS screening_runs (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at    TEXT NOT NULL,
    finished_at   TEXT,
    status        TEXT NOT NULL DEFAULT 'running',  -- running/done/failed
    assets        INTEGER,
    catalog_size  INTEGER,
    candidates    INTEGER,
    events_found  INTEGER,
    detail        TEXT
);

CREATE TABLE IF NOT EXISTS conjunctions (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id         INTEGER REFERENCES screening_runs(id),
    asset_norad    INTEGER NOT NULL,
    object_norad   INTEGER NOT NULL,
    tca            TEXT NOT NULL,
    miss_km        REAL NOT NULL,
    rel_speed_kms  REAL NOT NULL,
    pc             REAL,
    -- Pc re-evaluated at each end of the uncertainty model's calibrated band.
    -- Null for rows screened before the model could express a band (a v1
    -- artifact), which is not the same as a band of zero width.
    pc_lo          REAL,
    pc_hi          REAL,
    -- modeled 1-sigma position uncertainty (km) in each object's RSW frame
    sigma_asset    TEXT,        -- JSON [sR, sS, sW]
    sigma_object   TEXT,        -- JSON [sR, sS, sW]
    geometry       TEXT,        -- JSON: rel pos/vel at TCA, asset RSW frame, states
    hbr_m          REAL,
    alerted        INTEGER NOT NULL DEFAULT 0,
    created_at     TEXT NOT NULL,
    UNIQUE (asset_norad, object_norad, tca)
);
CREATE INDEX IF NOT EXISTS idx_conj_asset ON conjunctions (asset_norad, tca);

CREATE TABLE IF NOT EXISTS anomalies (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    norad_id    INTEGER NOT NULL,
    epoch       TEXT NOT NULL,       -- epoch of the TLE after the jump
    prev_epoch  TEXT NOT NULL,
    score       REAL NOT NULL,
    kind        TEXT,                -- maneuver / decay-anomaly / unknown
    features    TEXT,                -- JSON of per-feature robust z-scores
    detected_at TEXT NOT NULL,
    UNIQUE (norad_id, epoch)
);

-- Archival TLEs for historical replay scenarios. Deliberately separate
-- from tle_history: that table is the training corpus, and replay data
-- (e.g. 2009-era TLEs) must never leak into model training.
CREATE TABLE IF NOT EXISTS replay_tles (
    scenario_id TEXT    NOT NULL,
    norad_id    INTEGER NOT NULL,
    epoch       TEXT    NOT NULL,
    line1       TEXT    NOT NULL,
    line2       TEXT    NOT NULL,
    source      TEXT    NOT NULL DEFAULT 'spacetrack_gp_history',
    fetched_at  TEXT    NOT NULL,
    PRIMARY KEY (scenario_id, norad_id, epoch)
);

-- Computed replay time series: one row per as-of checkpoint (each time a
-- new TLE became available in the lead-up window). Same fields the live
-- screening path produces, tagged data_source='historical_replay'.
CREATE TABLE IF NOT EXISTS replay_points (
    scenario_id     TEXT NOT NULL,
    as_of           TEXT NOT NULL,   -- epoch of the TLE update that triggered this point
    tca             TEXT NOT NULL,
    miss_km         REAL NOT NULL,
    rel_speed_kms   REAL NOT NULL,
    pc              REAL,
    sigma_primary   TEXT,            -- JSON [sR, sS, sW] km
    sigma_secondary TEXT,
    primary_age_days   REAL,
    secondary_age_days REAL,
    geometry        TEXT,            -- JSON, same shape as conjunctions.geometry
    data_source     TEXT NOT NULL DEFAULT 'historical_replay',
    computed_at     TEXT NOT NULL,
    PRIMARY KEY (scenario_id, as_of)
);

-- Daily space weather (CelesTrak). Observed history plus their 45-day
-- forecast, distinguished by data_type. Two consumers by design: the
-- atmosphere model behind drag-campaign planning, and (on the roadmap)
-- drag-error features for the uncertainty model — hence a shared table
-- rather than something buried in the planner.
CREATE TABLE IF NOT EXISTS space_weather (
    day         TEXT PRIMARY KEY,   -- YYYY-MM-DD (UTC)
    f107_obs    REAL,               -- daily 10.7 cm solar flux, sfu
    f107_adj    REAL,               -- adjusted to 1 AU
    f107_c81    REAL,               -- 81-day centered mean (the smoothed driver)
    ap_avg      REAL,               -- daily average planetary Ap index
    kp_sum      REAL,
    data_type   TEXT,               -- OBS / INT / PRD / PRM  (measured vs forecast)
    fetched_at  TEXT NOT NULL
);

-- Differential-drag avoidance campaigns. One row per planning attempt
-- against one conjunction. A refusal ("no feasible plan") is a normal,
-- persisted result, not an error — status says which.
-- Everything here is data_source='campaign_plan': a planned counterfactual
-- trajectory, never a measured one.
CREATE TABLE IF NOT EXISTS campaigns (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    conjunction_id   INTEGER NOT NULL REFERENCES conjunctions(id),
    asset_norad      INTEGER NOT NULL,
    plan_id          INTEGER NOT NULL,   -- monotonic per asset; uplink replay protection
    status           TEXT NOT NULL,      -- certified / infeasible / not_steerable
    reason           TEXT,               -- why, when not certified
    planned_at       TEXT NOT NULL,
    decision_by      TEXT,               -- latest start that still certifies (UTC)
    lead_hours       REAL,               -- lead time from planning to TCA
    schedule         TEXT,               -- JSON: segments [{start,end,area_m2,...}]
    displacement_km  REAL,               -- predicted along-track shift at TCA
    displacement_sigma_km REAL,          -- 1-sigma on that prediction
    pc_before        REAL,
    pc_after         REAL,               -- nominal recomputed Pc
    pc_after_pessimistic REAL,           -- Pc at (displacement - k*sigma)
    miss_before_km   REAL,
    miss_after_km    REAL,
    tca_after        TEXT,               -- shifting the asset moves TCA too
    detail           TEXT,               -- JSON: timeline, drag authority, provenance
    data_source      TEXT NOT NULL DEFAULT 'campaign_plan',
    UNIQUE (conjunction_id, plan_id)
);
CREATE INDEX IF NOT EXISTS idx_campaign_conj ON campaigns (conjunction_id);

CREATE TABLE IF NOT EXISTS briefings (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    conjunction_id INTEGER REFERENCES conjunctions(id),
    created_at     TEXT NOT NULL,
    mode           TEXT NOT NULL,    -- llm / template
    model          TEXT,
    content_md     TEXT NOT NULL
);

-- One row per UTC day; enforces the hard LLM call cap.
CREATE TABLE IF NOT EXISTS llm_usage (
    day   TEXT PRIMARY KEY,
    calls INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT
);
"""


# Columns added after the first release. `CREATE TABLE IF NOT EXISTS` silently
# does nothing on an existing database, so a new column needs an explicit
# ALTER. Applied by name against PRAGMA table_info, so re-running is a no-op
# and an existing database is upgraded in place rather than rebuilt.
ADDED_COLUMNS = [
    ("conjunctions", "pc_lo", "REAL"),
    ("conjunctions", "pc_hi", "REAL"),
]


def _apply_added_columns(conn: sqlite3.Connection) -> None:
    for table, column, decl in ADDED_COLUMNS:
        cols = {r["name"] for r in conn.execute(f"PRAGMA table_info({table})")}
        if cols and column not in cols:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {decl}")
    conn.commit()


def get_conn(db_path: Path | None = None) -> sqlite3.Connection:
    """Thread-local connection (sqlite objects can't cross threads)."""
    path = Path(db_path or settings.db_path)
    key = str(path)
    conns = getattr(_local, "conns", None)
    if conns is None:
        conns = _local.conns = {}
    conn = conns.get(key)
    if conn is None:
        path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(path, timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.executescript(SCHEMA)
        _apply_added_columns(conn)
        conns[key] = conn
    return conn


@contextmanager
def tx(db_path: Path | None = None):
    """Transaction context manager: commits on success, rolls back on error."""
    conn = get_conn(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise

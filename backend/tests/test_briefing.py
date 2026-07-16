import json
from datetime import datetime, timezone

from app.briefing.generator import crosses_alert_threshold, generate_briefing
from app.briefing.templates import render_template_briefing
from app.core.config import settings
from app.core.db import tx


def _insert_conjunction(pc: float, miss_km: float) -> int:
    now = datetime.now(timezone.utc).isoformat()
    geometry = {
        "asset_tle_age_days": 0.8, "object_tle_age_days": 2.4,
        "rel_r_rsw_km": [0.1, -0.4, 0.05],
        "uncertainty_provenance": {"data_source": "prior"},
    }
    with tx() as conn:
        conn.execute(
            "INSERT INTO objects (norad_id, name, object_type, country, launch_date)"
            " VALUES (25544, 'ISS (ZARYA)', 'PAY', 'ISS', '1998-11-20'),"
            "        (34567, 'COSMOS 2251 DEB', 'DEB', 'CIS', '1993-06-16')"
        )
        cur = conn.execute(
            """INSERT INTO conjunctions
               (asset_norad, object_norad, tca, miss_km, rel_speed_kms, pc,
                sigma_asset, sigma_object, geometry, hbr_m, created_at)
               VALUES (25544, 34567, datetime('now', '+1 day'), ?, 11.2, ?,
                       '[0.2,0.9,0.3]', '[0.4,2.1,0.5]', ?, 6.0, ?)""",
            (miss_km, pc, json.dumps(geometry), now),
        )
        return cur.lastrowid


def test_threshold_gate():
    assert crosses_alert_threshold(pc=1e-3, miss_km=10.0)
    assert crosses_alert_threshold(pc=None, miss_km=0.5)
    assert not crosses_alert_threshold(pc=1e-9, miss_km=10.0)


def test_below_threshold_generates_nothing():
    cid = _insert_conjunction(pc=1e-9, miss_km=15.0)
    assert generate_briefing(cid) is None


def test_template_fallback_when_llm_disabled(monkeypatch):
    monkeypatch.setattr(settings, "llm_enabled", False)
    cid = _insert_conjunction(pc=1e-3, miss_km=0.8)
    briefing = generate_briefing(cid)
    assert briefing is not None
    assert briefing["mode"] == "template"
    assert "ISS (ZARYA)" in briefing["content_md"]
    assert "modeled" in briefing["content_md"].lower()


def test_daily_cap_forces_template(monkeypatch):
    monkeypatch.setattr(settings, "llm_enabled", True)
    monkeypatch.setattr(settings, "llm_daily_cap", 0)  # cap already exhausted
    cid = _insert_conjunction(pc=5e-4, miss_km=0.9)
    briefing = generate_briefing(cid)
    assert briefing is not None
    assert briefing["mode"] == "template"


def test_template_render_handles_missing_fields():
    ctx = {
        "event": {"id": 1, "tca": "2026-07-17T00:00:00", "miss_km": 0.5,
                  "rel_speed_kms": 12.0, "pc": None, "hbr_m": 6.0,
                  "sigma_asset_km": None, "sigma_object_km": None},
        "asset": {"norad_id": 1, "name": "A"},
        "secondary": {"norad_id": 2, "name": "B"},
        "asset_risk_trend_14d": [],
        "secondary_recent_anomalies": [],
        "thresholds": {"pc_alert": 1e-4, "miss_alert_km": 1.0,
                       "screen_threshold_km": 25.0},
    }
    md = render_template_briefing(ctx)
    assert "n/a" in md and "# Conjunction Briefing" in md

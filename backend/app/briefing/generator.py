"""Threshold-gated, single-shot briefing generation.

Design constraints (deliberate — see README):
- No agentic loop. One LLM call per qualifying event, no tools.
- Fires only when a conjunction crosses the alert threshold.
- Hard daily cap enforced in SQLite; beyond it (or on any API error,
  refusal, or missing key) we fall back to the deterministic template.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

from ..core.config import settings
from ..core.db import get_conn, tx
from .context import build_context
from .templates import render_template_briefing

SYSTEM_PROMPT = """You are a conjunction-assessment analyst writing a short internal briefing memo.
You are given structured data about one close approach between a watched satellite and another
catalog object. Write a concise markdown memo (~250-400 words) with sections: Summary,
Event Details, Objects, Uncertainty & Confidence, Recommended Watch Items.

Rules:
- Use only the data provided. Never invent object details, probabilities, or history.
- The collision probability comes from a modeled TLE-age uncertainty, not operator covariance —
  state this caveat plainly in the Uncertainty section.
- If the secondary has recent maneuver/anomaly flags, call that out prominently.
- Plain text math only (no LaTeX). Keep units explicit (km, km/s, m).
- Do not recommend a maneuver; this system is advisory screening only."""


def crosses_alert_threshold(pc: float | None, miss_km: float) -> bool:
    if pc is not None and pc >= settings.pc_alert_threshold:
        return True
    return miss_km <= settings.miss_alert_km


def _today() -> str:
    return datetime.now(timezone.utc).date().isoformat()


def _llm_calls_today(conn) -> int:
    row = conn.execute("SELECT calls FROM llm_usage WHERE day=?", (_today(),)).fetchone()
    return row["calls"] if row else 0


def _record_llm_call() -> None:
    with tx() as conn:
        conn.execute(
            "INSERT INTO llm_usage (day, calls) VALUES (?, 1)"
            " ON CONFLICT(day) DO UPDATE SET calls = calls + 1",
            (_today(),),
        )


def _generate_llm_briefing(ctx: dict) -> str | None:
    """One non-streaming call. Returns markdown, or None to trigger fallback.

    Any failure — missing credentials (the SDK raises TypeError at client
    construction), rate limits, server errors, network, refusal — resolves
    to None so the pipeline degrades to the template instead of dying."""
    try:
        import anthropic

        kwargs = {}
        if settings.anthropic_api_key:
            kwargs["api_key"] = settings.anthropic_api_key
        client = anthropic.Anthropic(**kwargs)
        response = client.messages.create(
            model=settings.llm_model,
            max_tokens=settings.llm_max_tokens,
            thinking={"type": "adaptive"},
            system=SYSTEM_PROMPT,
            messages=[
                {
                    "role": "user",
                    "content": "Write the briefing memo for this conjunction event:\n\n"
                    + json.dumps(ctx, indent=2, default=str),
                }
            ],
        )
    except Exception:
        return None

    if response.stop_reason == "refusal":
        return None
    text = "".join(b.text for b in response.content if b.type == "text").strip()
    return text or None


def generate_briefing(conjunction_id: int, force: bool = False) -> dict | None:
    """Generate (and persist) a briefing for one conjunction.

    Returns the briefing row as a dict, or None if the event doesn't exist
    or doesn't cross the threshold (and force is False)."""
    conn = get_conn()
    ev = conn.execute("SELECT * FROM conjunctions WHERE id=?", (conjunction_id,)).fetchone()
    if ev is None:
        return None
    if not force and not crosses_alert_threshold(ev["pc"], ev["miss_km"]):
        return None

    existing = conn.execute(
        "SELECT * FROM briefings WHERE conjunction_id=? ORDER BY id DESC LIMIT 1",
        (conjunction_id,),
    ).fetchone()
    if existing and not force:
        return dict(existing)

    ctx = build_context(conjunction_id)
    if ctx is None:
        return None

    mode, model, content = "template", None, None
    if settings.llm_enabled and _llm_calls_today(conn) < settings.llm_daily_cap:
        _record_llm_call()  # count the attempt so failures can't blow the cap
        content = _generate_llm_briefing(ctx)
        if content is not None:
            mode, model = "llm", settings.llm_model

    if content is None:
        content = render_template_briefing(ctx)

    now = datetime.now(timezone.utc).isoformat()
    with tx() as c:
        cur = c.execute(
            "INSERT INTO briefings (conjunction_id, created_at, mode, model, content_md)"
            " VALUES (?,?,?,?,?)",
            (conjunction_id, now, mode, model, content),
        )
        c.execute("UPDATE conjunctions SET alerted=1 WHERE id=?", (conjunction_id,))
        briefing_id = cur.lastrowid

    return {
        "id": briefing_id,
        "conjunction_id": conjunction_id,
        "created_at": now,
        "mode": mode,
        "model": model,
        "content_md": content,
    }


def run_briefings(progress=lambda m: None) -> dict:
    """Generate briefings for all un-alerted threshold-crossing events."""
    conn = get_conn()
    rows = conn.execute(
        "SELECT id, pc, miss_km FROM conjunctions WHERE alerted=0"
        " AND tca > datetime('now') ORDER BY pc DESC"
    ).fetchall()
    generated = 0
    for r in rows:
        if crosses_alert_threshold(r["pc"], r["miss_km"]):
            progress(f"briefing conjunction {r['id']}")
            if generate_briefing(r["id"]):
                generated += 1
    return {
        "candidates": len(rows),
        "generated": generated,
        "llm_calls_today": _llm_calls_today(conn),
        "daily_cap": settings.llm_daily_cap,
    }

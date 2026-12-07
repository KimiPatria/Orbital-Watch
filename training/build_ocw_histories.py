"""This system's own conjunction histories, shaped like ESA's CDM time series.

ESA's dataset (fetch_cdm_dataset.py) is a series of warnings per event, each
recomputed when new tracking arrives. This builds the same thing for the passes
this system screened: for every TLE update of either object in the week before
the closest approach, the pair in force at that moment is screened again through
the unchanged screening chain (refine, uncertainty model, Pc band). The last
update before the closest approach gives the final risk. The app builds a live
event's history with the same function (backend/app/services/risk_history.py).

Columns follow the Kelvins names where the quantity is the same: "t_" is the
watched asset (ESA's "target"), "c_" the other object ("chaser"). Distances in
metres, as there. Each row also keeps both TLE epochs, so it can be rebuilt.

Usage:  python training/build_ocw_histories.py      (about 3 minutes)
"""
from __future__ import annotations

import csv
from datetime import datetime, timezone

import _common
from app.core.db import get_conn
from app.ml.uncertainty import UncertaintyModel
from app.services.risk_history import pass_history, stored_tles

PASS_GAP_S = 600.0        # rows of one pair closer than this are one pass
OUT = _common.TRAINING_DATA_DIR / "ocw_cdm_histories.csv"
COLUMNS = [
    "event_id", "asset_norad", "object_norad", "update_epoch", "time_to_tca", "risk",
    "max_risk_estimate", "min_risk_estimate", "miss_distance", "relative_speed",
    "relative_position_r", "relative_position_t", "relative_position_n", "mahalanobis_distance",
    "t_sigma_r", "t_sigma_t", "t_sigma_n", "c_sigma_r", "c_sigma_t", "c_sigma_n",
    "t_tle_age", "c_tle_age", "t_h_per", "t_h_apo", "c_h_per", "c_h_apo", "c_object_type",
    "tca", "t_tle_epoch", "c_tle_epoch",
]


def _utc(s: str) -> datetime:
    t = datetime.fromisoformat(s)
    return t if t.tzinfo else t.replace(tzinfo=timezone.utc)


def passes(conn) -> list[dict]:
    """One row per screened pass: the latest screening of each (pair, TCA)."""
    rows = conn.execute(
        "SELECT id, asset_norad, object_norad, tca FROM conjunctions ORDER BY asset_norad, object_norad, tca, id"
    ).fetchall()
    out: list[dict] = []
    for r in rows:
        t = _utc(r["tca"])
        last = out[-1] if out else None
        if last and (last["asset"], last["object"]) == (r["asset_norad"], r["object_norad"]) \
                and abs((t - last["tca"]).total_seconds()) <= PASS_GAP_S:
            last.update(id=r["id"], tca=t)
            continue
        out.append({"id": r["id"], "asset": r["asset_norad"], "object": r["object_norad"], "tca": t})
    return out


def main() -> None:
    conn = get_conn()
    umodel = UncertaintyModel()
    hbr = {r["norad_id"]: r["hbr_m"] for r in conn.execute("SELECT norad_id, hbr_m FROM watchlist")}
    types = {r["norad_id"]: r["object_type"] or "UNK" for r in conn.execute("SELECT norad_id, object_type FROM objects")}
    cache: dict = {}
    written = events = 0
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        out = csv.writer(f)
        out.writerow(COLUMNS)
        for i, p in enumerate(passes(conn)):
            for n in (p["asset"], p["object"]):
                if n not in cache:
                    cache[n] = stored_tles(conn, n)
            rows = pass_history(conn, umodel, cache[p["asset"]], cache[p["object"]], p["tca"],
                                hbr.get(p["asset"]), types.get(p["object"], "UNK"))
            for r in rows:
                out.writerow([p["id"], p["asset"], p["object"], *(r[c] for c in COLUMNS[3:])])
            written += len(rows)
            events += bool(rows)
            if i % 2000 == 0:
                print(f"{i} passes, {events} with history, {written} updates", flush=True)
    print(f"done: {events} events, {written} updates -> {OUT}")


if __name__ == "__main__":
    main()

"""Recompute stored conjunctions with the current screening chain.

Written for the 2026-12-02 TCA-refinement fix: `screening._refine_window` used
to fit its sub-second parabola to the distance (V-shaped near TCA), placing
TCA up to ~84 ms late and overstating the miss by up to ~4 km. Rows stored
before the fix carry that bias. This recomputes each row in place:

* from the SAME TLEs the row was screened with -- recovered exactly from
  `tle_history` via the TLE ages the row stores (TCA - age = TLE epoch) -- not
  from today's `tle_current`, which would change the event for unrelated
  reasons;
* through the unmodified screening functions (`_refine_window` around the
  stored TCA, then `_build_event`) with the currently served uncertainty
  model, i.e. exactly what a re-screening would store today. Rows made by an
  older model generation (v1, or the physics prior) therefore get today's
  model's Pc; their provenance says so.

Row ids are kept, so briefings and campaigns still point at their events. The
previous TCA / miss / Pc / provenance are preserved inside the row's geometry
JSON under `recomputed.previous`. The `alerted` flag is not touched.

Safeguards: a row is recomputed only if the TLEs matched by epoch reproduce
the positions it stored at its own TCA (to 10 m), and only if the corrected
TCA moves by under 1 s (the bias is < 0.1 s; a larger move means a
near-co-orbital pair with no sharp minimum). Rows that fail are left exactly as
they were, with `recompute_skipped` in their geometry saying why.

Rows that now land on the same (asset, object, tca) key: if they came from the
same TLEs they are one event stored twice (the biased refinement rounded to
different seconds from different coarse grids) and are merged into one row --
the one a briefing or campaign references, else the lowest id -- which lists
the others under `recomputed.merged_duplicates`. If they came from different
TLEs, the newest run's prediction takes the key and the older is left as is.

A database backup is written next to the DB before anything changes
(`data/ocw-backup-<timestamp>.sqlite3`, gitignored like the DB itself).

    python scripts/recompute_conjunctions.py            # dry run: report only
    python scripts/recompute_conjunctions.py --apply    # back up, then rewrite
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sqlite3
import sys
from collections import Counter
from datetime import datetime, timedelta, timezone

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from app.astro.tle import datetime_to_jd, parse_tle  # noqa: E402
from app.core.config import settings  # noqa: E402
from app.core.db import get_conn  # noqa: E402
from app.ml.uncertainty import UncertaintyModel  # noqa: E402
from app.services.screening import _build_event, _refine_window  # noqa: E402

REASON = "tca_refinement_fix_2026-12-02"
EPOCH_TOL_S = 1.0
POSITION_TOL_KM = 0.01    # matched TLEs must reproduce stored positions to 10 m
MAX_SHIFT_S = 1.0         # the bias corrected here is < 0.1 s


def _utc(s: str) -> datetime:
    t = datetime.fromisoformat(s)
    return t if t.tzinfo else t.replace(tzinfo=timezone.utc)


class TleArchive:
    """tle_history per object, searchable by epoch."""

    def __init__(self, conn):
        self.by_norad: dict[int, list[tuple[datetime, str, str]]] = {}
        for r in conn.execute("SELECT norad_id, epoch, line1, line2 FROM tle_history"):
            self.by_norad.setdefault(r["norad_id"], []).append((_utc(r["epoch"]), r["line1"], r["line2"]))
        self.cache: dict = {}

    def at_epoch(self, norad: int, epoch: datetime):
        best = None
        for ep, l1, l2 in self.by_norad.get(norad, ()):
            dt = abs((ep - epoch).total_seconds())
            if dt <= EPOCH_TOL_S and (best is None or dt < best[0]):
                best = (dt, l1, l2)
        if best is None:
            return None
        key = (best[1], best[2])
        if key not in self.cache:
            self.cache[key] = parse_tle(best[1], best[2])
        return self.cache[key]


def _previous(x) -> dict:
    return {"id": x["id"], "run_id": x["run_id"], "tca": x["tca"], "miss_km": x["miss_km"],
            "pc": x["pc"], "pc_lo": x["pc_lo"], "pc_hi": x["pc_hi"],
            "uncertainty_provenance": json.loads(x["geometry"] or "{}").get("uncertainty_provenance")}


def plan(conn) -> dict:
    """Everything the run would do, without writing."""
    archive = TleArchive(conn)
    umodel = UncertaintyModel()
    watch = {r["norad_id"]: dict(r) for r in conn.execute("SELECT norad_id, label, hbr_m FROM watchlist")}
    referenced = {r[0] for r in conn.execute(
        "SELECT conjunction_id FROM briefings UNION SELECT conjunction_id FROM campaigns")}
    rows = conn.execute("SELECT * FROM conjunctions ORDER BY id").fetchall()
    rows_by_id = {r["id"]: r for r in rows}

    # ---- pass 1: recompute every row that can be identified exactly ----
    done: dict[int, dict] = {}            # row id -> recomputed event + identity
    skipped: dict[int, str] = {}          # row id -> why it was left as it was
    for r in rows:
        g = json.loads(r["geometry"] or "{}")
        tca_old = _utc(r["tca"])
        try:
            a = archive.at_epoch(r["asset_norad"], tca_old - timedelta(days=g["asset_tle_age_days"]))
            b = archive.at_epoch(r["object_norad"], tca_old - timedelta(days=g["object_tle_age_days"]))
            tp = _utc(g["tca"])
        except KeyError:
            skipped[r["id"]] = "no TLE ages / TCA stored"
            continue
        if a is None or b is None:
            skipped[r["id"]] = "its TLEs are not in tle_history"
            continue
        # The matched TLEs must reproduce the positions the row stored at its
        # own (sub-second) TCA; otherwise this is not the pair it was made from.
        jd, fr = datetime_to_jd(tp)
        ea, ra, _ = a.satrec.sgp4(jd, fr)
        eb, rb, _ = b.satrec.sgp4(jd, fr)
        err = max(np.linalg.norm(np.asarray(ra) - np.asarray(g["asset_r_teme"])),
                  np.linalg.norm(np.asarray(rb) - np.asarray(g["object_r_teme"])))
        if ea or eb or err > POSITION_TOL_KM:
            skipped[r["id"]] = f"TLEs matched by epoch do not reproduce its stored positions ({err:.1f} km off)"
            continue
        ref = _refine_window(a, b, tca_old)
        if ref is None:
            skipped[r["id"]] = "refinement found no minimum"
            continue
        shift = (ref[0] - tp).total_seconds()
        if abs(shift) > MAX_SHIFT_S:
            skipped[r["id"]] = (f"refined TCA moves {shift:+.1f} s "
                                f"(rel speed {r['rel_speed_kms']:.3f} km/s: no sharp minimum)")
            continue
        asset_row = watch.get(r["asset_norad"], {"norad_id": r["asset_norad"], "label": "", "hbr_m": None})
        ev = _build_event(conn, umodel, asset_row, a, b, ref[0])
        if ev is None:
            skipped[r["id"]] = "the screening chain rejects it now (e.g. relative speed)"
            continue
        done[r["id"]] = {"ev": ev, "row": r, "tles": (a.line1, a.line2, b.line1, b.line2),
                         "key": (r["asset_norad"], r["object_norad"], ev["tca"])}

    # ---- pass 2: rows that now land on the same (asset, object, tca) key ----
    by_key: dict[tuple, list[int]] = {}
    for rid, d in done.items():
        by_key.setdefault(d["key"], []).append(rid)
    held = {(r["asset_norad"], r["object_norad"], r["tca"]): r["id"] for r in rows if r["id"] not in done}
    deletes, merged_into = [], {}
    for key, ids in by_key.items():
        if key in held:
            for i in ids:
                skipped[i] = f"its corrected TCA collides with row {held[key]}, which was not recomputed"
                done.pop(i)
            continue
        if len(ids) == 1:
            continue
        if len({done[i]["tles"] for i in ids}) == 1:
            keep = min(ids, key=lambda i: (i not in referenced, i))
            for i in ids:
                if i != keep:
                    deletes.append(i)
                    merged_into[i] = keep
                    done.pop(i)
        else:
            # Different TLE sets predicting the same encounter. The row that
            # already holds this key keeps it (no key moves needed); otherwise
            # the newest run's prediction does. The other is left as is.
            holders = [i for i in ids if rows_by_id[i]["tca"] == key[2]]
            keep = holders[0] if holders else max(ids, key=lambda i: (done[i]["row"]["run_id"] or 0, i))
            for i in ids:
                if i != keep:
                    skipped[i] = (f"its corrected TCA coincides with row {keep}, another prediction "
                                  "of the same encounter (from different TLEs)")
                    done.pop(i)

    # ---- pass 3: the final state must be unique over ALL rows ----
    # A row left as is keeps its current key, which can be exactly the key a
    # recomputed row is moving onto. The row already holding a key keeps it;
    # the mover is left as is instead. Repeat: leaving a row as is restores its
    # old key, which can collide in turn.
    gone = set(deletes)
    while True:
        owner: dict[tuple, int] = {}
        clash = None
        for r in rows:
            if r["id"] in gone:
                continue
            k = done[r["id"]]["key"] if r["id"] in done else (r["asset_norad"], r["object_norad"], r["tca"])
            if k in owner:
                clash = (k, owner[k], r["id"])
                break
            owner[k] = r["id"]
        if clash is None:
            break
        k, i, j = clash
        mover = next((x for x in (i, j) if x in done and rows_by_id[x]["tca"] != k[2]), None)
        if mover is None:                   # cannot happen with unique starting keys
            raise RuntimeError(f"unresolvable key clash between rows {i} and {j}")
        other = j if mover == i else i
        skipped[mover] = f"its corrected TCA collides with row {other}, which keeps that key"
        done.pop(mover)

    # ---- the writes and the report ----
    now = datetime.now(timezone.utc).isoformat()
    gate_m, gate_p = settings.miss_alert_km, settings.pc_alert_threshold
    dmiss, dtca, pc_ratio, flips_in, flips_out, updates = [], [], [], [], [], []
    for rid, d in done.items():
        r, ev = d["row"], d["ev"]
        g_old = json.loads(r["geometry"] or "{}")
        geo = json.loads(ev["geometry"])
        dmiss.append(ev["miss_km"] - r["miss_km"])
        dtca.append((_utc(geo["tca"]) - _utc(g_old["tca"])).total_seconds())
        if r["pc"] and ev["pc"] and r["pc"] > 1e-12 and ev["pc"] > 1e-12:
            pc_ratio.append(ev["pc"] / r["pc"])
        old_alert = r["miss_km"] <= gate_m or (r["pc"] or 0.0) >= gate_p
        new_alert = ev["miss_km"] <= gate_m or (ev["pc"] or 0.0) >= gate_p
        if new_alert and not old_alert:
            flips_in.append((rid, round(r["miss_km"], 3), round(ev["miss_km"], 3)))
        if old_alert and not new_alert:
            flips_out.append((rid, round(r["miss_km"], 3), round(ev["miss_km"], 3), r["pc"], ev["pc"]))
        geo["recomputed"] = {
            "at": now, "reason": REASON, "same_tles": True, "previous": _previous(r),
            "merged_duplicates": [_previous(rows_by_id[i]) for i, k in merged_into.items() if k == rid]}
        updates.append((ev["tca"], ev["miss_km"], ev["rel_speed_kms"], ev["pc"], ev["pc_lo"], ev["pc_hi"],
                        ev["sigma_asset"], ev["sigma_object"], json.dumps(geo), rid))
    flags = []
    for rid, why in skipped.items():
        g = json.loads(rows_by_id[rid]["geometry"] or "{}")
        g["recompute_skipped"] = {"at": now, "reason": REASON, "why": why,
                                  "note": "values are as originally screened, before the TCA fix"}
        flags.append((json.dumps(g), rid))

    dm, dt, pr = np.abs(np.array(dmiss)), np.abs(np.array(dtca)), np.array(pc_ratio)
    why_counts = Counter(w.split(" (")[0].split(" collides")[0].split(" coincides")[0]
                         for w in skipped.values())
    report = {
        "rows": len(rows), "served_model": umodel.provenance.get("calibration"),
        "recomputed": len(updates), "merged_duplicates_deleted": len(deletes),
        "left_as_is_flagged": len(skipped), "left_as_is_by_reason": dict(why_counts),
        "tca_shift_ms": {"p50": float(np.median(dt) * 1e3), "p95": float(np.percentile(dt, 95) * 1e3),
                         "max": float(dt.max() * 1e3)},
        "miss_change_m": {"p50": float(np.median(dm) * 1e3), "p95": float(np.percentile(dm, 95) * 1e3),
                          "max": float(dm.max() * 1e3), "rows_reduced": int(np.sum(np.array(dmiss) < -1e-6))},
        "pc_ratio_new_over_old": {"n": int(len(pr)), "p05": float(np.percentile(pr, 5)),
                                  "p50": float(np.median(pr)), "p95": float(np.percentile(pr, 95))},
        "alerts_gained_(id,old_miss,new_miss)": flips_in,
        "alerts_lost_(id,old_miss,new_miss,old_pc,new_pc)": flips_out,
        "skipped": {str(k): v for k, v in sorted(skipped.items())},
    }
    return {"report": report, "deletes": deletes, "updates": updates, "flags": flags}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--apply", action="store_true", help="back up the DB, then rewrite the rows")
    ap.add_argument("--db", default=None, help="database path (default: settings.db_path)")
    ap.add_argument("--report", default=None, help="also write the JSON report here")
    args = ap.parse_args()
    if args.db:
        settings.db_path = pathlib.Path(args.db)
    db_path = pathlib.Path(settings.db_path)
    conn = get_conn()
    p = plan(conn)
    text = json.dumps({"db": str(db_path), **p["report"]}, indent=1, default=float)
    print(text)
    if args.report:
        pathlib.Path(args.report).write_text(text, encoding="utf-8")

    if not args.apply:
        print("dry run: nothing written (pass --apply)")
        return 0

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    backup = db_path.with_name(f"{db_path.stem}-backup-{stamp}.sqlite3")
    dst = sqlite3.connect(backup)
    conn.backup(dst)
    dst.close()
    print(f"backup written: {backup}")
    with conn:
        conn.executemany("DELETE FROM conjunctions WHERE id=?", [(i,) for i in p["deletes"]])
        # Two phases: the FINAL keys are unique (plan() checks), but applying
        # them one by one can pass through a duplicate -- row A moving onto
        # the key row B holds until B's own update moves it away. Park every
        # row being rewritten on a temporary unique key first.
        conn.executemany("UPDATE conjunctions SET tca='recompute-tmp-' || id WHERE id=?",
                         [(u[-1],) for u in p["updates"]])
        conn.executemany(
            """UPDATE conjunctions SET tca=?, miss_km=?, rel_speed_kms=?, pc=?, pc_lo=?, pc_hi=?,
                   sigma_asset=?, sigma_object=?, geometry=? WHERE id=?""", p["updates"])
        conn.executemany("UPDATE conjunctions SET geometry=? WHERE id=?", p["flags"])
    print(f"deleted {len(p['deletes'])} merged duplicates, updated {len(p['updates'])} rows, "
          f"flagged {len(p['flags'])} left as is")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

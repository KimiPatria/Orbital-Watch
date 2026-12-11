"""Write the API's responses as static JSON, for the public site.

The public site has no backend: the scheduled pipeline runs this after each
screening, and the frontend (built with VITE_DATA_MODE=static) reads the files
instead of calling /api. Every file is the body of a real route, requested
in-process through FastAPI's TestClient, so the snapshot cannot drift from the
API it stands in for.

    python scripts/export_static.py build --out ../frontend/public/data
    python scripts/export_static.py build --out ../frontend/public/data --local-preview
    python scripts/export_static.py freeze-case flock4g15-starlink6194

Publication rules (docs/public-launch-plan.md):
- `build` refuses a database whose tle_history holds any Space-Track row:
  Space-Track's user agreement does not allow redistributing its data. Only
  the CI database, which never contacts Space-Track, passes. --local-preview
  skips the check, marks the manifest `preview: true`, and the deploy job
  refuses such a manifest.
- A replay scenario is published only when its TLEs come from a source in
  replay.PUBLISHABLE_SOURCES.
- `freeze-case` stores one scenario's responses under data/case_studies/<id>/
  (committed), for a case whose numbers depend on catalog context the CI
  database no longer has. `build` publishes the frozen copy in place of a
  live computation.

The database is copied to a temporary file first: running a replay writes to
it, and the export must not change the database it reads.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sqlite3
import sys
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import quote, unquote

BACKEND = Path(__file__).resolve().parents[1]
REPO = BACKEND.parent
CASE_DIR = REPO / "data" / "case_studies"
sys.path.insert(0, str(BACKEND))

# Mirrors frontend/src/globe/store.ts: a catalog older than this starts the
# clock at its own epoch, so the exported time window must follow it there.
MAX_LIVE_AGE_D = 12
SIGMA_BUCKET_H = 6   # CatalogCloud asks once per 6 h of scene clock
UQ_BUCKET_H = 3      # Watchlist ellipsoids ask once per 3 h

_UNSAFE = re.compile(r"[^A-Za-z0-9/._-]")


def static_key(url: str) -> str:
    """API URL -> file path under the data root. The frontend's copy of this
    rule is staticKey() in frontend/src/api.ts; keep the two identical."""
    path, _, query = url.partition("?")
    path = path.removeprefix("/api/")
    key = path + (f"__{unquote(query)}" if query else "")
    return _UNSAFE.sub("_", key) + ".json"


def iso_ms(t: datetime) -> str:
    """The frontend's Date.toISOString() for a whole-second UTC time."""
    return t.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")


def spacetrack_rows(db: Path) -> int:
    c = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)
    try:
        has = c.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='tle_history'").fetchone()
        if not has:
            return 0
        return c.execute(
            "SELECT COUNT(*) FROM tle_history WHERE source LIKE 'spacetrack%'").fetchone()[0]
    finally:
        c.close()


def risk(pc: float | None, miss_km: float) -> str:
    """Mirrors riskBand() in frontend/src/api.ts."""
    if (pc or 0) >= 1e-4 or miss_km <= 1:
        return "ALERT"
    if (pc or 0) >= 1e-6 or miss_km <= 5:
        return "WATCH"
    return "LOW"


def floor_hours(t: datetime, hours: int) -> datetime:
    t = t.astimezone(timezone.utc).replace(minute=0, second=0, microsecond=0)
    return t - timedelta(hours=t.hour % hours)


def use_copy(db: Path, prefix: str) -> Path:
    """Point the app at a temporary copy of `db` (with its WAL, if any)."""
    from app.core.config import settings

    tmp = Path(tempfile.mkdtemp(prefix=prefix))
    shutil.copy2(db, tmp / "ocw.sqlite3")
    wal = db.with_name(db.name + "-wal")
    if wal.exists() and wal.stat().st_size:
        shutil.copy2(wal, tmp / "ocw.sqlite3-wal")
    settings.db_path = tmp / "ocw.sqlite3"
    return tmp


class Exporter:
    def __init__(self, out: Path):
        from fastapi.testclient import TestClient

        from app.main import app

        # no `with`: the lifespan only wires the websocket bridge, not needed here
        self.client = TestClient(app, raise_server_exceptions=False)
        self.out = out
        self.files = 0
        self.bytes = 0
        self.errors: list[str] = []
        self.slowest: tuple[float, str] = (0.0, "")

    def fetch(self, url: str) -> tuple[int, bytes]:
        t0 = time.perf_counter()
        r = self.client.get(url)
        dt = time.perf_counter() - t0
        if dt > self.slowest[0]:
            self.slowest = (dt, url)
        return r.status_code, r.content

    def save(self, url: str, as_url: str | None = None) -> object | None:
        """Request `url` and write its body under the key of `as_url` (default:
        `url`). A failed request is written as an error record, so the page
        shows the backend's reason rather than a missing file."""
        status, body = self.fetch(url)
        if status == 200:
            data = body
            parsed = json.loads(body)
        else:
            try:
                detail = json.loads(body).get("detail")
            except Exception:  # noqa: BLE001 -- a non-JSON error body is still an error
                detail = body[:200].decode(errors="replace")
            self.errors.append(f"{status} {url}: {detail}")
            parsed = None
            data = json.dumps({"__static_error": {"status": status, "detail": detail}}).encode()
        self.write(static_key(as_url or url), data)
        return parsed

    def write(self, key: str, data: bytes) -> None:
        path = self.out / key
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        self.files += 1
        self.bytes += len(data)


def replay_urls(scenario_id: str, points: list[dict]) -> list[str]:
    base = f"/api/globe/replay/{scenario_id}/encounter"
    return [f"/api/replay/{scenario_id}", base,
            *(f"{base}?as_of={quote(p['as_of'], safe='')}" for p in points)]


def build(args) -> int:
    db = Path(args.db).resolve()
    if not db.exists():
        print(f"no database at {db}", file=sys.stderr)
        return 2
    st = spacetrack_rows(db)
    if st and not args.local_preview:
        print(f"refusing: tle_history holds {st} Space-Track rows, which may not be "
              "redistributed. Export from the CI database, or pass --local-preview for a "
              "local-only preview that must never be deployed.", file=sys.stderr)
        return 3

    out = Path(args.out).resolve()
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    tmp = use_copy(db, "ocw-export-")
    try:
        return _build(out, args, preview=bool(st))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _build(out: Path, args, preview: bool) -> int:
    from app.core.config import settings
    from app.services import replay as replay_svc

    ex = Exporter(out)
    t_start = time.perf_counter()

    # ---- boot payloads: what the console loads before anything is selected
    status = ex.save("/api/status")
    watchlist = ex.save("/api/watchlist") or []
    catalog = ex.save("/api/globe/catalog") or {}
    events = ex.save("/api/globe/events") or {}
    for url in ("/api/vehicles", "/api/briefings", "/api/campaigns", "/api/anomalies?limit=1000",
                "/api/spaceweather?days_back=400&days_ahead=45", "/api/uncertainty/model",
                "/api/anomalies/model", "/api/uncertainty/pigat"):
        ex.save(url)
    briefings = json.loads((out / static_key("/api/briefings")).read_text())
    campaigns = json.loads((out / static_key("/api/campaigns")).read_text())
    for b in briefings if isinstance(briefings, list) else []:
        ex.save(f"/api/briefings/{b['id']}")
    for c in campaigns if isinstance(campaigns, list) else []:
        ex.save(f"/api/campaigns/{c['id']}/uplink")

    # ---- the time window the clock starts in (store.ts homeTime)
    now = datetime.now(timezone.utc)
    epoch_max = catalog.get("epoch_max")
    anchor = now
    if epoch_max:
        e = datetime.fromisoformat(epoch_max)
        e = e if e.tzinfo else e.replace(tzinfo=timezone.utc)
        if now - e > timedelta(days=MAX_LIVE_AGE_D):
            anchor = e
    lo = anchor - timedelta(days=args.days_before)
    hi = anchor + timedelta(days=settings.horizon_days + args.days_after)

    # ---- events with full detail: live, watch level or above, in the window
    ids = set()
    for i, eid in enumerate(events.get("id", [])):
        if events["superseded"][i] or events["cleared"][i]:
            continue
        tca = datetime.fromtimestamp(events["tca"][i], timezone.utc)
        if lo <= tca <= hi and risk(events["pc"][i], events["miss_km"][i]) != "LOW":
            ids.add(eid)
    for c in campaigns if isinstance(campaigns, list) else []:
        if c.get("conjunction_id"):
            ids.add(c["conjunction_id"])
    for b in briefings if isinstance(briefings, list) else []:
        if b.get("conjunction_id"):
            ids.add(b["conjunction_id"])
    if args.max_events and len(ids) > args.max_events:
        # keep the riskiest; campaign and briefing events first
        keep = {c.get("conjunction_id") for c in campaigns if isinstance(campaigns, list)} | {
            b.get("conjunction_id") for b in briefings if isinstance(briefings, list)}
        row = {eid: i for i, eid in enumerate(events["id"])}
        ranked = sorted(ids, key=lambda e: (e not in keep, -(events["pc"][row[e]] or 0)
                                            if e in row else 0))
        ids = set(ranked[: args.max_events])

    objects = {w["norad_id"] for w in watchlist}
    row = {eid: i for i, eid in enumerate(events.get("id", []))}
    t_ev = time.perf_counter()
    for n, eid in enumerate(sorted(ids)):
        for url in (f"/api/conjunctions/{eid}", f"/api/conjunctions/{eid}/encounter",
                    f"/api/conjunctions/{eid}/encounter/uncertainty",
                    f"/api/conjunctions/{eid}/campaign", f"/api/globe/events/{eid}/outlook",
                    f"/api/globe/events/{eid}/maneuvers"):
            ex.save(url)
        if eid in row:
            objects.update((events["asset"][row[eid]], events["object"][row[eid]]))
        if (n + 1) % 25 == 0:
            print(f"  events {n + 1}/{len(ids)} ({time.perf_counter() - t_ev:.0f} s)")
    for norad in sorted(objects):
        ex.save(f"/api/objects/{norad}")
        ex.save(f"/api/globe/maneuvers/{norad}")

    # ---- clock-dependent columns, one file per bucket the frontend asks for
    sigma_at = []
    t = floor_hours(lo, SIGMA_BUCKET_H)
    while t <= hi:
        sigma_at.append(iso_ms(t))
        ex.save(f"/api/globe/sigma?at={iso_ms(t)}")
        t += timedelta(hours=SIGMA_BUCKET_H)
    uq_at = []
    wl = ",".join(str(w["norad_id"]) for w in watchlist)
    t = floor_hours(lo, UQ_BUCKET_H)
    while wl and t <= hi:
        uq_at.append(iso_ms(t))
        # the static frontend asks by time only: the watchlist is fixed per snapshot
        ex.save(f"/api/globe/uncertainty?ids={wl}&at={iso_ms(t)}",
                as_url=f"/api/globe/uncertainty?at={iso_ms(t)}")
        t += timedelta(hours=UQ_BUCKET_H)

    # ---- replay scenarios: publishable ones only, frozen copies preferred
    published, withheld = [], []
    listing = []
    for sc in replay_svc.SCENARIOS.values():
        if sc.tle_source not in replay_svc.PUBLISHABLE_SOURCES:
            withheld.append({"id": sc.id, "reason": f"TLE source {sc.tle_source} may not be redistributed"})
            continue
        frozen = CASE_DIR / sc.id
        if frozen.is_dir():
            for f in frozen.rglob("*.json"):
                rel = f.relative_to(frozen).as_posix()
                if rel != "provenance.json":
                    ex.write(rel, f.read_bytes())
            ex.write(f"case_studies/{sc.id}/provenance.json", (frozen / "provenance.json").read_bytes())
            detail = json.loads((frozen / static_key(f"/api/replay/{sc.id}")).read_text())
        else:
            # always re-run: stored points can predate the current models, and the
            # encounter files are recomputed now, so the two would disagree
            replay_svc.run_replay(sc.id)
            detail = ex.save(f"/api/replay/{sc.id}")
            for url in replay_urls(sc.id, detail["points"])[1:]:
                ex.save(url)
        listing.append({**detail["scenario"], "running": False})
        published.append(sc.id)
    ex.write(static_key("/api/replay/scenarios"), json.dumps(listing).encode())

    manifest = {
        "generated_at": now.isoformat(),
        "preview": preview,
        "last_ingest": (status or {}).get("last_ingest"),
        "catalog_size": (status or {}).get("catalog_size"),
        "window": {"anchor": anchor.isoformat(), "from": lo.isoformat(), "to": hi.isoformat()},
        "events": sorted(ids),
        "objects": sorted(objects),
        "sigma_buckets_h": SIGMA_BUCKET_H,
        "sigma_at": sigma_at,
        "uncertainty_buckets_h": UQ_BUCKET_H,
        "uncertainty_at": uq_at,
        "scenarios": published,
        "withheld_scenarios": withheld,
        "errors": len(ex.errors),
    }
    ex.write("manifest.json", json.dumps(manifest, indent=1).encode())

    print(f"wrote {ex.files} files, {ex.bytes / 1e6:.1f} MB, to {out}")
    print(f"events with detail: {len(ids)}; objects: {len(objects)}; "
          f"sigma buckets: {len(sigma_at)}; scenarios: {published or 'none'}")
    for w in withheld:
        print(f"withheld scenario {w['id']}: {w['reason']}")
    print(f"slowest request: {ex.slowest[0]:.1f} s {ex.slowest[1]}; "
          f"total {time.perf_counter() - t_start:.0f} s")
    if ex.errors:
        print(f"{len(ex.errors)} requests answered with an error (written as error records):")
        for e in ex.errors[:15]:
            print("  " + e)
    if preview:
        print("LOCAL PREVIEW: this export holds data that may not be published. Do not deploy it.")
    return 0


def freeze_case(args) -> int:
    """Store one scenario's responses, computed from this database, as the
    published record of that case study."""
    db = Path(args.db).resolve()
    tmp = use_copy(db, "ocw-freeze-")
    try:
        from app.services import replay as replay_svc

        sc = replay_svc.SCENARIOS.get(args.scenario)
        if sc is None:
            print(f"unknown scenario {args.scenario}", file=sys.stderr)
            return 2
        if sc.tle_source not in replay_svc.PUBLISHABLE_SOURCES:
            print(f"refusing: {sc.id} uses {sc.tle_source} TLEs, which may not be published",
                  file=sys.stderr)
            return 3
        replay_svc.run_replay(sc.id)
        dest = CASE_DIR / sc.id
        if dest.exists():
            shutil.rmtree(dest)
        ex = Exporter(dest)
        detail = ex.save(f"/api/replay/{sc.id}")
        for url in replay_urls(sc.id, detail["points"])[1:]:
            ex.save(url)
        if ex.errors:
            print("\n".join(ex.errors), file=sys.stderr)
            return 1
        enc = json.loads((dest / static_key(f"/api/globe/replay/{sc.id}/encounter")).read_text())
        models = enc["uncertainty"]["models"]
        status = json.loads(ex.fetch("/api/status")[1])
        prov = {
            "scenario": sc.id,
            "frozen_at": datetime.now(timezone.utc).isoformat(),
            "database_last_ingest": status.get("last_ingest"),
            "tle_source": sc.tle_source,
            "why": "PI-GAT reads catalog context (neighbouring objects on the TCA day); the "
                   "CI database no longer holds that day, so a live recomputation there would "
                   "fall back to isolated mode and disagree with the README figure.",
            "models": {k: {"pc": v.get("pc"), "context_mode": v.get("context_mode")}
                       for k, v in models.items() if v.get("available")},
            "uncertainty_model": status["models"]["uncertainty"].get("trained_at"),
        }
        (dest / "provenance.json").write_text(json.dumps(prov, indent=1))
        print(f"froze {ex.files} responses for {sc.id} in {dest}")
        print(json.dumps(prov["models"]))
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> int:
    from app.core.config import DATA_DIR

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="export the snapshot the public site reads")
    b.add_argument("--out", required=True)
    b.add_argument("--db", default=str(DATA_DIR / "ocw.sqlite3"))
    b.add_argument("--local-preview", action="store_true",
                   help="allow a database with Space-Track rows; the result must not be deployed")
    b.add_argument("--days-before", type=float, default=1.0)
    b.add_argument("--days-after", type=float, default=1.0,
                   help="days past the screening horizon")
    b.add_argument("--max-events", type=int, default=600,
                   help="cap on events exported with full detail (0: no cap)")
    f = sub.add_parser("freeze-case", help="store one case study's responses (committed)")
    f.add_argument("scenario")
    f.add_argument("--db", default=str(DATA_DIR / "ocw.sqlite3"))
    args = p.parse_args()
    return build(args) if args.cmd == "build" else freeze_case(args)


if __name__ == "__main__":
    raise SystemExit(main())

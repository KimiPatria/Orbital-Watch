"""Fetch ESA Swarm POD-derived thermospheric density (DNSxPOD_2, TU Delft processing)
and reduce it to one row per orbit, for the density study (docs/density.md).

Source: ESA's public Swarm dissemination server, no login. One zipped CDF per
satellite per day, 30 s samples of density, altitude, latitude, longitude and local
solar time. POD-derived density resolves scales of about an orbit, not less, so the
study works with orbit means.

Each zip is downloaded, its sha256 recorded in the manifest, its CDF reduced to
orbit rows, and the zip deleted: the raw files are ~2 GB and the repo lives in a
synced folder. Re-running resumes from the manifest.

Usage:  python training/fetch_swarm_density.py [--start 2014-01-01] [--workers 4]
Writes: data/training/density_runs/swarm_orbits.csv   (gitignored, regenerable)
        data/training/density_runs/swarm_manifest.csv (file, bytes, sha256, orbits)
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import re
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timezone
from pathlib import Path

import cdflib
import httpx
import numpy as np

import _common

BASE = "https://swarm-diss.eo.esa.int/"
DIR = "swarm/Level2daily/Latest_baselines/DNS/POD/Sat_{sat}"
OUT = _common.TRAINING_DATA_DIR / "density_runs"
TMP = Path(_common.TRAINING_DATA_DIR).parent / "cache" / "swarm_dns" / "tmp"
NAME = re.compile(r"SW_OPER_DNS(?P<sat>[ABC])POD_2__(?P<day>\d{8})T000000_\d{8}T\d{6}_(?P<ver>\d{4})\.ZIP$")
ORBIT_FIELDS = ["sat", "t_mid", "t_start", "duration_s", "alt_km", "alt_min_km", "alt_max_km",
                "lst_asc_h", "rho", "rho_orbitmean", "valid_frac", "n", "file"]
HEADERS = {"User-Agent": "OCW-training/1.0 (density study)"}


def list_files(client: httpx.Client, sat: str) -> list[str]:
    names, pos = [], 0
    while True:
        r = client.get(BASE, params={"do": "list", "maxfiles": 2000, "pos": pos, "file": DIR.format(sat=sat)})
        r.raise_for_status()
        res = r.json()["results"]
        names += [x["name"] for x in res if not x["is_dir"]]
        if len(res) < 2000:
            return names
        pos += len(res)


def orbits(cdf_path: Path, sat: str, file: str) -> list[dict]:
    """Split a day of 30 s samples at ascending-node crossings; one row per full orbit."""
    f = cdflib.CDF(str(cdf_path))
    t = cdflib.cdfepoch.unixtime(f.varget("time"))
    t = np.asarray(t, float)
    rho, rom = f.varget("density"), f.varget("density_orbitmean")
    # Some samples flagged nominal carry the fill value 9.99e32; density_data.py drops
    # any orbit whose mean is unphysical, so they are left in here to keep the manifest's
    # orbit counts stable across resumed runs.
    ok = (f.varget("validity_flag") == 0) & np.isfinite(rho) & (rho > 0)
    alt, lat, lst = f.varget("altitude") / 1000.0, f.varget("latitude"), f.varget("local_solar_time")
    up = np.where((lat[:-1] < 0) & (lat[1:] >= 0) & (np.diff(t) < 61))[0] + 1
    rows = []
    for a, b in zip(up[:-1], up[1:]):
        dur = t[b] - t[a]
        seg = slice(a, b)
        if not 5000 < dur < 6200 or np.any(np.diff(t[seg]) > 61):
            continue                                   # a gap inside the orbit
        v = ok[seg]
        if v.mean() < 0.9:
            continue
        mid = (a + b) // 2
        rows.append({
            "sat": sat, "t_mid": float(t[mid]), "t_start": float(t[a]), "duration_s": float(dur),
            "alt_km": float(alt[seg].mean()), "alt_min_km": float(alt[seg].min()),
            "alt_max_km": float(alt[seg].max()), "lst_asc_h": float(lst[a]),
            "rho": float(rho[seg][v].mean()), "rho_orbitmean": float(rom[mid]) if ok[mid] else float("nan"),
            "valid_frac": float(v.mean()), "n": int(b - a), "file": file,
        })
    return rows


def fetch_one(client: httpx.Client, sat: str, name: str) -> tuple[dict, list[dict]]:
    path = f"{DIR.format(sat=sat)}/{name}"
    for attempt in range(4):
        try:
            r = client.get(BASE, params={"do": "download", "file": path})
            r.raise_for_status()
            blob = r.content
            break
        except httpx.HTTPError:
            if attempt == 3:
                raise
            time.sleep(5 * (attempt + 1))
    sha = hashlib.sha256(blob).hexdigest()
    work = TMP / name[:-4]
    work.mkdir(parents=True, exist_ok=True)
    try:
        with zipfile.ZipFile(io.BytesIO(blob)) as z:
            cdfs = [m for m in z.namelist() if m.lower().endswith(".cdf") and "/" not in m and ".." not in m]
            if len(cdfs) != 1:
                raise ValueError(f"{name}: expected one CDF, found {cdfs}")
            target = work / cdfs[0]
            target.write_bytes(z.read(cdfs[0]))
        rows = orbits(target, sat, name)
    finally:
        for p in work.glob("*"):
            p.unlink()
        work.rmdir()
    return {"file": name, "bytes": len(blob), "sha256": sha, "orbits": len(rows)}, rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2014-01-01")
    ap.add_argument("--end", default=date.today().isoformat())
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    man_path, orb_path = OUT / "swarm_manifest.csv", OUT / "swarm_orbits.csv"
    done = set()
    if man_path.exists():
        with man_path.open() as fh:
            done = {r["file"] for r in csv.DictReader(fh)}
    lo, hi = args.start.replace("-", ""), args.end.replace("-", "")

    with httpx.Client(timeout=120, headers=HEADERS, follow_redirects=True) as client:
        todo = []
        for sat in "ABC":
            names = list_files(client, sat)
            latest: dict[str, tuple[str, str]] = {}          # day -> (version, name): newest baseline only
            for n in names:
                m = NAME.match(n)
                if m and lo <= m["day"] <= hi and (m["day"] not in latest or m["ver"] > latest[m["day"]][0]):
                    latest[m["day"]] = (m["ver"], n)
            todo += [(sat, n) for _, n in sorted(latest.values(), key=lambda x: x[1]) if n not in done]
            print(f"Swarm {sat}: {len(latest)} days in range", flush=True)
        print(f"{len(todo)} files to fetch ({len(done)} already done)", flush=True)

        lock = threading.Lock()
        new_man = not man_path.exists()
        new_orb = not orb_path.exists()
        with man_path.open("a", newline="") as mf, orb_path.open("a", newline="") as of:
            mw = csv.DictWriter(mf, ["file", "bytes", "sha256", "orbits"])
            ow = csv.DictWriter(of, ORBIT_FIELDS)
            if new_man:
                mw.writeheader()
            if new_orb:
                ow.writeheader()
            t0, n_done = time.time(), 0
            with ThreadPoolExecutor(args.workers) as pool:
                futs = {pool.submit(fetch_one, client, s, n): n for s, n in todo}
                for fut in as_completed(futs):
                    try:
                        man, rows = fut.result()
                    except Exception as exc:  # noqa: BLE001 -- log and keep going; re-run resumes
                        print(f"FAILED {futs[fut]}: {type(exc).__name__}: {exc}", flush=True)
                        continue
                    with lock:
                        ow.writerows(rows)
                        mw.writerow(man)        # after the rows: a crash re-fetches, never skips
                        n_done += 1
                        if n_done % 200 == 0:
                            mf.flush(); of.flush()
                            rate = n_done / (time.time() - t0)
                            print(f"{n_done}/{len(todo)}  {rate:.1f} files/s  "
                                  f"eta {(len(todo) - n_done) / rate / 60:.0f} min", flush=True)
    print(f"done at {datetime.now(timezone.utc).isoformat()}", flush=True)


if __name__ == "__main__":
    main()

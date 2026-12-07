"""Download the public maneuver benchmark (Shorten et al. 2023, arXiv:2212.08662).

TLE histories for 15 satellites plus the operators' own burn logs. The upstream
repository has no licence, so nothing from it is committed here: this fetches
the 30 data files at a pinned commit into data/cache/ (git-ignored) and checks
them against training/maneuver_benchmark.sha256.

Only data files are fetched. The burn times come from the *raw* operator logs,
not from the repository's processed YAML -- see maneuver_data.py for why.

Usage:  python training/fetch_maneuver_benchmark.py
"""
from __future__ import annotations

import argparse
import hashlib
import urllib.request
from pathlib import Path

from _common import REPO_ROOT

COMMIT = "5ea648955cc65dddd355f167ba1b51cff6cb8648"
BASE = f"https://raw.githubusercontent.com/dpshorten/TLE_observation_benchmark_dataset/{COMMIT}"
DEST = REPO_ROOT / "data" / "cache" / "maneuver_benchmark"
HASHES = Path(__file__).with_name("maneuver_benchmark.sha256")

# satellite -> raw burn log
LOGS = {
    "Fengyun-2D": "manFY2D.txt.fy", "Fengyun-2E": "manFY2E.txt.fy",
    "Fengyun-2F": "manFY2F.txt.fy", "Fengyun-2H": "manFY2H.txt.fy",
    "Fengyun-4A": "manFY4A.txt.fy", "Sentinel-3A": "s3aman.txt",
    "Sentinel-3B": "s3bman.txt", "Sentinel-6A": "s6aman.txt",
    "Jason-1": "ja1man.txt", "Jason-2": "ja2man.txt", "Jason-3": "ja3man.txt",
    "SARAL": "srlman.txt", "CryoSat-2": "cs2man.txt", "Haiyang-2A": "h2aman.txt",
    "TOPEX": "topman.txt",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-hashes", action="store_true", help="record hashes instead of checking them")
    args = ap.parse_args()
    known = {}
    if not args.write_hashes:
        known = {n: h for h, n in (ln.split() for ln in HASHES.read_text().splitlines())}
    DEST.mkdir(parents=True, exist_ok=True)
    lines = []
    for sat, log in LOGS.items():
        for name, url in ((f"{sat}.tle", f"{BASE}/processed_files/{sat}.tle"),
                          (log, f"{BASE}/raw_data/manoeuvres/{log}")):
            out = DEST / name
            body = out.read_bytes() if out.exists() else urllib.request.urlopen(url, timeout=60).read()
            digest = hashlib.sha256(body).hexdigest()
            if not args.write_hashes and known.get(name) != digest:
                raise SystemExit(f"{name}: sha256 mismatch, refusing to use it (delete {out} and retry)")
            out.write_bytes(body)
            lines.append(f"{digest} {name}")
    if args.write_hashes:
        HASHES.write_text("\n".join(lines) + "\n")
    print(f"{len(lines)} files in {DEST}")


if __name__ == "__main__":
    main()

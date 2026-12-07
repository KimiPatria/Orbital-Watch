"""Download ESA's Collision Avoidance Challenge dataset (Kelvins, 2019).

Real conjunction data messages (CDMs) ESA received for its own satellites in
2015-2019, anonymised. CC BY 4.0: Uriot, Izzo, Martinez-Heras, Letizia, Siminski,
Merz, "Spacecraft collision avoidance challenge: design and results of a machine
learning competition", Astrodynamics 6 (2022); data at zenodo.org/records/4463683.

Not committed (221 MB): fetched into data/cache/kelvins/ and checked by md5.

Usage:  python training/fetch_cdm_dataset.py
"""
from __future__ import annotations

import hashlib
import urllib.request
import zipfile

from _common import REPO_ROOT

URL = ("https://zenodo.org/api/records/4463683/files/"
       "Collision%20Avoidance%20Challenge%20-%20Dataset.zip/content")
MD5 = "d19dc8875229f2f6893253c38adddc87"
DEST = REPO_ROOT / "data" / "cache" / "kelvins"


def main() -> None:
    DEST.mkdir(parents=True, exist_ok=True)
    zpath = DEST / "dataset.zip"
    if not zpath.exists():
        print("downloading 221 MB ...", flush=True)
        urllib.request.urlretrieve(URL, zpath)
    digest = hashlib.md5(zpath.read_bytes()).hexdigest()
    if digest != MD5:
        raise SystemExit(f"md5 mismatch ({digest}): delete {zpath} and retry")
    with zipfile.ZipFile(zpath) as z:
        for info in z.infolist():
            if info.filename.endswith((".csv", ".zip")) and not (DEST / info.filename).exists():
                z.extract(info, DEST)
    for inner in DEST.rglob("*.zip"):          # the training split is zipped again
        if inner != zpath:
            with zipfile.ZipFile(inner) as z:
                for info in z.infolist():
                    if info.filename.endswith(".csv") and not (inner.parent / info.filename).exists():
                        z.extract(info, inner.parent)
    print("\n".join(str(p.relative_to(DEST)) for p in sorted(DEST.rglob("*.csv"))))


if __name__ == "__main__":
    main()

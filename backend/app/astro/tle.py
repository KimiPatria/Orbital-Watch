"""TLE parsing and derived orbital elements (thin wrapper over sgp4)."""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import ROUND_FLOOR, Decimal

from sgp4.api import Satrec

MU_EARTH = 398600.4418  # km^3/s^2
R_EARTH = 6378.137      # km (equatorial)

# Julian date of the Unix epoch, for jd <-> datetime conversion
_JD_UNIX = 2440587.5


def jd_to_datetime(jd: float, fr: float = 0.0) -> datetime:
    return datetime.fromtimestamp((jd - _JD_UNIX + fr) * 86400.0, tz=timezone.utc)


def datetime_to_jd(dt: datetime) -> tuple[float, float]:
    """Split into whole + fractional JD (sgp4 wants both for precision)."""
    ts = dt.timestamp() / 86400.0 + _JD_UNIX
    jd = int(ts)
    return float(jd), ts - jd


@dataclass
class ParsedTLE:
    norad_id: int
    name: str
    line1: str
    line2: str
    epoch: datetime
    satrec: Satrec
    # derived
    mean_motion_rev_day: float
    ecc: float
    incl_deg: float
    raan_deg: float
    argp_deg: float
    bstar: float
    sma_km: float
    perigee_alt_km: float
    apogee_alt_km: float


def parse_tle(line1: str, line2: str, name: str = "") -> ParsedTLE:
    sat = Satrec.twoline2rv(line1, line2)
    n_rad_s = sat.no_kozai / 60.0  # rad/min -> rad/s
    sma = (MU_EARTH / (n_rad_s * n_rad_s)) ** (1.0 / 3.0)
    ecc = sat.ecco
    epoch = jd_to_datetime(sat.jdsatepoch, sat.jdsatepochF)
    import math

    return ParsedTLE(
        norad_id=sat.satnum,
        name=name.strip(),
        line1=line1.rstrip(),
        line2=line2.rstrip(),
        epoch=epoch,
        satrec=sat,
        mean_motion_rev_day=sat.no_kozai * 1440.0 / (2.0 * math.pi),
        ecc=ecc,
        incl_deg=math.degrees(sat.inclo),
        raan_deg=math.degrees(sat.nodeo),
        argp_deg=math.degrees(sat.argpo),
        bstar=sat.bstar,
        sma_km=sma,
        perigee_alt_km=sma * (1 - ecc) - R_EARTH,
        apogee_alt_km=sma * (1 + ecc) - R_EARTH,
    )


def parse_tle_text(text: str) -> list[ParsedTLE]:
    """Parse 3-line-element text (name, line1, line2 repeating) or bare 2LE."""
    out: list[ParsedTLE] = []
    lines = [ln.rstrip() for ln in text.splitlines() if ln.strip()]
    i = 0
    while i < len(lines):
        if lines[i].startswith("1 ") and i + 1 < len(lines) and lines[i + 1].startswith("2 "):
            name = lines[i - 1] if i > 0 and not lines[i - 1].startswith(("1 ", "2 ")) else ""
            try:
                out.append(parse_tle(lines[i], lines[i + 1], name))
            except Exception:
                pass  # malformed entry — skip, don't kill the ingest
            i += 2
        else:
            i += 1
    return out


# --- OMM (CelesTrak/Space-Track CSV) -> TLE text --------------------------
#
# Catalog numbers passed 99999 on 2026-07-11 and CelesTrak serves no TLE text
# for 6-digit objects, so ingest reads OMM CSV. Everything downstream (storage,
# training, the browser's SGP4, flight) consumes TLE lines, so each OMM record
# is written back as the TLE CelesTrak would have produced for it, with the
# catalog number in Alpha-5 form (A0001 = 100001; the USSF transition scheme,
# read natively by sgp4 and satellite.js). Alpha-5 ends at 339999.
#
# Fields are formatted from the OMM's own decimal strings with explicit
# rounding: sgp4.exporter.export_tle round-trips through radians and drops a
# digit of eccentricity on some records, which would change the stored TLE.

_ALPHA5 = "ABCDEFGHJKLMNPQRSTUVWXYZ"   # I and O are skipped


def alpha5(norad_id: int) -> str:
    if norad_id < 0 or norad_id > 339999:
        raise ValueError(f"catalog number {norad_id} has no 5-character TLE form")
    if norad_id < 100000:
        return f"{norad_id:05d}"
    return _ALPHA5[norad_id // 10000 - 10] + f"{norad_id % 10000:04d}"


def _checksum(line: str) -> str:
    s = sum(int(c) if c.isdigit() else (1 if c == "-" else 0) for c in line[:68])
    return line[:68] + str(s % 10)


def _exp_field(value: float) -> str:
    """TLE assumed-decimal exponent field: 0.12345e-3 -> ' 12345-3'."""
    if value == 0.0:
        return " 00000+0"
    sign = "-" if value < 0 else " "
    v = abs(value)
    e = math.floor(math.log10(v)) + 1
    m = round(v / 10.0 ** e * 1e5)
    if m >= 100000:
        m //= 10
        e += 1
    return f"{sign}{m:05d}{'-' if e < 0 else '+'}{abs(e)}"


def _ndot_field(value: float) -> str:
    s = f"{abs(value):.8f}"
    return ("-" if value < 0 else " ") + s[s.index("."):]


def _epoch_field(iso: str) -> str:
    dt = datetime.fromisoformat(iso.replace("Z", ""))
    start = datetime(dt.year, 1, 1)
    day = (dt - start).total_seconds() / 86400.0 + 1.0
    return f"{dt.year % 100:02d}{day:012.8f}"


def _intl_des(object_id: str) -> str:
    # "1998-067A" -> "98067A"; analyst objects have no designator
    if len(object_id) >= 9 and object_id[4] == "-":
        return (object_id[2:4] + object_id[5:]).ljust(8)[:8]
    return " " * 8


def omm_to_tle(rec: dict) -> tuple[str, str, str]:
    """(name, line1, line2) for one OMM record with CelesTrak's CSV keys."""
    sat = alpha5(int(rec["NORAD_CAT_ID"]))
    cls = (rec.get("CLASSIFICATION_TYPE") or "U")[:1]
    elset = int(rec.get("ELEMENT_SET_NO") or 999) % 10000
    rev = int(rec.get("REV_AT_EPOCH") or 0) % 100000
    # OMM carries 8 digits of eccentricity; CelesTrak's TLE text truncates to 7.
    # Decimal, because float(".0007394") * 1e7 can land just below 7394.
    ecc = int(Decimal(rec["ECCENTRICITY"]).scaleb(7).to_integral_value(rounding=ROUND_FLOOR))
    if ecc >= 10_000_000:
        raise ValueError("eccentricity >= 1")
    l1 = (f"1 {sat}{cls} {_intl_des(rec.get('OBJECT_ID') or '')} {_epoch_field(rec['EPOCH'])} "
          f"{_ndot_field(float(rec['MEAN_MOTION_DOT']))} {_exp_field(float(rec['MEAN_MOTION_DDOT']))} "
          f"{_exp_field(float(rec['BSTAR']))} {int(rec.get('EPHEMERIS_TYPE') or 0)} {elset:4d}0")
    l2 = (f"2 {sat} {float(rec['INCLINATION']):8.4f} {float(rec['RA_OF_ASC_NODE']):8.4f} {ecc:07d} "
          f"{float(rec['ARG_OF_PERICENTER']):8.4f} {float(rec['MEAN_ANOMALY']):8.4f} "
          f"{float(rec['MEAN_MOTION']):11.8f}{rev:5d}0")
    return (rec.get("OBJECT_NAME") or "").strip(), _checksum(l1), _checksum(l2)


def parse_omm_csv(text: str) -> list[ParsedTLE]:
    """Parse OMM CSV (CelesTrak FORMAT=csv) into ParsedTLEs with TLE text."""
    import csv
    import io

    out: list[ParsedTLE] = []
    for rec in csv.DictReader(io.StringIO(text)):
        try:
            name, l1, l2 = omm_to_tle(rec)
            out.append(parse_tle(l1, l2, name))
        except Exception:  # noqa: BLE001 -- one malformed record must not kill the ingest
            continue
    return out


def tle_age_days(tle_epoch: datetime, at: datetime) -> float:
    return (at - tle_epoch) / timedelta(days=1)

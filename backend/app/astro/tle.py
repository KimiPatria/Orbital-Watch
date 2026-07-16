"""TLE parsing and derived orbital elements (thin wrapper over sgp4)."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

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


def tle_age_days(tle_epoch: datetime, at: datetime) -> float:
    return (at - tle_epoch) / timedelta(days=1)

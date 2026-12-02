"""A synthetic close approach for the 3D uncertainty view.

The archive's real conjunctions are all in the past and not all of them are
close, so the view needs a scenario it can always show. This builds one
deterministically from a *real* asset TLE plus a *constructed* secondary:

1. TCA is placed `asset_age_days` after the asset's real TLE epoch, so the
   asset's uncertainty is that of a genuinely aged TLE.
2. The secondary's state at TCA is the asset's velocity rotated about the
   local vertical by `crossing_deg` (same speed, a crossing orbit), offset by
   `miss_m` perpendicular to the relative velocity -- so TCA is a true
   closest approach and the in-plane miss is exactly `miss_m`.
3. A TLE whose epoch is `object_age_days` before TCA is solved for so that
   SGP4 itself carries it onto that state: osculating elements as the first
   guess, then Gauss-Newton on (mean anomaly, RAAN, inclination, mean motion)
   against SGP4's position at TCA. The result is written as an ordinary
   two-line element set and parsed back, so screening, both uncertainty
   models and the Pc chain run on it unchanged. Field rounding in the TLE
   text leaves the achieved miss a few metres off the request; the achieved
   numbers are what is reported.

Nothing is written to the database. Every payload carries `synthetic` with
the construction parameters, and the secondary uses NORAD 99001 with the name
SYNTHETIC SECONDARY, which no catalogue object has. The uncertainty for it is
still a real model output: v2 from its orbit elements and age, PI-GAT with
the real catalogue as context but no TLE history for the object (it has
none).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from functools import lru_cache

import numpy as np
from sgp4.api import WGS72, Satrec
from sgp4.ext import rv2coe

from ..astro.tle import ParsedTLE, datetime_to_jd, parse_tle
from ..core.config import settings
from ..core.db import get_conn
from . import encounter_view

SYNTHETIC_NORAD = 99001
SYNTHETIC_NAME = "SYNTHETIC SECONDARY"
MU_WGS72 = 398600.8          # km^3/s^2, the constant SGP4 (WGS72) uses
JD_1949 = 2433281.5          # sgp4init's epoch origin, 1949-12-31 00:00 UT


@dataclass(frozen=True)
class SyntheticSpec:
    asset_norad: int = 62678          # FLOCK 4G-15, the README's worked example
    asset_age_days: float = 2.0       # asset TLE age at TCA
    object_age_days: float = 1.5      # secondary TLE age at TCA
    miss_m: float = 400.0             # in-plane miss at TCA
    crossing_deg: float = 60.0        # angle between the two velocities
    miss_axis: str = "radial"         # "radial": miss along the local vertical; "lateral": across it
    bstar: float = 1.0e-4             # the secondary's drag term (1/earth radii)

    def validate(self) -> None:
        if not (0.0 <= self.asset_age_days <= 10.0 and 0.05 <= self.object_age_days <= 10.0):
            raise ValueError("TLE ages must be within 0-10 d (secondary at least 0.05 d)")
        if not (0.0 <= self.miss_m <= 50_000.0):
            raise ValueError("miss_m must be within 0-50 km")
        if not (5.0 <= self.crossing_deg <= 175.0):
            raise ValueError("crossing_deg must be within 5-175 deg (near-co-orbital is not a short encounter)")
        if self.miss_axis not in ("radial", "lateral"):
            raise ValueError("miss_axis must be 'radial' or 'lateral'")


# ------------------------------------------------------------- TLE text --

def _checksum(line: str) -> int:
    return sum(int(c) if c.isdigit() else (1 if c == "-" else 0) for c in line[:68]) % 10


def _exp_field(x: float) -> str:
    """TLE implied-decimal exponent field, e.g. 1.0e-4 -> ' 10000-3'."""
    if x == 0.0:
        return " 00000+0"
    sign = "-" if x < 0 else " "
    e = math.floor(math.log10(abs(x))) + 1
    mant = abs(x) / 10.0 ** e
    m5 = int(round(mant * 1e5))
    if m5 >= 100000:
        m5 //= 10
        e += 1
    return f"{sign}{m5:05d}{'-' if e < 0 else '+'}{abs(e):1d}"


def _format_tle(satnum: int, epoch: datetime, incl_deg: float, raan_deg: float, ecc: float,
                argp_deg: float, ma_deg: float, n_rev_day: float, bstar: float) -> tuple[str, str]:
    yy = epoch.year % 100
    start = datetime(epoch.year, 1, 1, tzinfo=timezone.utc)
    doy = 1.0 + (epoch - start).total_seconds() / 86400.0
    l1 = (f"1 {satnum:05d}U 26999A   {yy:02d}{doy:012.8f}  .00000000  00000+0 "
          f"{_exp_field(bstar)} 0  999")
    ecc7 = f"{int(round(ecc * 1e7)):07d}"
    l2 = (f"2 {satnum:05d} {incl_deg % 360:8.4f} {raan_deg % 360:8.4f} {ecc7} "
          f"{argp_deg % 360:8.4f} {ma_deg % 360:8.4f} {n_rev_day:11.8f}    1")
    l1 = l1.ljust(68)[:68]
    l2 = l2.ljust(68)[:68]
    return l1 + str(_checksum(l1)), l2 + str(_checksum(l2))


# -------------------------------------------------------------- fitting --

def _elements(r: np.ndarray, v: np.ndarray) -> dict:
    """Osculating elements (rad, rad/min) from a TEME state, as a first guess."""
    p, a, ecc, incl, raan, argp, nu, m, arglat, truelon, lonper = rv2coe(list(r), list(v), MU_WGS72)
    ecc = max(min(ecc, 0.5), 1e-6)
    if not (0.0 <= argp < 2 * math.pi):            # undefined for circular orbits
        argp, m = 0.0, arglat
    if not (0.0 <= m < 2 * math.pi):
        m = arglat if 0.0 <= arglat < 2 * math.pi else 0.0
    return {"ecco": ecc, "argpo": argp, "inclo": incl, "mo": m,
            "no_kozai": math.sqrt(MU_WGS72 / a ** 3) * 60.0, "nodeo": raan}


def _satrec(epoch: datetime, el: dict, bstar: float) -> Satrec:
    jd, fr = datetime_to_jd(epoch)
    s = Satrec()
    s.sgp4init(WGS72, "i", SYNTHETIC_NORAD, jd + fr - JD_1949, bstar, 0.0, 0.0,
               el["ecco"], el["argpo"], el["inclo"], el["mo"], el["no_kozai"], el["nodeo"])
    return s


def _pos(sat: Satrec, t: datetime) -> np.ndarray:
    jd, fr = datetime_to_jd(t)
    e, r, _ = sat.sgp4(jd, fr)
    if e != 0:
        raise ValueError(f"SGP4 error {e} while fitting the synthetic TLE")
    return np.asarray(r, float)


def _fit_tle(r_target: np.ndarray, v_target: np.ndarray, t_star: datetime,
             epoch: datetime, bstar: float) -> tuple[str, str]:
    """A TLE at `epoch` that SGP4 carries onto (r_target, v_target) at `t_star`.

    Solved by continuation in the TLE's age: first for an epoch 0.25 d before
    TCA, seeded by osculating elements carried back by SGP4 (close enough over
    a quarter day), then with the age doubled each stage. Each later stage is
    seeded with the previous stage's *mean* elements moved to the new epoch by
    SGP4's own secular rates (mdot, nodedot, argpdot) -- nearly exact, where
    re-deriving osculating elements would restart up to 100 km off and let the
    solver wander to a wrong mean motion."""
    total = (t_star - epoch).total_seconds() / 86400.0
    ages = [min(0.25, total)]
    while ages[-1] < total:
        ages.append(min(ages[-1] * 2.0, total))
    at_tca = _satrec(t_star, _elements(r_target, v_target), bstar)
    el, prev_age = None, None
    for age in ages:
        ep = t_star - timedelta(days=age)
        if el is None:
            jd, fr = datetime_to_jd(ep)
            e, r0, v0 = at_tca.sgp4(jd, fr)
            if e != 0:
                raise ValueError(f"SGP4 error {e} carrying the synthetic orbit back to its epoch")
            seed = _elements(np.asarray(r0), np.asarray(v0))
        else:
            sat = _satrec(t_star - timedelta(days=prev_age), el, bstar)
            back_min = (age - prev_age) * 1440.0
            seed = dict(el, mo=(el["mo"] - sat.mdot * back_min) % (2 * math.pi),
                        nodeo=el["nodeo"] - sat.nodedot * back_min,
                        argpo=(el["argpo"] - sat.argpdot * back_min) % (2 * math.pi))
        el = _solve_elements(seed, r_target, v_target, t_star, ep, bstar)
        prev_age = age
    return _format_tle(
        SYNTHETIC_NORAD, epoch,
        math.degrees(el["inclo"]), math.degrees(el["nodeo"]), el["ecco"],
        math.degrees(el["argpo"]), math.degrees(el["mo"]),
        el["no_kozai"] * 1440.0 / (2 * math.pi), bstar)


def _solve_elements(el: dict, r_target: np.ndarray, v_target: np.ndarray, t_star: datetime,
                    epoch: datetime, bstar: float) -> dict:
    """Mean elements at `epoch` (starting from `el`) that SGP4 carries onto
    the target state at `t_star`."""

    # Gauss-Newton against SGP4 itself, matching position AND velocity at TCA
    # (so the crossing angle is the one asked for). Parameterised in
    # non-singular elements -- mean argument of latitude L = M + w and
    # (k, h) = e (cos w, sin w) -- because w is ill-defined at the near-zero
    # eccentricities LEO orbits have. Velocity residuals are weighted by
    # 1000 s, so 1 m/s counts like 1 km.
    def to_p(e: dict) -> np.ndarray:
        return np.array([e["mo"] + e["argpo"], e["nodeo"], e["inclo"], e["no_kozai"],
                         e["ecco"] * math.cos(e["argpo"]), e["ecco"] * math.sin(e["argpo"])])

    def from_p(p: np.ndarray) -> dict:
        ecc = max(math.hypot(p[4], p[5]), 1e-7)
        w = math.atan2(p[5], p[4])
        return {"mo": (p[0] - w) % (2 * math.pi), "argpo": w % (2 * math.pi), "nodeo": p[1],
                "inclo": p[2], "no_kozai": p[3], "ecco": ecc}

    target = np.concatenate([r_target, 1000.0 * v_target])

    def state(p: np.ndarray) -> np.ndarray:
        jd, fr = datetime_to_jd(t_star)
        e, r, v = _satrec(epoch, from_p(p), bstar).sgp4(jd, fr)
        if e != 0:
            raise ValueError(f"SGP4 error {e} while fitting the synthetic TLE")
        return np.concatenate([np.asarray(r), 1000.0 * np.asarray(v)])

    p = to_p(el)
    steps = np.array([1e-7, 1e-7, 1e-7, 1e-10, 1e-7, 1e-7])
    f0 = state(p)
    for _ in range(30):
        err = target - f0
        if np.linalg.norm(err) < 1e-4:          # 0.1 m and 0.1 mm/s
            break
        jac = np.empty((6, 6))
        for j in range(6):
            dp = np.zeros(6)
            dp[j] = steps[j]
            jac[:, j] = (state(p + dp) - f0) / steps[j]
        delta = np.linalg.lstsq(jac, err, rcond=None)[0]
        # Backtracking: the first guess can be far off (a retrograde crossing
        # carried back days), and a full step can leave SGP4's valid range.
        for _half in range(20):
            try:
                f1 = state(p + delta)
            except ValueError:
                f1 = None
            if f1 is not None and np.linalg.norm(target - f1) < np.linalg.norm(err):
                p, f0 = p + delta, f1
                break
            delta = 0.5 * delta
        else:
            break                               # no improving step: keep the best so far
    return from_p(p)


def _rotate(v: np.ndarray, axis: np.ndarray, ang: float) -> np.ndarray:
    k = axis / np.linalg.norm(axis)
    return v * math.cos(ang) + np.cross(k, v) * math.sin(ang) + k * np.dot(k, v) * (1 - math.cos(ang))


# ------------------------------------------------------------- scenario --

def _asset_tle(conn, norad: int) -> ParsedTLE:
    row = conn.execute("SELECT name, line1, line2 FROM tle_current WHERE norad_id=?", (norad,)).fetchone()
    if row is None:
        raise LookupError(f"no current TLE for asset {norad}")
    return parse_tle(row["line1"], row["line2"], row["name"] or "")


def build_scenario(spec: SyntheticSpec, conn=None) -> dict:
    """The synthetic encounter, as the inspector's payload (tracks +
    uncertainty) plus a `synthetic` block that says how it was made."""
    from ..campaign.planner import _locate_tca
    from ..services.screening import _hbr_for

    spec.validate()
    conn = conn or get_conn()
    asset = _asset_tle(conn, spec.asset_norad)
    t_star = asset.epoch + timedelta(days=spec.asset_age_days)
    jd, fr = datetime_to_jd(t_star)
    e, ra, va = asset.satrec.sgp4(jd, fr)
    if e != 0:
        raise ValueError(f"asset {spec.asset_norad} does not propagate to {t_star.isoformat()}")
    ra, va = np.asarray(ra), np.asarray(va)

    r_hat = ra / np.linalg.norm(ra)
    vb = _rotate(va, r_hat, math.radians(spec.crossing_deg))
    y = (vb - va) / np.linalg.norm(vb - va)
    base = r_hat if spec.miss_axis == "radial" else np.cross(y, r_hat)
    m_dir = base - np.dot(base, y) * y
    m_dir /= np.linalg.norm(m_dir)
    rb = ra + (spec.miss_m / 1000.0) * m_dir

    epoch_b = t_star - timedelta(days=spec.object_age_days)
    l1, l2 = _fit_tle(rb, vb, t_star, epoch_b, spec.bstar)
    obj = parse_tle(l1, l2, SYNTHETIC_NAME)

    tca = encounter_view.refine_tca(asset, obj, _locate_tca(asset, obj, t_star) or t_star)
    hbr_km = 2 * _hbr_for("PAYLOAD") / 1000.0       # both treated as payloads
    uq = encounter_view.uncertainty_at_tca(asset, obj, tca, hbr_km, encounter_view.default_models())
    # TLE field rounding costs metres; anything beyond that means the fit failed,
    # and a scenario that is not the one asked for must not be shown as if it were.
    off_m = abs(uq["plane"]["miss_plane_km"] * 1000.0 - spec.miss_m)
    if off_m > max(25.0, 0.05 * spec.miss_m) or abs((tca - t_star).total_seconds()) > 5.0:
        raise ValueError(
            f"could not construct this geometry (achieved miss {uq['plane']['miss_plane_km'] * 1000:.0f} m "
            f"vs {spec.miss_m:.0f} m requested); try a smaller secondary TLE age or crossing angle")
    tracks = encounter_view.encounter_tracks(
        [("asset", asset.norad_id, asset), ("object", SYNTHETIC_NORAD, obj)], tca)

    vb_tca = np.asarray(uq["models"]["v2"]["object"]["v_teme_kms"]) if uq["models"]["v2"].get("available") else vb
    va_tca = np.asarray(uq["models"]["v2"]["asset"]["v_teme_kms"]) if uq["models"]["v2"].get("available") else va
    cosang = float(np.dot(va_tca, vb_tca) / (np.linalg.norm(va_tca) * np.linalg.norm(vb_tca)))
    active = "pigat" if settings.uncertainty_model == "pigat" and uq["models"]["pigat"].get("available") else "v2"
    return {
        "id": -1,
        "tca": tca.isoformat(),
        "miss_km": uq["miss_km"],
        "rel_speed_kms": uq["rel_speed_kms"],
        "pc": uq["models"][active].get("pc"),
        **tracks,
        "uncertainty": uq,
        "synthetic": {
            "spec": asdict(spec),
            "note": ("Synthetic scenario: the asset and its TLE are real; the secondary is a "
                     "constructed orbit (NORAD 99001) placed to meet it. Not a real event and "
                     "not stored. The uncertainty shown is the models' genuine output for "
                     "these two TLEs."),
            "asset": {"norad_id": asset.norad_id, "name": asset.name,
                      "tle": [asset.line1, asset.line2], "epoch": asset.epoch.isoformat()},
            "object": {"norad_id": SYNTHETIC_NORAD, "name": SYNTHETIC_NAME,
                       "tle": [l1, l2], "epoch": obj.epoch.isoformat()},
            "requested_tca": t_star.isoformat(),
            "achieved": {"tca": tca.isoformat(), "miss_m": uq["miss_km"] * 1000.0,
                         "miss_plane_m": uq["plane"]["miss_plane_km"] * 1000.0,
                         "crossing_deg": math.degrees(math.acos(max(-1.0, min(1.0, cosang))))},
            "pc_model": active,
        },
    }


@lru_cache(maxsize=32)
def cached_scenario(spec: SyntheticSpec) -> dict:
    """Deterministic for a spec and the DB's current asset TLE; cached for the
    process (the PI-GAT context build for a new snapshot day costs ~8 s)."""
    return build_scenario(spec)

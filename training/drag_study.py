"""Is a learned drag-campaign policy worth building? (docs/drag-policy.md)

Runs the planner's own scoring (`planner._evaluate`, `_certification_failure`,
imported, not copied) on synthetic encounters for the steerable assets, and asks
two questions before any learning:

1. Does a schedule affect the outcome only through the displacement it delivers
   at closest approach? If so, choosing a schedule is a one-dimensional search.
2. How much does the planner's 81-schedule grid leave on the table, against a
   fine scan of that one dimension?

Usage:  python training/drag_study.py [--n 200]
        python training/drag_study.py --model pigat --replay study.json
            (the same encounters, scored with another uncertainty model)
        add --proxy to give the constructed secondary a real catalog object's
            uncertainty (docs/drag-policy.md, follow-up)
"""
from __future__ import annotations

import argparse
import json
import math
import time
from datetime import timedelta

import numpy as np

import _common
from app.astro.drag import DragSchedule, DragSegment
from app.campaign import planner, vehicles
from app.core.config import settings
from app.core.db import get_conn
from app.ml.uncertainty import UncertaintyModel
from app.services import spaceweather
from app.services.synthetic_encounter import SYNTHETIC_NORAD, SyntheticSpec, build_scenario
from app.astro.tle import parse_tle

OUT = _common.TRAINING_DATA_DIR / "drag_runs"


def scenario(rng) -> dict | None:
    """A random flagged encounter for a random steerable asset."""
    lead = float(rng.uniform(1.0, 7.0))
    return build(SyntheticSpec(
        asset_norad=int(rng.choice(vehicles.steerable_ids())),
        asset_age_days=lead + float(rng.uniform(0.1, 1.5)),       # planning starts after the TLE epoch
        object_age_days=lead + float(rng.uniform(0.1, 1.5)),
        miss_m=float(rng.uniform(20.0, 1000.0)),                  # flagged: miss under the 1 km gate
        crossing_deg=float(rng.uniform(15.0, 165.0)),
        miss_axis=str(rng.choice(["radial", "lateral"])),
    ), lead)


def build(spec: SyntheticSpec, lead: float) -> dict | None:
    try:
        sc = build_scenario(spec)
    except ValueError:
        return None
    s = sc["synthetic"]
    return {"spec": spec, "lead_days": lead, "asset": parse_tle(*s["asset"]["tle"]),
            "object": parse_tle(*s["object"]["tle"]), "tca": planner._as_utc(sc["tca"])}


def proxy_pool(conn, asset) -> list:
    """Real catalog objects that can be at the asset's altitude: perigee at most, and
    apogee at least, its mean altitude (25 km slack). Each one's latest TLE from up to
    2 days before the asset's epoch."""
    h = (asset.perigee_alt_km + asset.apogee_alt_km) / 2
    lo = (asset.epoch - timedelta(days=2)).isoformat()
    rows = conn.execute(
        "SELECT h.norad_id, h.line1, h.line2 FROM tle_history h JOIN ("
        " SELECT norad_id, MAX(epoch) AS e FROM tle_history WHERE epoch >= ? AND epoch <= ? GROUP BY norad_id"
        ") m ON h.norad_id = m.norad_id AND h.epoch = m.e ORDER BY h.norad_id",
        (lo, asset.epoch.isoformat())).fetchall()
    pool = []
    for r in rows:
        if r["norad_id"] in (asset.norad_id, SYNTHETIC_NORAD):
            continue
        try:
            t = parse_tle(r["line1"], r["line2"])
        except Exception:
            continue
        if t.perigee_alt_km - 25 <= h <= t.apogee_alt_km + 25:
            pool.append(t)
    return pool


class ProxySecondary:
    """The model, except that the constructed secondary (99001) gets the uncertainty
    of a real catalog object at the same TLE age. Its orbit is unchanged."""

    def __init__(self, base, proxy):
        self.base, self.proxy = base, proxy

    def _map(self, tle, at):
        if tle.norad_id == SYNTHETIC_NORAD:
            return self.proxy, self.proxy.epoch + (at - tle.epoch)
        return tle, at

    def sigma_for_tle(self, tle, at):
        return self.base.sigma_for_tle(*self._map(tle, at))

    def sigma_band_for_tle(self, tle, at):
        return self.base.sigma_band_for_tle(*self._map(tle, at))

    def quantile_for_tle(self, tle, at, level):
        return self.base.quantile_for_tle(*self._map(tle, at), level)

    @property
    def provenance(self) -> dict:
        return {**self.base.provenance, "secondary_uncertainty_proxy": self.proxy.norad_id}

    def __getattr__(self, name):
        return getattr(self.base, name)


class Context:
    """Everything `plan_campaign` sets up before it searches, for one scenario."""

    def __init__(self, conn, sc: dict, proxy=None):
        self.conn, self.sc = conn, sc
        self.asset, self.cand, self.tca = sc["asset"], sc["object"], sc["tca"]
        self.now = self.tca - timedelta(days=sc["lead_days"])
        self.vehicle = vehicles.for_asset(self.asset.norad_id)
        self.conditions = spaceweather.default_conditions()
        self.authority = planner.measure_authority(self.asset, self.vehicle, self.conditions)
        self.model = UncertaintyModel()
        self.base = ProxySecondary(self.model, proxy) if proxy is not None else self.model
        self.row = {"norad_id": self.asset.norad_id, "label": self.vehicle.label, "hbr_m": None}
        self.margin = settings.campaign_margin_sigma
        self.span = (self.tca - self.now).total_seconds()
        null = DragSchedule(self.now, self.vehicle.area_nominal_m2,
                            (DragSegment(0.0, self.span, self.vehicle.area_nominal_m2),), (1.0,))
        self.baseline = self.evaluate(null)

    def evaluate(self, sched: DragSchedule):
        return planner._evaluate(self.conn, self.asset, self.cand, self.row, self.base, sched,
                                 self.authority, self.tca, (self.tca - sched.t0).total_seconds(),
                                 0, self.conditions, self.margin)

    def verdict(self, sched: DragSchedule) -> dict | None:
        if planner._validity_error(self.asset, self.authority, sched, self.span, self.conditions):
            return None
        e = self.evaluate(sched)
        if e is None:
            return None
        fail = planner._certification_failure(self.baseline, e, self.margin)
        return {"d_km": e.displacement_km, "sigma_km": e.sigma_km, "pc_worst": e.pc_worst,
                "miss_worst": e.miss_worst, "fail": fail, "certified": fail is None}

    def grid(self) -> list[DragSchedule]:
        return planner._candidate_schedules(self.now, self.span, self.vehicle, lambda a, b: 1.0)

    def one_parameter(self, d_target_km: float) -> DragSchedule:
        """The schedule family for the fine scan: one held area from now until TCA,
        chosen to deliver exactly `d_target_km` (inside what the vehicle can do)."""
        v = self.vehicle
        unit = DragSchedule(self.now, v.area_nominal_m2, (DragSegment(0.0, self.span, v.area_nominal_m2 * 2),), (1.0,))
        per_unit = unit.displacement_m(self.span, self.authority.accel_nominal_m_s2) / 1000.0   # km per (A/A_nom - 1)
        area = v.clamp_area(v.area_nominal_m2 * (1.0 + d_target_km / per_unit))
        return DragSchedule(self.now, v.area_nominal_m2, (DragSegment(0.0, self.span, area),), (1.0,))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=None, help="encounters (default 200, or all of --replay)")
    ap.add_argument("--scan", type=int, default=161)
    ap.add_argument("--model", choices=["quantile", "pigat"], default="quantile")
    ap.add_argument("--replay", help="score the encounters of this earlier study file instead of new ones")
    ap.add_argument("--proxy", action="store_true", help="give the secondary a real object's uncertainty")
    args = ap.parse_args()
    settings.uncertainty_model = args.model          # read by UncertaintyModel() dispatch
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / ("study.json" if args.model == "quantile" and not args.replay and not args.proxy
                 else f"study_{args.model}{'_proxy' if args.proxy else ''}.json")
    pools: dict[int, list] = {}
    conn, rng = get_conn(), np.random.default_rng(0)
    replay = json.loads((OUT / args.replay).read_text()) if args.replay else None
    rows = []
    n = min(len(replay), args.n or len(replay)) if replay else (args.n or 200)
    while len(rows) < n:
        if replay:
            r = replay[len(rows)]
            sc = build(SyntheticSpec(**r["spec"]), r["lead_days"])
            if sc is None:
                raise SystemExit(f"replay encounter {len(rows)} no longer builds")
        else:
            sc = scenario(rng)
            if sc is None:
                continue
        proxy = None
        if args.proxy:
            a = sc["asset"]
            if a.norad_id not in pools:
                pools[a.norad_id] = proxy_pool(conn, a)
                print(f"proxy pool for {a.norad_id}: {len(pools[a.norad_id])} objects", flush=True)
            pool = pools[a.norad_id]
            proxy = pool[int(np.random.default_rng(1000 + len(rows)).integers(len(pool)))]
        ctx = Context(conn, sc, proxy)
        served = type(ctx.model).__name__
        if args.model == "pigat" and served != "PigatUncertaintyModel":
            raise SystemExit(f"PI-GAT was not served: {getattr(ctx.base, '_dispatch_note', None)}")
        if ctx.baseline is None or planner._clears_gate(ctx.baseline.pc, ctx.baseline.miss_km):
            if replay:                # keep the pairing: record it, with nothing to plan
                rows.append({"spec": r["spec"], "lead_days": r["lead_days"], "asset": ctx.vehicle.label,
                             "cleared_gate": True, "grid": [], "scan": []})
                continue
            continue                  # only flagged events get a plan
        t0 = time.time()
        grid = [dict(v, i=i) for i, v in enumerate(ctx.verdict(s) for s in ctx.grid()) if v]
        t_grid = time.time() - t0
        v = ctx.vehicle
        lo = ctx.one_parameter(-1e9).displacement_m(ctx.span, ctx.authority.accel_nominal_m_s2) / 1000
        hi = ctx.one_parameter(1e9).displacement_m(ctx.span, ctx.authority.accel_nominal_m_s2) / 1000
        t0 = time.time()
        scan = [x for x in (ctx.verdict(ctx.one_parameter(d)) for d in np.linspace(lo, hi, args.scan)) if x]
        t_scan = time.time() - t0
        rows.append({
            "spec": sc["spec"].__dict__, "lead_days": sc["lead_days"], "asset": v.label,
            "baseline_pc": ctx.baseline.pc, "baseline_miss_km": ctx.baseline.miss_km,
            "sigma_along_km": ctx.baseline.sigma_alongtrack_combined_km,
            "grid": grid, "scan": scan, "seconds_grid": t_grid, "seconds_scan": t_scan,
            "model": served, "context_mode": ctx.model.provenance.get("context_mode"),
            "proxy": proxy.norad_id if proxy is not None else None,
            "sigma_asset": ctx.baseline.event["sigma_asset"], "sigma_object": ctx.baseline.event["sigma_object"],
        })
        g, s = any(x["certified"] for x in grid), any(x["certified"] for x in scan)
        print(f"{len(rows):3d} {v.label} lead {sc['lead_days']:.1f} d  sigma {ctx.baseline.sigma_alongtrack_combined_km:6.1f} km  "
              f"grid {'CERT' if g else '----'} ({t_grid:.0f} s)  scan {'CERT' if s else '----'} ({t_scan:.0f} s)", flush=True)
        out.write_text(json.dumps(rows, default=str))


if __name__ == "__main__":
    main()

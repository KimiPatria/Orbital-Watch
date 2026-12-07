/** SGP4 in the browser. Positions are TEME km / km s^-1, the same frame and the
 * same WGS-72 propagator as the backend (checked to metres against it), so the
 * globe can scrub to any moment without asking the server. */
import { gstime, sgp4, twoline2satrec, type SatRec } from "satellite.js";

export type Vec3 = [number, number, number];
export interface State { r: Vec3; v: Vec3 }

export interface Sat { rec: SatRec; epochMs: number; periodMin: number }

const JD_UNIX = 2440587.5;
export const DAY_MS = 86_400_000;

export function makeSat(line1: string, line2: string): Sat {
  const rec = twoline2satrec(line1, line2);
  return {
    rec,
    epochMs: (rec.jdsatepoch - JD_UNIX) * DAY_MS,
    periodMin: (2 * Math.PI) / rec.no,
  };
}

/** State at a UTC time in ms, or null where SGP4 fails (decayed, bad TLE).
 * Takes minutes since epoch rather than a Date: a Date rounds to whole
 * milliseconds, which is 8 m of track at orbital speed. */
export function stateAt(sat: Sat, tMs: number): State | null {
  const s = sgp4(sat.rec, (tMs - sat.epochMs) / 60_000);
  if (sat.rec.error || typeof s.position !== "object" || typeof s.velocity !== "object") return null;
  const { position: p, velocity: v } = s;
  if (!Number.isFinite(p.x)) return null;
  return { r: [p.x, p.y, p.z], v: [v.x, v.y, v.z] };
}

/** Exact closest approach near `tMs`: Newton on rel_r . rel_v = 0. */
export function refineTca(a: Sat, b: Sat, tMs: number): { tca: number; missKm: number; speedKms: number } | null {
  let t = tMs;
  for (let i = 0; i < 12; i++) {
    const s = relative(a, b, t);
    if (!s) return null;
    const dt = Math.max(-30, Math.min(30, -s.rv / Math.max(s.vv, 1e-12)));
    t += dt * 1000;
    if (Math.abs(dt) < 1e-6) break;
  }
  const s = relative(a, b, t);
  return s && { tca: t, missKm: Math.sqrt(s.rr), speedKms: Math.sqrt(s.vv) };
}

function relative(a: Sat, b: Sat, t: number) {
  const p = stateAt(a, t), q = stateAt(b, t);
  if (!p || !q) return null;
  let rr = 0, rv = 0, vv = 0;
  for (let i = 0; i < 3; i++) {
    const r = q.r[i] - p.r[i], v = q.v[i] - p.v[i];
    rr += r * r; rv += r * v; vv += v * v;
  }
  return { rr, rv, vv };
}

/** One revolution of inertial positions centred on `tMs`. */
export function orbitPath(sat: Sat, tMs: number, n = 180): Vec3[] {
  const span = sat.periodMin * 60_000;
  const out: Vec3[] = [];
  for (let i = 0; i <= n; i++) {
    const s = stateAt(sat, tMs - span / 2 + (span * i) / n);
    if (s) out.push(s.r);
  }
  return out;
}

export function gmst(tMs: number): number {
  return gstime(tMs / DAY_MS + JD_UNIX);
}

/** Unit vector to the Sun (low-precision almanac, ~0.01 deg): lights the globe
 * so day and night on it are real. */
export function sunDirection(tMs: number): Vec3 {
  const d = tMs / DAY_MS + JD_UNIX - 2451545.0;
  const rad = Math.PI / 180;
  const g = (357.529 + 0.98560028 * d) * rad;
  const lon = (280.459 + 0.98564736 * d + 1.915 * Math.sin(g) + 0.02 * Math.sin(2 * g)) * rad;
  const eps = (23.439 - 3.6e-7 * d) * rad;
  return [Math.cos(lon), Math.cos(eps) * Math.sin(lon), Math.sin(eps) * Math.sin(lon)];
}

/** Sub-satellite point, spherical Earth (display only). */
export function subPoint(r: Vec3, tMs: number): { lat: number; lon: number; altKm: number } {
  const R = Math.hypot(...r);
  let lon = ((Math.atan2(r[1], r[0]) - gmst(tMs)) * 180) / Math.PI;
  lon = ((((lon + 180) % 360) + 360) % 360) - 180;
  return { lat: (Math.asin(r[2] / R) * 180) / Math.PI, lon, altKm: R - 6371 };
}

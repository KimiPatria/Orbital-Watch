import * as THREE from "three";
import { feature } from "topojson-client";
import type { Topology, GeometryCollection } from "topojson-specification";
import type { Feature, FeatureCollection, MultiPolygon, Polygon } from "geojson";
import landTopo from "world-atlas/land-10m.json";

type Ring = [number, number][];

let cachedRings: Ring[] | null = null;

/** Parses Natural Earth 10m land (via world-atlas, the finest resolution it
 * ships) once and caches the closed [lon, lat] rings (degrees) — each ring
 * traces one landmass or lake boundary. Shared by coastlineSegments() and
 * landMaskTexture() so the ~400k-point parse only happens once. */
function getLandRings(): Ring[] {
  if (cachedRings) return cachedRings;
  const topology = landTopo as unknown as Topology<{ land: GeometryCollection }>;
  const geo = feature(topology, topology.objects.land) as
    | Feature<MultiPolygon | Polygon>
    | FeatureCollection<MultiPolygon | Polygon>;
  const features = geo.type === "FeatureCollection" ? geo.features : [geo];

  const rings: Ring[] = [];
  for (const f of features) {
    const geom = f.geometry;
    if (!geom) continue;
    if (geom.type === "Polygon") {
      for (const ring of geom.coordinates) rings.push(ring as Ring);
    } else if (geom.type === "MultiPolygon") {
      for (const poly of geom.coordinates) for (const ring of poly) rings.push(ring as Ring);
    }
  }
  cachedRings = rings;
  return rings;
}

function llToXyz(lonDeg: number, latDeg: number, radius: number): [number, number, number] {
  const lon = (lonDeg * Math.PI) / 180;
  const lat = (latDeg * Math.PI) / 180;
  const cosLat = Math.cos(lat);
  return [
    radius * cosLat * Math.cos(lon),
    radius * cosLat * Math.sin(lon),
    radius * Math.sin(lat),
  ];
}

/** Builds line-segment endpoint pairs (for a THREE.LineSegments buffer) tracing
 * Earth's coastlines, in an Earth-fixed (ECEF) frame where +Z is the polar
 * axis. Rotate the result by GMST (as the lat/long graticule already is) to
 * align with the TEME frame at the render epoch. */
export function coastlineSegments(radius: number): Float32Array {
  const segs: number[] = [];
  for (const ring of getLandRings()) {
    for (let i = 0; i < ring.length; i++) {
      const [lon0, lat0] = ring[i];
      const [lon1, lat1] = ring[(i + 1) % ring.length];
      segs.push(...llToXyz(lon0, lat0, radius), ...llToXyz(lon1, lat1, radius));
    }
  }
  return new Float32Array(segs);
}

/** Unwraps a ring's longitudes to a contiguous run (no jump back across
 * ±180°) so a landmass crossing the antimeridian (Russia, Alaska) traces a
 * straight path instead of a seam-spanning streak. */
function unwrapRing(ring: Ring): Ring {
  const out: Ring = [ring[0]];
  let prevLon = ring[0][0];
  for (let i = 1; i < ring.length; i++) {
    let [lon, lat] = ring[i];
    while (lon - prevLon > 180) lon -= 360;
    while (lon - prevLon < -180) lon += 360;
    out.push([lon, lat]);
    prevLon = lon;
  }
  return out;
}

function darken(hex: string, factor: number): string {
  const n = parseInt(hex.replace("#", ""), 16);
  const r = Math.round(((n >> 16) & 255) * factor);
  const g = Math.round(((n >> 8) & 255) * factor);
  const b = Math.round((n & 255) * factor);
  return `rgb(${r}, ${g}, ${b})`;
}

/** Rasterizes an equirectangular land/ocean mask (u = (lon+180)/360, v =
 * (90-lat)/180) matching earthSphereGeometry()'s UVs exactly, so the fill
 * lines up with coastlineSegments() drawn on top. Both land and ocean get a
 * subtle vertical gradient (darker toward the poles) for a bit of visual
 * depth instead of a flat color block.
 *
 * All ~4000 land rings are batched into a single path + single fill() call —
 * doing it per-ring at 10m resolution (~400k points total) is a real cost.
 * Only rings that actually straddle the antimeridian get the extra two
 * ±360°-shifted copies (still needed so those don't streak across the
 * canvas); ordinary rings draw once. */
export function landMaskTexture(width: number, height: number, landColor: string, oceanColor: string): THREE.CanvasTexture {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d")!;

  const poleGradient = (base: string) => {
    const g = ctx.createLinearGradient(0, 0, 0, height);
    const pole = darken(base, 0.55);
    g.addColorStop(0, pole);
    g.addColorStop(0.5, base);
    g.addColorStop(1, pole);
    return g;
  };

  ctx.fillStyle = poleGradient(oceanColor);
  ctx.fillRect(0, 0, width, height);

  ctx.beginPath();
  for (const ring of getLandRings()) {
    const unwrapped = unwrapRing(ring);
    const minLon = Math.min(...unwrapped.map((p) => p[0]));
    const maxLon = Math.max(...unwrapped.map((p) => p[0]));
    const shifts = minLon < -180 || maxLon > 180 ? [-1, 0, 1] : [0];
    for (const shift of shifts) {
      for (let i = 0; i < unwrapped.length; i++) {
        const [lon, lat] = unwrapped[i];
        const px = ((lon + 180) / 360 + shift) * width;
        const py = ((90 - lat) / 180) * height;
        if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      }
      ctx.closePath();
    }
  }
  ctx.fillStyle = poleGradient(landColor);
  ctx.fill();

  const tex = new THREE.CanvasTexture(canvas);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;
  return tex;
}

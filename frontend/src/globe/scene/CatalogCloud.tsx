import { useFrame, useThree, type ThreeEvent } from "@react-three/fiber";
import { useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import { api } from "../../api";
import { KM } from "../../components/orbitScene";
import { clock, useClock } from "../clock";
import { makeSat } from "../orbit";
import { select, setState, useGlobe, type ColorBy } from "../store";
import { dotTexture } from "./bits";

export const TYPE_COLOR: Record<string, string> = {
  PAY: "#3987e5", "R/B": "#c98500", DEB: "#8f99a8", UNK: "#5f6b7c",
};
/** Sequential ramp (one hue, brighter = more) for sigma and TLE age. */
export const RAMP: [string, string] = ["#1b3f73", "#cfe3ff"];
/** Log range of the along-track sigma ramp, km. */
export const SIGMA_RANGE: [number, number] = [0.5, 100];
export const AGE_MAX_D = 12;
const NO_DATA = new THREE.Color("#3a414b");

const MU = 398600.4418;
/** Past this, re-propagate; the two-body step between snapshots is then under a
 * kilometre off, far below a pixel. */
const REFRESH_S = 40;
const HOLD_S = 400;

/** Every catalogued object, moving: SGP4 for all of them in a worker, with a
 * two-body step between snapshots. Hover names one, click selects it. */
export function CatalogCloud(props: { pickable: boolean }) {
  const catalog = useGlobe((s) => s.catalog)!;
  const colorBy = useGlobe((s) => s.layers.colorBy);
  const geoRef = useRef<THREE.BufferGeometry>(null);
  const points = useRef<THREE.Points>(null);
  const { raycaster, camera } = useThree();
  const n = catalog.count;

  const snap = useRef<{ t: number; r: Float32Array; v: Float32Array } | null>(null);
  const job = useRef<{ worker: Worker; busy: boolean } | null>(null);
  const drawn = useRef(NaN);

  useEffect(() => {
    const worker = new Worker(new URL("../propagate.worker.ts", import.meta.url), { type: "module" });
    job.current = { worker, busy: true };
    worker.onmessage = (e) => {
      snap.current = e.data;
      drawn.current = NaN;
      if (job.current) job.current.busy = false;
    };
    worker.postMessage({ lines: [catalog.line1, catalog.line2], t: clock.t });
    return () => { worker.terminate(); job.current = null; snap.current = null; };
  }, [catalog]);

  const geometry = useMemo(() => {
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(n * 3), 3));
    g.setAttribute("color", new THREE.BufferAttribute(new Float32Array(n * 3), 3));
    // objects move every frame and some fail to propagate: never auto-computed
    g.boundingSphere = new THREE.Sphere(new THREE.Vector3(), 1000);
    return g;
  }, [n]);

  useColors(geometry, colorBy);

  useFrame(() => {
    raycaster.params.Points.threshold = Math.max(camera.position.length() - 5, 1) * 0.006;
    const s = snap.current, j = job.current;
    const dt = s ? (clock.t - s.t) / 1000 : Infinity;
    if (j && !j.busy && Math.abs(dt) > REFRESH_S) {
      j.busy = true;
      // aim where the clock will be when the answer lands
      j.worker.postMessage({ t: clock.t + clock.rate * 100 });
    }
    if (!s || drawn.current === clock.t || Math.abs(dt) > HOLD_S) return;
    drawn.current = clock.t;
    const out = geometry.attributes.position.array as Float32Array;
    const { r, v } = s;
    for (let i = 0; i < n; i++) {
      const k = 3 * i;
      const x = r[k], y = r[k + 1], z = r[k + 2];
      if (x !== x) { out[k] = out[k + 1] = out[k + 2] = 0; continue; } // NaN: park it inside the Earth
      const d2 = x * x + y * y + z * z;
      const w = (MU * dt * dt) / (d2 * Math.sqrt(d2));
      const fr = (1 - w / 2) * KM, gv = dt * (1 - w / 6) * KM;
      out[k] = x * fr + v[k] * gv;
      out[k + 1] = y * fr + v[k + 1] * gv;
      out[k + 2] = z * fr + v[k + 2] * gv;
    }
    geometry.attributes.position.needsUpdate = true;
  });

  const nearest = (e: ThreeEvent<PointerEvent | MouseEvent>) => {
    let best: number | null = null, d = Infinity;
    for (const x of e.intersections) {
      if (x.object === points.current && x.index !== undefined && (x.distanceToRay ?? 0) < d) {
        d = x.distanceToRay ?? 0; best = x.index;
      }
    }
    return best === null ? null : catalog.norad[best];
  };
  const pick = props.pickable ? {
    onPointerMove: (e: ThreeEvent<PointerEvent>) => {
      if (overMarker(e)) { setState({ hover: null }); return; }
      e.stopPropagation(); setState({ hover: nearest(e) });
    },
    onPointerOut: () => setState({ hover: null }),
    onClick: (e: ThreeEvent<MouseEvent>) => {
      if (e.delta > 4 || overMarker(e)) return; // a drag, or a marker's click
      e.stopPropagation();
      const norad = nearest(e);
      if (norad !== null) select({ kind: "object", norad });
    },
  } : { raycast: () => null };

  return (
    <points ref={points} geometry={geometry} frustumCulled={false} {...pick}>
      <pointsMaterial size={2.4} sizeAttenuation={false} vertexColors map={dotTexture()}
        alphaTest={0.3} transparent opacity={0.85} depthWrite={false} />
    </points>
  );
}

/** Is a conjunction marker or watched asset also under the pointer? */
const overMarker = (e: ThreeEvent<PointerEvent | MouseEvent>) =>
  e.intersections.some((x) => x.object.userData.marker);

function useColors(geometry: THREE.BufferGeometry, colorBy: ColorBy) {
  const catalog = useGlobe((s) => s.catalog)!;
  const day = useClock(6 * 3_600_000);
  const [sigma, setSigma] = useState<(number | null)[] | null>(null);

  useEffect(() => {
    if (colorBy !== "sigma") return;
    let alive = true;
    setSigma(null);
    api.globeSigma(new Date(clock.t).toISOString())
      .then((d) => alive && setSigma(d.sigma_s_km)).catch(() => alive && setSigma([]));
    return () => { alive = false; };
  }, [colorBy, day, catalog]);

  const epochs = useMemo(
    () => (colorBy === "age" ? catalog.line1.map((l, i) => {
      try { return makeSat(l, catalog.line2[i]).epochMs; } catch { return NaN; }
    }) : null), [colorBy, catalog]);

  useEffect(() => {
    const out = geometry.attributes.color.array as Float32Array;
    const lo = new THREE.Color(RAMP[0]), hi = new THREE.Color(RAMP[1]), c = new THREE.Color();
    const types = Object.fromEntries(Object.entries(TYPE_COLOR).map(([k, v]) => [k, new THREE.Color(v)]));
    const [a, b] = SIGMA_RANGE.map(Math.log);
    for (let i = 0; i < catalog.count; i++) {
      let w: number | null = null;
      if (colorBy === "sigma") {
        const s = sigma?.[i];
        if (s != null) w = (Math.log(Math.max(s, SIGMA_RANGE[0])) - a) / (b - a);
      } else if (colorBy === "age" && epochs) {
        const d = (clock.t - epochs[i]) / 86_400_000;
        if (d >= 0 && d <= AGE_MAX_D) w = d / AGE_MAX_D;
      }
      const col = colorBy === "type" ? types[catalog.type[i]] ?? types.UNK
        : w === null ? NO_DATA : c.copy(lo).lerp(hi, Math.min(1, w));
      out[3 * i] = col.r; out[3 * i + 1] = col.g; out[3 * i + 2] = col.b;
    }
    geometry.attributes.color.needsUpdate = true;
  }, [geometry, colorBy, catalog, sigma, epochs, day]);
}

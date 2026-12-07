import { OrbitControls } from "@react-three/drei";
import { useFrame, useThree } from "@react-three/fiber";
import { useEffect, useRef, type ElementRef } from "react";
import * as THREE from "three";
import { KM, PREFERS_REDUCED } from "../../components/orbitScene";
import { planeSigmas } from "../../components/uncertaintyScene";
import { stateAt } from "../orbit";
import { getState, satOf, useGlobe, type Encounter, type ViewMode } from "../store";
import { clock } from "../clock";
import { tcaMid } from "./EncounterLayer";

const FLY_S = 1.1;
const GLOBE_DIST = 19;
/** Zoom limits: [globe, close views]. GEO is at 42 units, the highest orbits past 120. */
const LIMITS = { globe: [7, 300], close: [2e-5, 30] } as const;
const HALF_FOV = Math.tan((45 / 2) * (Math.PI / 180));

interface Pose { target: THREE.Vector3; dir: THREE.Vector3; dist: number }

/** Camera framings (see `setView`). Moves between them are flown with the
 * distance interpolated in log space, because they span Earth-sized to
 * metre-sized scenes. */
export function CameraRig() {
  const view = useGlobe((s) => s.view);
  const enc = useGlobe((s) => s.encounter);
  const object = useGlobe((s) => (s.selection?.kind === "object" ? s.selection.norad : null));
  const { camera } = useThree();
  const controls = useRef<ElementRef<typeof OrbitControls>>(null);
  const fly = useRef<{ from: Pose; to: Pose; t: number } | null>(null);
  const encKey = enc && `${enc.source}:${enc.id}:${enc.tca}`;
  // the close framings are sized by the covariance, which arrives after the tracks
  const uqReady = !!enc?.uq;

  const go = (to: Pose) => {
    const c = controls.current;
    if (!c) return;
    const off = camera.position.clone().sub(c.target);
    const from: Pose = { target: c.target.clone(), dist: off.length(), dir: off.normalize() };
    c.minDistance = 0; c.maxDistance = Infinity;
    fly.current = { from, to, t: PREFERS_REDUCED ? FLY_S : 0 };
  };

  useEffect(() => {
    if (view === "globe") {
      const c = controls.current;
      const at = enc ? tcaMid(enc) : object !== null ? objectAt(object) : null;
      const facing = at?.clone().normalize();
      const back = c && c.target.lengthSq() > 1e-6;
      if (!facing && !back) return; // nothing asked for a move: leave the user's view alone
      const dir = facing ?? camera.position.clone().normalize();
      dir.z = THREE.MathUtils.clamp(dir.z, -0.85, 0.85);
      // far enough out that a high satellite is in front of the camera, not behind it
      const dist = Math.max(back ? GLOBE_DIST : THREE.MathUtils.clamp(camera.position.length(), 11, 30),
        (at?.length() ?? 0) * 1.6);
      go({ target: new THREE.Vector3(), dir: dir.normalize(), dist });
    } else if (enc) {
      go(framing(view, enc, (camera as THREE.PerspectiveCamera).aspect));
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [view, encKey, object, view === "globe" ? null : uqReady]);

  useFrame((_, dt) => step(dt));

  const step = (dt: number) => {
    const f = fly.current, c = controls.current;
    if (!f || !c) return;
    f.t = Math.min(f.t + dt, FLY_S);
    const x = f.t / FLY_S, k = x * x * (3 - 2 * x);
    c.target.lerpVectors(f.from.target, f.to.target, k);
    const dist = Math.exp(THREE.MathUtils.lerp(Math.log(f.from.dist), Math.log(f.to.dist), k));
    const dir = f.from.dir.clone().lerp(f.to.dir, k);
    if (dir.lengthSq() < 1e-4) dir.copy(f.to.dir);
    camera.position.copy(dir.normalize().multiplyScalar(dist).add(c.target));
    if (x >= 1) {
      fly.current = null;
      [c.minDistance, c.maxDistance] = LIMITS[view === "globe" ? "globe" : "close"];
    }
    c.update();
  };

  return (
    <OrbitControls ref={controls} enableDamping dampingFactor={0.1} enablePan={false}
      minDistance={LIMITS.globe[0]} maxDistance={LIMITS.globe[1]}
      // the user took over mid-move: finish it first, or they are left inside the Earth
      onStart={() => step(FLY_S)} />
  );
}

function objectAt(norad: number): THREE.Vector3 | null {
  const sat = satOf(norad);
  const s = sat && stateAt(sat, clock.t);
  return s ? new THREE.Vector3(...s.r).multiplyScalar(KM) : null;
}

function framing(view: ViewMode, enc: Encounter, aspect: number): Pose {
  const target = tcaMid(enc);
  const up = target.clone().normalize();
  const { model, k } = getState().uq;
  const m = enc.uq?.models[model];
  /** Distance that shows `km` either side of the centre, with a margin. */
  const fit = (km: number) => (km * 1.15 * KM) / (HALF_FOV * Math.min(1, aspect));
  const sigma = m?.available ? planeSigmas(m.plane.cov_km2)[0] : 0;
  const needle = m?.available
    ? Math.max(m.asset.bands.nominal?.axes_rsw[0].sigma_km ?? 0, m.object.bands.nominal?.axes_rsw[0].sigma_km ?? 0) : 0;
  if (view === "plane" && enc.uq) {
    // along the relative velocity: the plane the Pc integral is taken in, face-on.
    // A hair off axis so the fixed +z up never lines up with the view.
    const dir = new THREE.Vector3(...enc.uq.plane.normal).add(new THREE.Vector3(0, 0, 0.02)).normalize();
    return { target, dir, dist: fit(Math.max(3 * sigma + enc.missKm, 0.2)) };
  }
  if (view === "above") {
    return { target, dir: up.add(new THREE.Vector3(0, 0, 0.02)).normalize(), dist: fit(Math.max(needle * k, 5)) };
  }
  const dir = up.add(new THREE.Vector3(0, 0, 0.45)).normalize();
  return { target, dir, dist: Math.max(enc.missKm * 6, sigma * 5, 12) * KM };
}

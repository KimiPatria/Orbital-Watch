import { useMemo, useRef, type MutableRefObject } from "react";
import * as THREE from "three";
import { useFrame } from "@react-three/fiber";
import { coastlineSegments, landMaskTexture } from "../coastlines";
import { earthSphereGeometry } from "../earthSphere";

/** Shared pieces of the 3D orbital scenes (main map + encounter inspector).
 * Scene scale: 1 unit = 1000 km (Earth radius ≈ 6.371). All positions come
 * from the backend in TEME km; we render TEME directly with z up. */
export const KM = 1 / 1000;
export const R_EARTH = 6371 * KM;

/** Earth's sidereal rotation rate, rad/s. A time-lapse advances one shared
 * simulated clock: satellites fly along their propagated tracks and the Earth
 * spins at this rate on the same clock, so the scene stays physically
 * consistent with the snapshot epoch — sped up, never faked. */
export const EARTH_RATE = 7.2921159e-5;

export const PREFERS_REDUCED =
  typeof window !== "undefined" &&
  window.matchMedia("(prefers-reduced-motion: reduce)").matches;

export type SimRef = MutableRefObject<number>;

/** Advances the shared simulated clock (seconds) every rendered frame. */
export function SimDriver(props: { sim: SimRef; speed: number }) {
  useFrame((_, delta) => {
    props.sim.current += delta * props.speed;
  });
  return null;
}

export function Earth(props: { gmst0: number; sim: SimRef }) {
  // No image assets to fetch (self-contained): a raster land/ocean fill drawn
  // at runtime from bundled coastline data, a faint lat/long graticule,
  // line-drawn coastline borders, and an additive atmosphere shell. All of it
  // is built on earthSphereGeometry()'s Earth-fixed (ECEF, z-up) axes and
  // spins together with GMST to align with the TEME frame the rest of the
  // scene renders in — unlike three.js's default SphereGeometry, whose pole
  // axis is Y and would leave the grid/fill misaligned with the true poles.
  const gridGeo = useMemo(
    () => new THREE.WireframeGeometry(earthSphereGeometry(R_EARTH * 1.001, 36, 24)),
    [],
  );
  const oceanGeo = useMemo(() => earthSphereGeometry(R_EARTH, 96, 48), []);
  const coastlines = useMemo(() => coastlineSegments(R_EARTH * 1.003), []);
  const landTexture = useMemo(() => landMaskTexture(2048, 1024, "#25332a", "#0e2338"), []);

  const spinRef = useRef<THREE.Group>(null);
  const atmoMat = useRef<THREE.MeshBasicMaterial>(null);
  useFrame(({ clock }) => {
    if (spinRef.current) {
      spinRef.current.rotation.z = props.gmst0 + props.sim.current * EARTH_RATE;
    }
    if (atmoMat.current) {
      atmoMat.current.opacity = 0.07 + 0.025 * Math.sin(clock.elapsedTime * 0.9);
    }
  });

  return (
    <group>
      <group ref={spinRef}>
        <mesh geometry={oceanGeo}>
          <meshStandardMaterial map={landTexture} roughness={0.9} metalness={0.1} />
        </mesh>
        <lineSegments geometry={gridGeo}>
          <lineBasicMaterial color="#1d4d7d" transparent opacity={0.25} />
        </lineSegments>
        <lineSegments>
          <bufferGeometry>
            <bufferAttribute attach="attributes-position" args={[coastlines, 3]} />
          </bufferGeometry>
          <lineBasicMaterial color="#5ecbff" transparent opacity={0.85} />
        </lineSegments>
      </group>
      <mesh>
        <sphereGeometry args={[R_EARTH * 1.03, 48, 32]} />
        <meshBasicMaterial ref={atmoMat} color="#2a6db5" transparent opacity={0.07}
          side={THREE.BackSide} blending={THREE.AdditiveBlending} depthWrite={false} />
      </mesh>
    </group>
  );
}

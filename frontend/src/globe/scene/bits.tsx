/** Small drawing pieces shared by the scene layers. */
import { Line } from "@react-three/drei";
import { useFrame, type ThreeEvent } from "@react-three/fiber";
import { useMemo, useRef, type MutableRefObject } from "react";
import * as THREE from "three";
import { KM } from "../../components/orbitScene";
import type { Kin } from "../../components/uncertaintyScene";
import { useClock } from "../clock";
import { orbitPath, type Sat, type Vec3 } from "../orbit";

let dot: THREE.Texture | null = null;
/** Round sprite so GL points render as discs. */
export function dotTexture(): THREE.Texture {
  if (dot) return dot;
  const c = document.createElement("canvas");
  c.width = c.height = 64;
  const g = c.getContext("2d")!;
  g.fillStyle = "#fff";
  g.beginPath();
  g.arc(32, 32, 30, 0, Math.PI * 2);
  g.fill();
  return (dot = new THREE.CanvasTexture(c));
}

const ORIGIN = new Float32Array(3);

/** A constant-pixel disc, fixed at `at` or riding `kin`. */
export function Dot(props: {
  at?: Vec3 | THREE.Vector3;
  kin?: MutableRefObject<Kin>;
  size: number;
  color: string;
  ring?: boolean;
  onClick?: (e: ThreeEvent<MouseEvent>) => void;
}) {
  const ref = useRef<THREE.Points>(null);
  useFrame(() => { if (props.kin) ref.current?.position.copy(props.kin.current.p); });
  const at = props.at instanceof THREE.Vector3 ? props.at : props.at ? new THREE.Vector3(...props.at) : undefined;
  return (
    <points ref={ref} position={at} frustumCulled={false} renderOrder={5}
      userData={{ marker: !!props.onClick }}
      onClick={props.onClick} raycast={props.onClick ? undefined : () => null}>
      <bufferGeometry>
        <bufferAttribute attach="attributes-position" args={[ORIGIN, 3]} />
      </bufferGeometry>
      <pointsMaterial size={props.size} sizeAttenuation={false} color={props.color}
        map={dotTexture()} alphaTest={0.4} transparent opacity={props.ring ? 0.35 : 1} depthWrite={false} />
    </points>
  );
}

/** One revolution of an orbit around the scene clock, redrawn as it drifts. */
export function OrbitLine(props: { sat: Sat; color: string; width?: number; opacity?: number }) {
  const bucket = useClock((props.sat.periodMin * 60_000) / 3);
  const pts = useMemo(
    () => orbitPath(props.sat, bucket).map((p) => [p[0] * KM, p[1] * KM, p[2] * KM] as Vec3),
    [props.sat, bucket]);
  if (pts.length < 2) return null;
  return (
    <Line points={pts} color={props.color} lineWidth={props.width ?? 1} transparent
      opacity={props.opacity ?? 0.5} raycast={() => null} />
  );
}

/** Line segments whose endpoints are rewritten every frame. `write` fills the
 * array (xyz per endpoint, relative to `origin`) and returns the endpoint count. */
export function LiveSegments(props: {
  max: number;
  color: string;
  opacity?: number;
  origin?: THREE.Vector3;
  /** Also drawn behind the Earth. */
  through?: boolean;
  write: (out: Float32Array) => number;
}) {
  const geo = useMemo(() => {
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(props.max * 6), 3));
    return g;
  }, [props.max]);
  useFrame(() => {
    const attr = geo.attributes.position as THREE.BufferAttribute;
    geo.setDrawRange(0, props.write(attr.array as Float32Array));
    attr.needsUpdate = true;
  });
  return (
    <lineSegments geometry={geo} position={props.origin} frustumCulled={false} raycast={() => null}>
      <lineBasicMaterial color={props.color} transparent opacity={props.opacity ?? 0.9} depthTest={!props.through} />
    </lineSegments>
  );
}

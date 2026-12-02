/** 3D drawing of position uncertainty: ellipsoids that ride the objects,
 * the encounter plane at TCA, and a Gaussian sample cloud.
 *
 * Everything is drawn at true scale (scene units are KM = 1/1000 of a km)
 * unless a caller passes an explicit, labelled `exaggerate` factor. The
 * covariances come from the backend's uncertainty models; nothing here is
 * modelled, only rotated, scaled and drawn.
 *
 * Frames. The models give covariances in each object's RSW frame (radial,
 * along-track, cross-track). An ellipsoid that rides a moving object is
 * re-oriented every frame from that object's *current* position and velocity,
 * so it turns with the orbit exactly as the RSW frame does. The encounter
 * plane is fixed at TCA, perpendicular to the relative velocity, in the basis
 * the Pc integral uses (pc.py::pc_2d): x along the in-plane miss, z across it.
 */
import { useMemo, useRef, type MutableRefObject } from "react";
import * as THREE from "three";
import { useFrame } from "@react-three/fiber";
import { Line } from "@react-three/drei";
import type { CovAxis } from "../api";
import { KM } from "./orbitScene";

export type Vec3 = [number, number, number];

/** Live kinematics an ellipsoid follows: scene-unit position and a velocity
 * direction (any scale), written by whoever animates the object. */
export interface Kin { p: THREE.Vector3; v: THREE.Vector3 }

/** RSW basis (unit R, S, W) from a position and velocity. */
export function rswBasis(p: THREE.Vector3, v: THREE.Vector3,
  out = [new THREE.Vector3(), new THREE.Vector3(), new THREE.Vector3()]) {
  const [R, S, W] = out;
  R.copy(p).normalize();
  W.copy(p).cross(v).normalize();
  S.copy(W).cross(R);
  return out;
}

/** 3D containment of a k-sigma ellipsoid of a trivariate Gaussian: the
 * chi-square(3) CDF at k^2 (k = 1, 2, 3 -> 19.9%, 73.9%, 97.1%). */
export function chi3Containment(k: number): number {
  const x = k * k;
  return erf(Math.sqrt(x / 2)) - Math.sqrt((2 * x) / Math.PI) * Math.exp(-x / 2);
}

/** 2D containment of a k-sigma ellipse (k = 1, 2, 3 -> 39.3%, 86.5%, 98.9%). */
export function chi2Containment(k: number): number {
  return 1 - Math.exp(-(k * k) / 2);
}

function erf(x: number): number {
  // A&S 7.1.26, ~1.5e-7: for labels only
  const t = 1 / (1 + 0.3275911 * Math.abs(x));
  const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t
    - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x);
  return x >= 0 ? y : -y;
}

/** A k-sigma ellipsoid riding `kin`, its principal axes (given in RSW) mapped
 * through the object's live RSW frame each frame. A translucent shell plus a
 * faint lat/long wireframe so the shape reads from any angle. */
export function UncertaintyEllipsoid(props: {
  axes: CovAxis[];
  kin: MutableRefObject<Kin>;
  k: number;
  color: string;
  exaggerate?: number;
  opacity?: number;
  wire?: boolean;
}) {
  const solid = useRef<THREE.Mesh>(null);
  const wire = useRef<THREE.Mesh>(null);
  const tmp = useMemo(() => ({
    basis: [new THREE.Vector3(), new THREE.Vector3(), new THREE.Vector3()],
    cols: [new THREE.Vector3(), new THREE.Vector3(), new THREE.Vector3()],
    m: new THREE.Matrix4(),
  }), []);

  useFrame(() => {
    const { p, v } = props.kin.current;
    if (v.lengthSq() === 0) return;
    const [R, S, W] = rswBasis(p, v, tmp.basis);
    const scale = props.k * (props.exaggerate ?? 1) * KM;
    props.axes.slice(0, 3).forEach((ax, i) => {
      tmp.cols[i].set(0, 0, 0)
        .addScaledVector(R, ax.dir[0]).addScaledVector(S, ax.dir[1]).addScaledVector(W, ax.dir[2])
        .multiplyScalar(Math.max(ax.sigma_km, 1e-6) * scale);
    });
    tmp.m.makeBasis(tmp.cols[0], tmp.cols[1], tmp.cols[2]).setPosition(p);
    for (const mesh of [solid.current, wire.current]) {
      if (!mesh) continue;
      mesh.matrix.copy(tmp.m);
      mesh.matrixWorldNeedsUpdate = true;
    }
  });

  return (
    <group>
      <mesh ref={solid} matrixAutoUpdate={false} frustumCulled={false}>
        <sphereGeometry args={[1, 48, 24]} />
        <meshBasicMaterial color={props.color} transparent opacity={props.opacity ?? 0.16}
          depthWrite={false} side={THREE.DoubleSide} />
      </mesh>
      {props.wire !== false && (
        <mesh ref={wire} matrixAutoUpdate={false} frustumCulled={false}>
          <sphereGeometry args={[1.0005, 24, 12]} />
          <meshBasicMaterial color={props.color} wireframe transparent opacity={0.32}
            depthWrite={false} />
        </mesh>
      )}
    </group>
  );
}

/** Points on the k-sigma ellipse of a 2x2 covariance in the plane spanned by
 * (x, z), centred at `c` (all scene units except cov in km^2). */
function ellipsePoints(cov: number[][], k: number, c: THREE.Vector3,
  x: THREE.Vector3, z: THREE.Vector3, n = 96): Vec3[] {
  const a = cov[0][0], b = cov[0][1], d = cov[1][1];
  const tr = (a + d) / 2, det = a * d - b * b;
  const disc = Math.sqrt(Math.max(tr * tr - det, 0));
  const l1 = tr + disc, l2 = Math.max(tr - disc, 0);
  const th = Math.abs(b) > 1e-18 ? Math.atan2(l1 - a, b) : (a >= d ? 0 : Math.PI / 2);
  const s1 = Math.sqrt(l1) * k * KM, s2 = Math.sqrt(l2) * k * KM;
  const e1 = x.clone().multiplyScalar(Math.cos(th)).addScaledVector(z, Math.sin(th));
  const e2 = x.clone().multiplyScalar(-Math.sin(th)).addScaledVector(z, Math.cos(th));
  const pts: Vec3[] = [];
  for (let i = 0; i <= n; i++) {
    const t = (2 * Math.PI * i) / n;
    const q = c.clone().addScaledVector(e1, s1 * Math.cos(t)).addScaledVector(e2, s2 * Math.sin(t));
    pts.push([q.x, q.y, q.z]);
  }
  return pts;
}

/** The plane-principal sigmas (major, minor) of a 2x2 covariance, km. */
export function planeSigmas(cov: number[][]): [number, number] {
  const a = cov[0][0], b = cov[0][1], d = cov[1][1];
  const tr = (a + d) / 2, det = a * d - b * b;
  const disc = Math.sqrt(Math.max(tr * tr - det, 0));
  return [Math.sqrt(tr + disc), Math.sqrt(Math.max(tr - disc, 0))];
}

/** The encounter plane at TCA: a translucent square normal to the relative
 * velocity, the combined covariance's 1/2/3-sigma contours centred on the
 * object's in-plane position, the hard-body circle centred on the asset (the
 * disk the Pc integral covers), and the in-plane miss vector between them. */
export function EncounterPlaneView(props: {
  origin: Vec3;          // the asset at TCA, km TEME
  x: Vec3; z: Vec3;      // in-plane unit basis (x toward the object)
  missPlaneKm: number;
  cov: number[][];       // combined 2x2 plane covariance in (x, z), km^2
  hbrKm: number;
  color: string;
  hbrColor: string;
}) {
  const geo = useMemo(() => {
    const o = new THREE.Vector3(...props.origin).multiplyScalar(KM);
    const x = new THREE.Vector3(...props.x);
    const z = new THREE.Vector3(...props.z);
    const c = o.clone().addScaledVector(x, props.missPlaneKm * KM);
    const [s1] = planeSigmas(props.cov);
    const half = Math.max(3.6 * s1, props.missPlaneKm * 1.6, 0.05) * KM;
    const corners = [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([u, w]) =>
      o.clone().addScaledVector(x, u * half).addScaledVector(z, w * half));
    const quad = new THREE.BufferGeometry().setFromPoints(
      [corners[0], corners[1], corners[2], corners[0], corners[2], corners[3]]);
    const hbr: Vec3[] = [];
    for (let i = 0; i <= 64; i++) {
      const t = (2 * Math.PI * i) / 64;
      const q = o.clone().addScaledVector(x, props.hbrKm * KM * Math.cos(t))
        .addScaledVector(z, props.hbrKm * KM * Math.sin(t));
      hbr.push([q.x, q.y, q.z]);
    }
    return {
      quad,
      contours: [1, 2, 3].map((k) => ellipsePoints(props.cov, k, c, x, z)),
      hbr,
      miss: [[o.x, o.y, o.z], [c.x, c.y, c.z]] as Vec3[],
      axisX: [corners[0].clone().lerp(corners[3], 0.5), corners[1].clone().lerp(corners[2], 0.5)]
        .map((v) => [v.x, v.y, v.z] as Vec3),
      axisZ: [corners[0].clone().lerp(corners[1], 0.5), corners[3].clone().lerp(corners[2], 0.5)]
        .map((v) => [v.x, v.y, v.z] as Vec3),
    };
  }, [props.origin, props.x, props.z, props.missPlaneKm, props.cov, props.hbrKm]);

  return (
    <group>
      <mesh geometry={geo.quad} frustumCulled={false}>
        <meshBasicMaterial color="#9fb4d6" transparent opacity={0.07} side={THREE.DoubleSide}
          depthWrite={false} />
      </mesh>
      <Line points={geo.axisX} color="#9fb4d6" lineWidth={0.8} transparent opacity={0.25} />
      <Line points={geo.axisZ} color="#9fb4d6" lineWidth={0.8} transparent opacity={0.25} />
      {geo.contours.map((pts, i) => (
        <Line key={i} points={pts} color={props.color} lineWidth={1.6 - i * 0.35}
          transparent opacity={0.95 - i * 0.25} />
      ))}
      <Line points={geo.hbr} color={props.hbrColor} lineWidth={2} />
      <Line points={geo.miss} color={props.hbrColor} lineWidth={1} dashed
        dashSize={0.0004} gapSize={0.0003} transparent opacity={0.8} />
    </group>
  );
}

/** Lower-triangular Cholesky factor of a 3x3 SPD matrix (jitter if needed). */
function chol3(c: number[][]): number[][] {
  const L = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  for (let i = 0; i < 3; i++) {
    for (let j = 0; j <= i; j++) {
      let s = c[i][j];
      for (let k = 0; k < j; k++) s -= L[i][k] * L[j][k];
      L[i][j] = i === j ? Math.sqrt(Math.max(s, 1e-12)) : s / L[j][j];
    }
  }
  return L;
}

/** Deterministic standard normals (xorshift + Box-Muller): the cloud is the
 * same every time it is drawn, so toggling it does not "reshuffle" it. */
function normals(n: number, seed: number): Float64Array {
  let x = seed >>> 0 || 1;
  const u = () => {
    x ^= x << 13; x >>>= 0; x ^= x >>> 17; x ^= x << 5; x >>>= 0;
    return (x + 0.5) / 4294967296;
  };
  const out = new Float64Array(n);
  for (let i = 0; i < n; i += 2) {
    const r = Math.sqrt(-2 * Math.log(u())), t = 2 * Math.PI * u();
    out[i] = r * Math.cos(t);
    if (i + 1 < n) out[i + 1] = r * Math.sin(t);
  }
  return out;
}

/** N Gaussian draws of an object's position at TCA from its TEME covariance:
 * where the object could actually be, as a swarm rather than a surface. */
export function SampleCloud(props: { center: Vec3; covTeme: number[][]; color: string;
  n?: number; seed?: number }) {
  const positions = useMemo(() => {
    const n = props.n ?? 1500;
    const L = chol3(props.covTeme);
    const z = normals(3 * n, props.seed ?? 7);
    const out = new Float32Array(3 * n);
    for (let i = 0; i < n; i++) {
      const a = z[3 * i], b = z[3 * i + 1], c = z[3 * i + 2];
      for (let r = 0; r < 3; r++) {
        const off = L[r][0] * a + L[r][1] * b + L[r][2] * c;
        out[3 * i + r] = (props.center[r] + off) * KM;
      }
    }
    return out;
  }, [props.center, props.covTeme, props.n, props.seed]);

  return (
    <points frustumCulled={false}>
      <bufferGeometry>
        <bufferAttribute attach="attributes-position" args={[positions, 3]} />
      </bufferGeometry>
      <pointsMaterial size={2.2} sizeAttenuation={false} color={props.color} transparent
        opacity={0.55} depthWrite={false} />
    </points>
  );
}

import { Line } from "@react-three/drei";
import { useFrame } from "@react-three/fiber";
import { useCallback, useMemo, useRef } from "react";
import * as THREE from "three";
import { KM } from "../../components/orbitScene";
import {
  EncounterPlaneView, SampleCloud, UncertaintyEllipsoid, rswBasis,
} from "../../components/uncertaintyScene";
import { clock } from "../clock";
import { stateAt, type Sat, type Vec3 } from "../orbit";
import { useGlobe, type Encounter } from "../store";
import { ASSET_COLOR, OBJECT_COLOR, PLAN_COLOR } from "../ui";
import { Dot, LiveSegments, OrbitLine } from "./bits";
import { useTracked } from "./tracker";

export const HBR_COLOR = "#f5d76e";
export const PLANE_COLOR = "#e8e6df";
const MISS_COLOR = "#fbb360";

/** Scene-unit midpoint of the pair at closest approach. Everything fixed at TCA
 * is drawn relative to it: single-precision coordinates measured from the Earth's
 * centre are half a metre coarse, which is visible next to a 10 m hard body. */
export function tcaMid(e: Encounter): THREE.Vector3 {
  const a = stateAt(e.satA, e.tca)!, b = stateAt(e.satB, e.tca)!;
  return new THREE.Vector3(...[0, 1, 2].map((k) => ((a.r[k] + b.r[k]) / 2) * KM) as Vec3);
}

/** The selected encounter, whatever its source: both orbits, both bodies on the
 * TLEs the event was made from, the separation between them, and what the chosen
 * uncertainty model says at closest approach. */
export function EncounterLayer(props: { enc: Encounter; close: boolean }) {
  const { enc, close } = props;
  const uqView = useGlobe((s) => s.uq);
  const kinA = useTracked("enc:a", enc.satA);
  const kinB = useTracked("enc:b", enc.satB);
  const mid = useMemo(() => tcaMid(enc), [enc.satA, enc.satB, enc.tca]);

  const separation = useCallback((out: Float32Array) => {
    const a = kinA.current.p, b = kinB.current.p;
    out.set([a.x - mid.x, a.y - mid.y, a.z - mid.z, b.x - mid.x, b.y - mid.y, b.z - mid.z]);
    return 2;
  }, [kinA, kinB, mid]);

  const m = enc.uq?.models[uqView.model];
  const ok = m?.available ? m : null;
  const a = ok?.asset.bands.nominal, b = ok?.object.bands.nominal;
  const origin = enc.uq?.plane.origin_teme_km;

  return (
    <>
      {close ? (
        <>
          <NearTrack sat={enc.satA} tca={enc.tca} mid={mid} color={ASSET_COLOR} />
          <NearTrack sat={enc.satB} tca={enc.tca} mid={mid} color={OBJECT_COLOR} />
        </>
      ) : (
        <>
          <OrbitLine sat={enc.satA} color={ASSET_COLOR} width={2} opacity={0.85} />
          <OrbitLine sat={enc.satB} color={OBJECT_COLOR} width={2} opacity={0.85} />
        </>
      )}
      <Dot kin={kinA} size={close ? 10 : 8} color={ASSET_COLOR} />
      <Dot kin={kinB} size={close ? 10 : 8} color={OBJECT_COLOR} />
      <LiveSegments max={1} color={MISS_COLOR} origin={mid} write={separation} />
      {!close && <Ping at={mid} />}

      {close && ok && a && b && uqView.ellipsoids && (
        <>
          <UncertaintyEllipsoid axes={a.axes_rsw} kin={kinA} k={uqView.k} color={ASSET_COLOR} />
          <UncertaintyEllipsoid axes={b.axes_rsw} kin={kinB} k={uqView.k} color={OBJECT_COLOR} />
          {uqView.band && (["lo", "hi"] as const).map((end) => {
            const x = ok.asset.bands[end], y = ok.object.bands[end];
            return x && y && (
              <group key={end}>
                <UncertaintyEllipsoid axes={x.axes_rsw} kin={kinA} k={uqView.k} color={ASSET_COLOR} opacity={0.05} wire={false} />
                <UncertaintyEllipsoid axes={y.axes_rsw} kin={kinB} k={uqView.k} color={OBJECT_COLOR} opacity={0.05} wire={false} />
              </group>
            );
          })}
        </>
      )}
      {close && ok && enc.uq && origin && (
        <group position={[origin[0] * KM, origin[1] * KM, origin[2] * KM]}>
          {uqView.plane && (
            <EncounterPlaneView origin={ZERO} x={enc.uq.plane.x_hat} z={enc.uq.plane.z_hat}
              missPlaneKm={enc.uq.plane.miss_plane_km} cov={ok.plane.cov_km2} hbrKm={enc.uq.hbr_km}
              color={PLANE_COLOR} hbrColor={HBR_COLOR} />
          )}
          {uqView.cloud && a && b && (
            <>
              <SampleCloud center={ZERO} covTeme={a.cov_teme_km2} color={ASSET_COLOR} seed={11} />
              <SampleCloud center={[0, 1, 2].map((k) => ok.object.r_teme_km[k] - origin[k]) as Vec3}
                covTeme={b.cov_teme_km2} color={OBJECT_COLOR} seed={29} />
            </>
          )}
        </group>
      )}
      {uqView.plan && <PlannedPosition enc={enc} />}
    </>
  );
}

const ZERO: Vec3 = [0, 0, 0];

/** The track around closest approach, sampled every second. A whole orbit drawn
 * in 180 chords cuts a kilometre inside the real path, more than the miss. */
function NearTrack(props: { sat: Sat; tca: number; mid: THREE.Vector3; color: string }) {
  const pts = useMemo(() => {
    const out: Vec3[] = [];
    for (let s = -240; s <= 240; s++) {
      const p = stateAt(props.sat, props.tca + s * 1000);
      if (p) out.push([p.r[0] * KM - props.mid.x, p.r[1] * KM - props.mid.y, p.r[2] * KM - props.mid.z]);
    }
    return out;
  }, [props.sat, props.tca, props.mid]);
  if (pts.length < 2) return null;
  return (
    <group position={props.mid}>
      <Line points={pts} color={props.color} lineWidth={1.5} transparent opacity={0.8} raycast={() => null} />
    </group>
  );
}

/** Where the asset would be at this closest approach had it flown the certified
 * drag plan: dashed and magenta, with the plan's own 1-sigma as a bar. */
function PlannedPosition(props: { enc: Encounter }) {
  const plan = useGlobe((s) => s.campaign?.campaign);
  const geo = useMemo(() => {
    if (props.enc.source !== "screening" || plan?.status !== "certified" || plan.displacement_km == null) return null;
    const s = stateAt(props.enc.satA, props.enc.tca)!;
    const r = new THREE.Vector3(...s.r), v = new THREE.Vector3(...s.v);
    const along = rswBasis(r, v)[1];
    const at = (km: number) => along.clone().multiplyScalar(km * KM).toArray() as Vec3;
    const d = plan.displacement_km, sig = plan.displacement_sigma_km ?? 0;
    return { origin: r.multiplyScalar(KM), end: at(d), lo: at(d - sig), hi: at(d + sig) };
  }, [props.enc, plan]);
  if (!geo) return null;
  return (
    <group position={geo.origin}>
      <Line points={[ZERO, geo.end]} color={PLAN_COLOR} lineWidth={1.5} dashed dashSize={0.0012} gapSize={0.0008} />
      <Line points={[geo.lo, geo.hi]} color={PLAN_COLOR} lineWidth={5} transparent opacity={0.35} />
      <Dot at={geo.end} size={9} color={PLAN_COLOR} ring />
    </group>
  );
}

/** Marks the closest-approach point from orbit distance. */
function Ping(props: { at: THREE.Vector3 }) {
  const mesh = useRef<THREE.Mesh>(null);
  const mat = useRef<THREE.MeshBasicMaterial>(null);
  useFrame(({ clock: c }) => {
    const t = (c.elapsedTime % 2.4) / 2.4;
    mesh.current?.scale.setScalar(0.4 + t * 5);
    if (mat.current) mat.current.opacity = 0.5 * (1 - t);
  });
  return (
    <mesh ref={mesh} position={props.at} raycast={() => null}>
      <sphereGeometry args={[0.06, 16, 16]} />
      <meshBasicMaterial ref={mat} color={MISS_COLOR} transparent depthWrite={false} side={THREE.DoubleSide} />
    </mesh>
  );
}

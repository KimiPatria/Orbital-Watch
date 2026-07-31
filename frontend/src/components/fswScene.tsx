import { useMemo, useRef } from "react";
import * as THREE from "three";
import { useFrame } from "@react-three/fiber";
import type { FilmFrame, Playback } from "../fsw";

/* The flight-software stage.
 *
 * Everything here is driven from a mutable playback ref rather than React
 * state: the films run at up to 60 samples a second and re-rendering the tree
 * at that rate would drop frames for no benefit. React owns the HUD, which
 * updates a few times a second; the scene reads the same ref in useFrame.
 *
 * Scale is metres, honestly — the body really is 0.1 x 0.1 x 0.3 m and the
 * ram face really is the square root of the projected area. That is what makes
 * the area command legible as a *size* rather than only as a number. */

const BODY = { x: 0.1, y: 0.1, z: 0.3 };

/** Wing span in X, derived from the film's own area coefficients.
 *
 * The Y coefficient is the body's Y-normal face plus both wings, so the wings
 * are whatever is left over. Deriving it rather than hard-coding 0.0325 means
 * the drawing cannot silently disagree with the vehicle the run actually
 * flew. */
function wingSpanX(coeff: [number, number, number]): number {
  const bodyYFace = BODY.x * BODY.z;
  const wingArea = Math.max(coeff[1] - bodyYFace, 0) / 2;
  return wingArea / BODY.z;
}

function toThreeQuat(q: [number, number, number, number] | null): THREE.Quaternion | null {
  if (!q) return null;
  return new THREE.Quaternion(q[1], q[2], q[3], q[0]).normalize();
}

/** Body -> render frame, per the view's frame toggle.
 *
 * In "inertial" the vehicle carries its true attitude and the environment
 * vectors are rotated out of the body frame into TEME. In "body" the vehicle
 * is held still and the environment sweeps around it, which is the frame the
 * pointing solver actually reasons in — a commanded area is a statement about
 * where the airflow sits in body coordinates, nothing else. */
export type Frame = "inertial" | "body";

const V = new THREE.Vector3();
const Q = new THREE.Quaternion();
const UP = new THREE.Vector3(0, 1, 0);

/** The vehicle: 3U body plus two deployed wings on the X axis, normal to Y. */
export function Spacecraft(props: {
  playback: Playback;
  coeff: [number, number, number];
  /** Which attitude to draw: the truth, the estimate, or the command. */
  which: "true" | "est" | "cmd";
  frame: Frame;
  color: string;
  ghost?: boolean;
}) {
  const { playback, which, frame, ghost = false } = props;
  const group = useRef<THREE.Group>(null);
  const span = useMemo(() => wingSpanX(props.coeff), [props.coeff]);

  useFrame(() => {
    const g = group.current;
    if (!g) return;
    const f = playback.frame();
    if (!f) return;

    const qTrue = toThreeQuat(f.q);
    const qWhich = toThreeQuat(which === "true" ? f.q : which === "est" ? f.qEst : f.qCmd);
    if (!qWhich || !qTrue) {
      g.visible = false;
      return;
    }
    g.visible = true;

    if (frame === "inertial") {
      g.quaternion.copy(qWhich);
    } else {
      // Truth is held at identity, so anything else is drawn as its
      // disagreement with truth: q_true^-1 * q_which.
      g.quaternion.copy(qTrue).invert().multiply(qWhich);
    }
  });

  const mat = ghost
    ? { color: props.color, transparent: true, opacity: 0.22, wireframe: true }
    : { color: props.color, metalness: 0.1, roughness: 0.65 };

  return (
    <group ref={group}>
      <mesh>
        <boxGeometry args={[BODY.x, BODY.y, BODY.z]} />
        {ghost ? <meshBasicMaterial {...mat} /> : <meshStandardMaterial {...mat} />}
      </mesh>
      {[1, -1].map((s) => (
        <mesh key={s} position={[s * (BODY.x / 2 + span / 2), 0, 0]}>
          <boxGeometry args={[span, 0.004, BODY.z]} />
          {ghost ? (
            <meshBasicMaterial {...mat} />
          ) : (
            <meshStandardMaterial
              color={props.color}
              metalness={0.35}
              roughness={0.4}
            />
          )}
        </mesh>
      ))}
      {!ghost && <BodyAxes />}
    </group>
  );
}

/** Body axes, so "the Y coefficient is the big one" is visible rather than
 * asserted. X red, Y green, Z blue — the usual convention. */
function BodyAxes() {
  const geo = useMemo(() => {
    const g = new THREE.BufferGeometry();
    const L = 0.26;
    g.setAttribute(
      "position",
      new THREE.Float32BufferAttribute(
        [0, 0, 0, L, 0, 0, 0, 0, 0, 0, L, 0, 0, 0, 0, 0, 0, L],
        3,
      ),
    );
    g.setAttribute(
      "color",
      new THREE.Float32BufferAttribute(
        [1, 0.35, 0.35, 1, 0.35, 0.35, 0.35, 1, 0.35, 0.35, 1, 0.35,
          0.4, 0.6, 1, 0.4, 0.6, 1],
        3,
      ),
    );
    return g;
  }, []);
  return (
    <lineSegments geometry={geo}>
      <lineBasicMaterial vertexColors transparent opacity={0.85} />
    </lineSegments>
  );
}

/** An arrow pointing *at* the origin from `dir`, i.e. the direction the thing
 * is coming from. Airflow and sunlight both arrive; drawing them as incoming
 * is the difference between a picture that reads instantly and one that has
 * to be explained. */
export function IncomingArrow(props: {
  playback: Playback;
  pick: (f: FilmFrame) => [number, number, number] | null;
  frame: Frame;
  color: string;
  length?: number;
}) {
  const { playback, pick, frame, length = 0.62 } = props;
  const group = useRef<THREE.Group>(null);

  useFrame(() => {
    const g = group.current;
    if (!g) return;
    const f = playback.frame();
    const v = f && pick(f);
    if (!f || !v) {
      g.visible = false;
      return;
    }
    V.set(v[0], v[1], v[2]);
    // A zero vector is the sun in eclipse. There is no direction to draw, so
    // hide rather than normalise it into NaN and orient the arrow nowhere.
    if (V.lengthSq() < 1e-9) {
      g.visible = false;
      return;
    }
    g.visible = true;
    V.normalize();
    if (frame === "inertial") {
      const q = toThreeQuat(f.q);
      if (q) V.applyQuaternion(q);
    }
    // Park the arrow up-wind and aim it back at the body.
    g.position.copy(V).multiplyScalar(length);
    Q.setFromUnitVectors(UP, V.clone().negate());
    g.quaternion.copy(Q);
  });

  return (
    <group ref={group}>
      <mesh position={[0, 0.11, 0]}>
        <cylinderGeometry args={[0.006, 0.006, 0.22, 10]} />
        <meshBasicMaterial color={props.color} transparent opacity={0.9} />
      </mesh>
      <mesh position={[0, 0.245, 0]}>
        <coneGeometry args={[0.022, 0.07, 14]} />
        <meshBasicMaterial color={props.color} />
      </mesh>
    </group>
  );
}

/** The ram face: a square, perpendicular to the airflow, whose **area is the
 * achieved projected area**.
 *
 * This is the one mark that makes the campaign legible. A commanded area is an
 * abstraction until it has a size on screen, and because the square is drawn in
 * the same metres as the vehicle, "0.10 m^2" is visibly the wings broadside and
 * "0.01 m^2" is visibly the vehicle edge-on. */
export function RamFace(props: { playback: Playback; frame: Frame; color: string }) {
  const group = useRef<THREE.Group>(null);
  const mesh = useRef<THREE.Mesh>(null);

  useFrame(() => {
    const g = group.current;
    const m = mesh.current;
    const f = props.playback.frame();
    if (!g || !m || !f || !f.vb) return;

    V.set(f.vb[0], f.vb[1], f.vb[2]);
    if (V.lengthSq() < 1e-9) {
      g.visible = false;
      return;
    }
    g.visible = true;
    V.normalize();
    if (props.frame === "inertial") {
      const q = toThreeQuat(f.q);
      if (q) V.applyQuaternion(q);
    }
    // A plane's default normal is +Z, so aim +Z along the airflow.
    Q.setFromUnitVectors(new THREE.Vector3(0, 0, 1), V);
    g.quaternion.copy(Q);
    g.position.copy(V).multiplyScalar(0.34);

    const side = Math.sqrt(Math.max(f.achieved ?? 0, 1e-6));
    m.scale.set(side, side, 1);
  });

  return (
    <group ref={group}>
      <mesh ref={mesh}>
        <planeGeometry args={[1, 1]} />
        <meshBasicMaterial
          color={props.color}
          transparent
          opacity={0.16}
          side={THREE.DoubleSide}
          depthWrite={false}
        />
      </mesh>
    </group>
  );
}

/** Wheel momentum as three bars along the body axes, signed, scaled to
 * storage. Saturation turns them red — the campaign manager degrades on this
 * quantity, so it should be visible at the moment it does. */
export function MomentumBars(props: { playback: Playback; frame: Frame }) {
  const group = useRef<THREE.Group>(null);
  const bars = [useRef<THREE.Mesh>(null), useRef<THREE.Mesh>(null), useRef<THREE.Mesh>(null)];

  useFrame(() => {
    const g = group.current;
    const f = props.playback.frame();
    if (!g) return;
    if (!f || !f.hb) {
      g.visible = false;
      return;
    }
    g.visible = true;
    if (props.frame === "inertial") {
      const q = toThreeQuat(f.q);
      if (q) g.quaternion.copy(q);
    } else {
      g.quaternion.identity();
    }
    for (let i = 0; i < 3; i++) {
      const m = bars[i].current;
      if (!m) continue;
      const v = f.hb[i];
      const len = Math.min(Math.abs(v), 1.2) * 0.3;
      m.scale.set(1, Math.max(len, 1e-4), 1);
      const off = (len / 2) * Math.sign(v || 1);
      m.position.set(
        i === 0 ? off : 0,
        i === 1 ? off : 0,
        i === 2 ? off : 0,
      );
      const mat = m.material as THREE.MeshBasicMaterial;
      mat.color.set(Math.abs(v) >= 0.95 ? "#d03b3b" : Math.abs(v) >= 0.7 ? "#fab219" : "#c98500");
    }
  });

  // Each bar is a unit-height cylinder along its own axis; scale.y is the
  // magnitude and the rotation puts it on the right body axis.
  const rot: [number, number, number][] = [
    [0, 0, -Math.PI / 2],
    [0, 0, 0],
    [Math.PI / 2, 0, 0],
  ];

  return (
    <group ref={group}>
      {rot.map((r, i) => (
        <group key={i} rotation={r}>
          <mesh ref={bars[i]}>
            <cylinderGeometry args={[0.012, 0.012, 1, 8]} />
            <meshBasicMaterial color="#c98500" transparent opacity={0.85} />
          </mesh>
        </group>
      ))}
    </group>
  );
}

/** Lighting that does not lie: a key light from the sun's actual direction,
 * dimmed to nothing in eclipse. The vehicle going dark as it crosses the
 * terminator is real information, not an effect.
 *
 * Attitude films record `eclipsed` but no sun *direction* — the estimator
 * criteria never needed one. Rather than leave those films unlit, the key
 * light falls back to a fixed studio position and only the eclipse dimming is
 * driven by the data. The distinction matters: on a campaign film the light
 * direction is telemetry, on an attitude film it is staging. */
export function SunLight(props: { playback: Playback; frame: Frame }) {
  const light = useRef<THREE.DirectionalLight>(null);

  useFrame(() => {
    const l = light.current;
    const f = props.playback.frame();
    if (!l || !f) return;

    if (f.eclipsed) {
      l.intensity = 0;
      return;
    }
    l.intensity = 2.1;

    if (!f.sb) {
      l.position.set(2.2, 2.6, 2.0);
      return;
    }
    V.set(f.sb[0], f.sb[1], f.sb[2]);
    if (V.lengthSq() < 1e-9) {
      l.intensity = 0;
      return;
    }
    V.normalize();
    if (props.frame === "inertial") {
      const q = toThreeQuat(f.q);
      if (q) V.applyQuaternion(q);
    }
    l.position.copy(V).multiplyScalar(3);
  });

  return (
    <>
      {/* Enough ambient that an eclipsed vehicle is still a silhouette rather
          than a black rectangle. */}
      <ambientLight intensity={0.5} />
      <directionalLight ref={light} intensity={0} />
    </>
  );
}

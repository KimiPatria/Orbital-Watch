import {
  useCallback, useEffect, useMemo, useRef, useState, type CSSProperties, type MutableRefObject,
} from "react";
import { Link } from "react-router-dom";
import * as THREE from "three";
import { Canvas, useFrame } from "@react-three/fiber";
import { Line, OrbitControls, Stars } from "@react-three/drei";
import {
  api, fmt, riskBand,
  type EncounterTracks, type EncounterUncertainty, type SyntheticEncounter, type SyntheticParams,
  type UqModel,
} from "../api";
import { Earth, KM, PREFERS_REDUCED, type SimRef } from "./orbitScene";
import { Loader } from "./Loader";
import {
  EncounterPlaneView, SampleCloud, UncertaintyEllipsoid, chi2Containment, chi3Containment,
  planeSigmas, type Kin,
} from "./uncertaintyScene";

/** Modal 3D view of a single conjunction: both full orbits, the two objects
 * flying a dense TCA±3 min window on a shared loopable clock, and a live
 * separation line between them. Opened by clicking a TCA marker on the map.
 *
 * The uncertainty layer draws what the models say at TCA: each object's
 * k-sigma ellipsoid riding with it (oriented by its live RSW frame), the
 * encounter plane with the combined covariance's contours and the hard-body
 * circle the Pc integral covers, and an optional sample cloud. v2 and PI-GAT
 * can be switched to compare their shapes on the same encounter.
 *
 * `source` is either a stored conjunction or a synthetic scenario (a real
 * asset TLE plus a constructed secondary, built by the backend on request and
 * never stored); the synthetic case is labelled everywhere it is shown.
 *
 * Color follows the entity: the asset keeps the blue its orbit has on the
 * main map; the secondary gets the magenta series hue. The band color
 * (alert/watch) is reserved for the separation line + risk chip. */
const ASSET_COLOR = "#3987e5";   // --series-1
const OBJECT_COLOR = "#d55181";  // --series-3
const HBR_COLOR = "#f5d76e";
const PLANE_COLOR = "#e8e6df";

const SPEEDS: [string, number][] = [
  ["⏸", 0], ["1×", 1], ["10×", 10], ["30×", 30], ["60×", 60],
];

export type EncounterSource =
  | { kind: "conjunction"; id: number }
  | { kind: "synthetic"; params: SyntheticParams };

export const DEFAULT_SYNTHETIC: SyntheticParams = {
  miss_m: 400, crossing_deg: 60, asset_age_d: 2, object_age_d: 1.5, miss_axis: "radial",
};

type Vec3 = [number, number, number];
type ModelKey = "v2" | "pigat";

function fmtSep(km: number): string {
  if (km < 1) return `${Math.round(km * 1000)} m`;
  if (km < 100) return `${km.toFixed(2)} km`;
  return `${Math.round(km)} km`;
}

function fmtKm(km: number): string {
  if (km < 0.1) return `${(km * 1000).toFixed(0)} m`;
  if (km < 10) return `${km.toFixed(2)} km`;
  return `${km.toFixed(1)} km`;
}

function fmtTau(tau: number): string {
  const s = Math.round(Math.abs(tau));
  const mm = String(Math.floor(s / 60)).padStart(2, "0");
  const ss = String(s % 60).padStart(2, "0");
  return `${tau < 0 ? "T−" : "T+"}${mm}:${ss}`;
}

/** Round sprite so GL points render as dots, not squares. */
function useDotTexture(): THREE.Texture {
  return useMemo(() => {
    const c = document.createElement("canvas");
    c.width = c.height = 64;
    const g = c.getContext("2d")!;
    g.fillStyle = "#fff";
    g.beginPath();
    g.arc(32, 32, 30, 0, Math.PI * 2);
    g.fill();
    return new THREE.CanvasTexture(c);
  }, []);
}

const newKin = (): Kin => ({ p: new THREE.Vector3(), v: new THREE.Vector3() });

/** The animated layer: advances the loop clock, moves both bodies along
 * their fine tracks, stretches the separation line between them, publishes
 * each body's live position + velocity (the ellipsoids follow these), and
 * reports (τ, separation) each frame for the imperatively-updated HUD. */
function EncounterFrame(props: {
  tracks: [Vec3[], Vec3[]]; // scene units, index-aligned on one time grid
  stepS: number;
  sim: SimRef;
  /* a ref, not state: pause/jump must reach the frame loop synchronously,
   * or frames keep advancing at the old speed until React commits */
  speedRef: MutableRefObject<number>;
  kin: [MutableRefObject<Kin>, MutableRefObject<Kin>];
  connectorColor: string;
  onTick: (tauS: number, sepKm: number) => void;
}) {
  const dotA = useRef<THREE.Points>(null);
  const dotB = useRef<THREE.Points>(null);
  const dotTex = useDotTexture();

  const connector = useMemo(() => {
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(6), 3));
    const m = new THREE.LineBasicMaterial({
      color: props.connectorColor, transparent: true, opacity: 0.95,
    });
    const l = new THREE.Line(g, m);
    l.frustumCulled = false;
    return l;
  }, [props.connectorColor]);

  const dotGeo = useMemo(() => {
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(3), 3));
    return g;
  }, []);

  const n = props.tracks[0].length;
  const span = (n - 1) * props.stepS;

  useFrame((_, delta) => {
    if (n < 2) return;
    let t = (props.sim.current + delta * props.speedRef.current) % span;
    if (t < 0) t += span;
    props.sim.current = t;
    const f = t / props.stepS;
    const i = Math.min(Math.floor(f), n - 2);
    const w = f - i;
    const pos = connector.geometry.attributes.position as THREE.BufferAttribute;
    const p: number[] = [];
    ([dotA, dotB] as const).forEach((ref, k) => {
      const a = props.tracks[k][i];
      const b = props.tracks[k][i + 1];
      const x = a[0] + (b[0] - a[0]) * w;
      const y = a[1] + (b[1] - a[1]) * w;
      const z = a[2] + (b[2] - a[2]) * w;
      ref.current?.position.set(x, y, z);
      props.kin[k].current.p.set(x, y, z);
      props.kin[k].current.v.set(b[0] - a[0], b[1] - a[1], b[2] - a[2]);
      pos.setXYZ(k, x, y, z);
      p.push(x, y, z);
    });
    pos.needsUpdate = true;
    const sep = Math.hypot(p[0] - p[3], p[1] - p[4], p[2] - p[5]) / KM;
    props.onTick(t, sep);
  });

  // Fixed-pixel dots (sizeAttenuation off): the bodies stay visible whether
  // you view the whole orbit or zoom to the km-scale gap itself.
  return (
    <group>
      <primitive object={connector} />
      <points ref={dotA} geometry={dotGeo} frustumCulled={false}>
        <pointsMaterial size={11} sizeAttenuation={false} color={ASSET_COLOR}
          map={dotTex} transparent alphaTest={0.5} depthWrite={false} />
      </points>
      <points ref={dotB} geometry={dotGeo} frustumCulled={false}>
        <pointsMaterial size={11} sizeAttenuation={false} color={OBJECT_COLOR}
          map={dotTex} transparent alphaTest={0.5} depthWrite={false} />
      </points>
    </group>
  );
}

const btn = (active: boolean): CSSProperties => ({
  padding: "3px 9px", fontSize: 12,
  ...(active ? { borderColor: "var(--series-1)", color: "var(--series-1)" } : {}),
});

function Check(props: { label: string; checked: boolean; onChange: (v: boolean) => void;
  disabled?: boolean }) {
  return (
    <label style={{ display: "flex", gap: 7, alignItems: "center", fontSize: 12.5,
      cursor: props.disabled ? "default" : "pointer", opacity: props.disabled ? 0.5 : 1 }}>
      <input type="checkbox" checked={props.checked} disabled={props.disabled}
        onChange={(e) => props.onChange(e.target.checked)} />
      {props.label}
    </label>
  );
}

/** Per-object readout: TLE age, 1-sigma R/S/W, and the RSW correlations. */
function ObjectUq(props: { name: string; color: string; m: Extract<UqModel, { available: true }>;
  role: "asset" | "object" }) {
  const o = props.m[props.role];
  const b = o.bands.nominal;
  if (!b) return null;
  const corr = Object.entries(b.corr_rsw).filter(([, v]) => Math.abs(v) >= 0.005);
  return (
    <div style={{ fontSize: 12, margin: "6px 0", lineHeight: 1.5 }}>
      <span style={{ color: props.color }}>●</span> {props.name}
      <span className="muted"> · TLE age {o.tle_age_days.toFixed(2)} d</span>
      <div className="mono" style={{ fontSize: 11.5 }}>
        1σ R {fmtKm(b.sigma_rsw_km[0])} · S {fmtKm(b.sigma_rsw_km[1])} · W {fmtKm(b.sigma_rsw_km[2])}
      </div>
      <div className="muted" style={{ fontSize: 11.5 }}>
        {corr.length
          ? <>correlation {corr.map(([k, v]) => `${k} ${v >= 0 ? "+" : ""}${v.toFixed(2)}`).join(" · ")}</>
          : "no correlation (axis-aligned in RSW)"}
      </div>
    </div>
  );
}

function SyntheticForm(props: { params: SyntheticParams; busy: boolean;
  onBuild: (p: SyntheticParams) => void }) {
  const [p, setP] = useState(props.params);
  useEffect(() => setP(props.params), [props.params]);
  const num = (key: keyof SyntheticParams, label: string, step: number, min: number, max: number) => (
    <label style={{ display: "flex", justifyContent: "space-between", alignItems: "center",
      gap: 8, fontSize: 12, margin: "3px 0" }}>
      <span className="muted">{label}</span>
      <input type="number" step={step} min={min} max={max} value={p[key] as number}
        onChange={(e) => setP({ ...p, [key]: parseFloat(e.target.value) })}
        style={{ width: 78, background: "transparent", color: "inherit",
          border: "1px solid var(--grid)", borderRadius: 4, padding: "1px 4px" }} />
    </label>
  );
  return (
    <div style={{ marginTop: 8 }}>
      {num("miss_m", "miss (m)", 50, 0, 50000)}
      {num("crossing_deg", "crossing angle (°)", 5, 5, 175)}
      {num("asset_age_d", "asset TLE age (d)", 0.5, 0, 10)}
      {num("object_age_d", "secondary TLE age (d)", 0.5, 0.05, 10)}
      <label style={{ display: "flex", justifyContent: "space-between", fontSize: 12, margin: "3px 0" }}>
        <span className="muted">miss along</span>
        <select value={p.miss_axis}
          onChange={(e) => setP({ ...p, miss_axis: e.target.value as "radial" | "lateral" })}
          style={{ background: "transparent", color: "inherit", border: "1px solid var(--grid)" }}>
          <option value="radial">radial</option>
          <option value="lateral">lateral</option>
        </select>
      </label>
      <button className="run-btn" disabled={props.busy}
        style={{ padding: "3px 10px", fontSize: 12, marginTop: 6 }}
        onClick={() => props.onBuild(p)}>
        {props.busy ? "building…" : "rebuild scenario"}
      </button>
    </div>
  );
}

export function EncounterInspector(props: { source: EncounterSource; onClose: () => void }) {
  const { onClose } = props;
  const [source, setSource] = useState(props.source);
  const [data, setData] = useState<EncounterTracks | null>(null);
  const [uq, setUq] = useState<EncounterUncertainty | null>(null);
  const [uqError, setUqError] = useState<string | null>(null);
  const [synth, setSynth] = useState<SyntheticEncounter["synthetic"] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [speed, setSpeed] = useState(PREFERS_REDUCED ? 0 : 30);
  const speedRef = useRef(speed);
  const setSpeedNow = useCallback((v: number) => {
    speedRef.current = v; // reaches the frame loop this frame, not next commit
    setSpeed(v);
  }, []);
  const sim = useRef(0);
  const dragging = useRef(false);
  const sepEl = useRef<HTMLSpanElement>(null);
  const tauEl = useRef<HTMLSpanElement>(null);
  const sliderEl = useRef<HTMLInputElement>(null);
  const controlsRef = useRef<any>(null);
  const tcaTex = useDotTexture();
  const kinA = useRef<Kin>(newKin());
  const kinB = useRef<Kin>(newKin());

  // uncertainty layer controls
  const [model, setModel] = useState<ModelKey>("pigat");
  const [k, setK] = useState(1);
  const [showEll, setShowEll] = useState(true);
  const [showPlane, setShowPlane] = useState(true);
  const [showCloud, setShowCloud] = useState(false);
  const [showBand, setShowBand] = useState(false);

  useEffect(() => {
    let alive = true;
    setError(null);
    setUqError(null);
    setBusy(true);
    if (source.kind === "conjunction") {
      setSynth(null);
      api.encounter(source.id)
        .then((d) => alive && setData(d))
        .catch((e) => alive && setError(String(e)))
        .finally(() => alive && setBusy(false));
      setUq(null);
      api.encounterUncertainty(source.id)
        .then((u) => alive && setUq(u))
        .catch((e) => alive && setUqError(String(e)));
    } else {
      api.syntheticEncounter(source.params)
        .then((d) => {
          if (!alive) return;
          sim.current = 0;
          setData(d);
          setUq(d.uncertainty);
          setSynth(d.synthetic);
        })
        .catch((e) => alive && setError(e instanceof Error ? e.message : String(e)))
        .finally(() => alive && setBusy(false));
    }
    return () => { alive = false; };
  }, [source]);

  // default to PI-GAT when it is available for this encounter, else v2
  useEffect(() => {
    if (uq) setModel(uq.models.pigat.available ? "pigat" : "v2");
  }, [uq]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  const scene = useMemo(() => {
    if (!data) return null;
    const scale = (pts: number[][]) =>
      pts.map((p) => [p[0] * KM, p[1] * KM, p[2] * KM] as Vec3);
    const byRole = (role: string) => data.fine.tracks.find((t) => t.role === role);
    const a = byRole("asset");
    const b = byRole("object");
    if (!a || !b || a.points_teme_km.length < 2) return null;
    const fineA = scale(a.points_teme_km);
    const fineB = scale(b.points_teme_km);

    // Continuous minimum of the separation over the interpolated tracks.
    // The stored TCA is quantized to whole seconds, so the closest grid
    // sample can sit km above the true miss at ~10 km/s closing speed;
    // within each 0.5 s segment both positions are linear in t, so the
    // minimum has a closed form per segment.
    const step = data.fine.step_s;
    let best = { d2: Infinity, tau: 0, a: fineA[0], b: fineB[0] };
    for (let i = 0; i < fineA.length - 1; i++) {
      const dx = fineA[i][0] - fineB[i][0];
      const dy = fineA[i][1] - fineB[i][1];
      const dz = fineA[i][2] - fineB[i][2];
      const vx = (fineA[i + 1][0] - fineA[i][0]) - (fineB[i + 1][0] - fineB[i][0]);
      const vy = (fineA[i + 1][1] - fineA[i][1]) - (fineB[i + 1][1] - fineB[i][1]);
      const vz = (fineA[i + 1][2] - fineA[i][2]) - (fineB[i + 1][2] - fineB[i][2]);
      const vv = vx * vx + vy * vy + vz * vz;
      const w = vv > 0 ? Math.min(1, Math.max(0, -(dx * vx + dy * vy + dz * vz) / vv)) : 0;
      const ex = dx + vx * w;
      const ey = dy + vy * w;
      const ez = dz + vz * w;
      const d2 = ex * ex + ey * ey + ez * ez;
      if (d2 < best.d2) {
        const lerp = (pts: Vec3[]): Vec3 => [
          pts[i][0] + (pts[i + 1][0] - pts[i][0]) * w,
          pts[i][1] + (pts[i + 1][1] - pts[i][1]) * w,
          pts[i][2] + (pts[i + 1][2] - pts[i][2]) * w,
        ];
        best = { d2, tau: (i + w) * step, a: lerp(fineA), b: lerp(fineB) };
      }
    }
    const tcaA = best.a;
    const tcaB = best.b;
    const tcaMid = new THREE.Vector3(
      (tcaA[0] + tcaB[0]) / 2, (tcaA[1] + tcaB[1]) / 2, (tcaA[2] + tcaB[2]) / 2,
    );
    return {
      fineA, fineB, tcaA, tcaB, tcaMid,
      tcaTau: best.tau,
      minSepKm: Math.sqrt(best.d2) / KM,
      span: (fineA.length - 1) * data.fine.step_s,
      names: { asset: a.name || `#${a.norad_id}`, object: b.name || `#${b.norad_id}` },
      coarse: data.coarse.tracks.map((t) => ({
        role: t.role, pts: scale(t.points_teme_km),
      })),
    };
  }, [data]);

  const band = data ? riskBand(data.pc, data.miss_km) : null;
  const connectorColor =
    band?.label === "ALERT" ? "#d03b3b" : band?.label === "WATCH" ? "#ec835a" : "#c3c2b7";

  const m = uq?.models[model];
  const mOk = m && m.available ? m : null;
  const nomA = mOk?.asset.bands.nominal;
  const nomB = mOk?.object.bands.nominal;

  // Biggest k-sigma extent on screen, km: what the "uncertainty" view frames.
  const uqExtentKm = useMemo(() => {
    if (!mOk || !nomA || !nomB) return null;
    const big = Math.max(nomA.axes_rsw[0].sigma_km, nomB.axes_rsw[0].sigma_km,
      planeSigmas(mOk.plane.cov_km2)[0]);
    return Math.max(big * k, (uq?.plane.miss_plane_km ?? 0) * 1.5);
  }, [mOk, nomA, nomB, k, uq]);

  const onTick = useCallback((t: number, sepKm: number) => {
    if (sepEl.current) sepEl.current.textContent = fmtSep(sepKm);
    if (tauEl.current && scene) tauEl.current.textContent = fmtTau(t - scene.tcaTau);
    if (sliderEl.current && !dragging.current) {
      sliderEl.current.value = String(t);
    }
  }, [scene]);

  /** Instantly reframe: camera offset radially out from the TCA point so the
   * Earth stays behind the encounter, target locked on the TCA. */
  const jumpTo = useCallback((dist: number) => {
    const c = controlsRef.current;
    if (!c || !scene) return;
    const dir = scene.tcaMid.clone().normalize();
    const off = dir.multiplyScalar(dist).add(new THREE.Vector3(0, 0, dist * 0.45));
    (c.object as THREE.PerspectiveCamera).position.copy(scene.tcaMid.clone().add(off));
    c.target.copy(scene.tcaMid);
    c.update();
  }, [scene]);

  const closeUpDist = data ? Math.max(data.miss_km * 6, 4) * KM : 0.01;

  const camPos = useMemo((): Vec3 => {
    if (!scene) return [16, -20, 11];
    const d = scene.tcaMid.clone().normalize().multiplyScalar(6);
    return [scene.tcaMid.x + d.x, scene.tcaMid.y + d.y, scene.tcaMid.z + d.z + 3];
  }, [scene]);

  /** Freeze at TCA and frame the uncertainty there. "plane": look along the
   * relative velocity, so the encounter plane is face-on -- the Pc integral's
   * own picture (combined ellipse, hard-body circle, miss). "above": look
   * down the radial, where the along-track needles are seen full length. */
  const showUncertainty = useCallback((mode: "plane" | "above") => {
    const c = controlsRef.current;
    if (!scene || uqExtentKm == null || !uq || !c) return;
    sim.current = scene.tcaTau;
    setSpeedNow(0);
    const dist = uqExtentKm * 2.6 * KM;
    if (mode === "above") {
      jumpTo(dist);
      return;
    }
    const n = new THREE.Vector3(...uq.plane.normal);
    // a hair off-axis so OrbitControls' fixed up (+z) never lines up with the view
    const off = n.multiplyScalar(dist).add(new THREE.Vector3(0, 0, dist * 0.02));
    (c.object as THREE.PerspectiveCamera).position.copy(scene.tcaMid.clone().add(off));
    c.target.copy(scene.tcaMid);
    c.update();
  }, [scene, uqExtentKm, uq, jumpTo, setSpeedNow]);

  const isSynthetic = source.kind === "synthetic";

  return (
    <div
      onClick={onClose}
      style={{
        position: "fixed", inset: 0, zIndex: 1000, background: "rgba(5,5,7,0.78)",
        backdropFilter: "blur(3px)", display: "flex", alignItems: "center",
        justifyContent: "center", padding: 18,
      }}
    >
      <div
        className="card"
        onClick={(e) => e.stopPropagation()}
        style={{
          width: "min(1240px, 96vw)", height: "min(780px, 92vh)", padding: 0,
          display: "flex", overflow: "hidden",
        }}
      >
        <div style={{ flex: 1, position: "relative", minWidth: 0, background: "#050507" }}>
          {scene && data && (
            <Canvas
              key={data.tca}
              camera={{ position: camPos, fov: 45, up: [0, 0, 1], near: 0.0005, far: 500 }}
              gl={{ logarithmicDepthBuffer: true }}
              style={{ background: "#050507" }}
            >
              <ambientLight intensity={0.55} />
              <directionalLight position={[50, -30, 20]} intensity={1.4} />
              <Stars radius={200} depth={60} count={2500} factor={4} fade speed={0.5} />
              <Earth gmst0={data.gmst_rad_fine_t0} sim={sim} />
              {scene.coarse.map((t) => (
                <Line
                  key={t.role}
                  points={t.pts}
                  color={t.role === "asset" ? ASSET_COLOR : OBJECT_COLOR}
                  lineWidth={1.4}
                  transparent
                  opacity={0.5}
                />
              ))}
              {/* frozen miss vector at TCA — only resolvable once zoomed in */}
              <Line
                points={[scene.tcaA, scene.tcaB]}
                color={connectorColor}
                lineWidth={1}
                transparent
                opacity={0.4}
                dashed
                dashSize={0.001}
                gapSize={0.0006}
              />
              <points frustumCulled={false} position={scene.tcaMid}>
                <bufferGeometry>
                  <bufferAttribute attach="attributes-position" args={[new Float32Array(3), 3]} />
                </bufferGeometry>
                <pointsMaterial size={7} sizeAttenuation={false} color={connectorColor}
                  map={tcaTex} alphaTest={0.5} transparent opacity={0.8} depthWrite={false} />
              </points>
              <EncounterFrame
                tracks={[scene.fineA, scene.fineB]}
                stepS={data.fine.step_s}
                sim={sim}
                speedRef={speedRef}
                kin={[kinA, kinB]}
                connectorColor={connectorColor}
                onTick={onTick}
              />
              {mOk && nomA && nomB && showEll && (
                <>
                  <UncertaintyEllipsoid axes={nomA.axes_rsw} kin={kinA} k={k} color={ASSET_COLOR} />
                  <UncertaintyEllipsoid axes={nomB.axes_rsw} kin={kinB} k={k} color={OBJECT_COLOR} />
                </>
              )}
              {mOk && showEll && showBand && (["lo", "hi"] as const).map((end) => {
                const a = mOk.asset.bands[end];
                const b = mOk.object.bands[end];
                return a && b ? (
                  <group key={end}>
                    <UncertaintyEllipsoid axes={a.axes_rsw} kin={kinA} k={k} color={ASSET_COLOR}
                      opacity={0.05} wire={false} />
                    <UncertaintyEllipsoid axes={b.axes_rsw} kin={kinB} k={k} color={OBJECT_COLOR}
                      opacity={0.05} wire={false} />
                  </group>
                ) : null;
              })}
              {mOk && uq && showPlane && (
                <EncounterPlaneView
                  origin={uq.plane.origin_teme_km}
                  x={uq.plane.x_hat}
                  z={uq.plane.z_hat}
                  missPlaneKm={uq.plane.miss_plane_km}
                  cov={mOk.plane.cov_km2}
                  hbrKm={uq.hbr_km}
                  color={PLANE_COLOR}
                  hbrColor={HBR_COLOR}
                />
              )}
              {mOk && nomA && nomB && showCloud && (
                <>
                  <SampleCloud center={mOk.asset.r_teme_km} covTeme={nomA.cov_teme_km2}
                    color={ASSET_COLOR} seed={11} />
                  <SampleCloud center={mOk.object.r_teme_km} covTeme={nomB.cov_teme_km2}
                    color={OBJECT_COLOR} seed={29} />
                </>
              )}
              <OrbitControls ref={controlsRef} enableDamping dampingFactor={0.08}
                target={scene.tcaMid} minDistance={0.00005} maxDistance={120} />
            </Canvas>
          )}
          {!scene && !error && <Loader label={isSynthetic ? "building synthetic encounter" : "propagating encounter"} />}
          {(error || (data && !scene)) && (
            <div style={{ padding: 24 }} className="sub">
              couldn't build the encounter view{error ? ` — ${error}` : " (no propagable TLEs)"}
            </div>
          )}
          {isSynthetic && scene && (
            <div style={{
              position: "absolute", top: 10, left: 10, padding: "3px 9px", fontSize: 11.5,
              letterSpacing: 0.6, border: "1px solid #ec835a", color: "#ec835a",
              borderRadius: 4, background: "rgba(5,5,7,0.7)",
            }}>
              SYNTHETIC SCENARIO — not a real event
            </div>
          )}
          <button
            className="run-btn"
            onClick={onClose}
            aria-label="close inspector"
            style={{ position: "absolute", top: 10, right: 10, padding: "2px 10px" }}
          >
            ✕
          </button>
        </div>

        <div style={{ width: 318, flex: "none", overflowY: "auto", padding: 16,
          borderLeft: "1px solid var(--grid)" }}>
          <h2>Encounter inspector</h2>
          {isSynthetic && (
            <div style={{ border: "1px solid #ec835a", borderRadius: 6, padding: "8px 10px",
              margin: "0 0 10px", fontSize: 12, lineHeight: 1.45 }}>
              <b style={{ color: "#ec835a" }}>Synthetic scenario.</b>{" "}
              {synth ? synth.note : "A real asset TLE and a constructed secondary, built on request and not stored."}
              {synth && (
                <div className="muted" style={{ marginTop: 4 }}>
                  achieved: miss {synth.achieved.miss_plane_m.toFixed(0)} m · crossing{" "}
                  {synth.achieved.crossing_deg.toFixed(1)}°
                </div>
              )}
              <SyntheticForm
                params={source.kind === "synthetic" ? source.params : DEFAULT_SYNTHETIC}
                busy={busy}
                onBuild={(p) => setSource({ kind: "synthetic", params: p })} />
            </div>
          )}
          {data && band && scene && (
            <>
              <div style={{ fontSize: 13, lineHeight: 1.5 }}>
                <span style={{ color: ASSET_COLOR }}>●</span> {scene.names.asset}
                <div className="muted" style={{ padding: "1px 0 1px 2px" }}>vs</div>
                <span style={{ color: OBJECT_COLOR }}>●</span> {scene.names.object}
              </div>
              <div style={{ margin: "10px 0 2px" }}>
                <span className={band.cls}>{band.icon} {band.label}</span>
                <span className="muted"> · Pc {fmt.pc(data.pc)}</span>
              </div>
              <div className="sub">TCA {fmt.date(data.tca)}</div>

              <div style={{ margin: "16px 0 4px" }} className="sub">separation (live)</div>
              <div style={{ fontSize: 27, fontVariantNumeric: "tabular-nums" }}>
                <span ref={sepEl}>—</span>
              </div>
              <div className="sub" style={{ fontVariantNumeric: "tabular-nums" }}>
                <span ref={tauEl}>T−03:00</span> relative to closest approach
              </div>
              <div className="sub" style={{ marginTop: 6 }}>
                {isSynthetic ? "constructed" : "screened"} miss {fmtSep(data.miss_km)} · closing{" "}
                {data.rel_speed_kms.toFixed(1)} km/s
                <br />re-propagated min {fmtSep(scene.minSepKm)}
              </div>

              <input
                ref={sliderEl}
                type="range"
                min={0}
                max={scene.span}
                step={0.1}
                defaultValue={0}
                onInput={(e) => { sim.current = parseFloat(e.currentTarget.value); }}
                onPointerDown={() => { dragging.current = true; setSpeedNow(0); }}
                onPointerUp={() => { dragging.current = false; }}
                style={{ width: "100%", margin: "12px 0 8px" }}
                aria-label="scrub encounter time"
              />
              <div style={{ display: "flex", gap: 5, flexWrap: "wrap" }}>
                {SPEEDS.map(([label, v]) => (
                  <button key={label} className="run-btn" style={btn(v === speed)}
                    onClick={() => setSpeedNow(v)}>
                    {label}
                  </button>
                ))}
                <button className="run-btn" style={btn(false)}
                  onClick={() => { sim.current = scene.tcaTau; setSpeedNow(0); }}>
                  → TCA
                </button>
              </div>

              <div className="sub" style={{ margin: "14px 0 4px" }}>view</div>
              <div style={{ display: "flex", gap: 5, flexWrap: "wrap" }}>
                <button className="run-btn" style={btn(false)} onClick={() => jumpTo(6)}>
                  full orbits
                </button>
                <button className="run-btn" style={btn(false)} onClick={() => jumpTo(closeUpDist)}>
                  close-up
                </button>
                <button className="run-btn" style={btn(false)} disabled={uqExtentKm == null}
                  title="look along the relative velocity: the encounter plane face-on"
                  onClick={() => showUncertainty("plane")}>
                  encounter plane
                </button>
                <button className="run-btn" style={btn(false)} disabled={uqExtentKm == null}
                  title="look down the radial: the along-track extent of the ellipsoids"
                  onClick={() => showUncertainty("above")}>
                  from above
                </button>
              </div>

              {/* ------------------------------------------------ uncertainty */}
              <h2 style={{ marginTop: 18 }}>Uncertainty</h2>
              {!uq && !uqError && (
                <div className="sub">evaluating both models at TCA… (PI-GAT builds the
                  catalogue context the first time a day is asked for, ~10 s)</div>
              )}
              {uqError && <div className="sub">uncertainty unavailable — {uqError}</div>}
              {uq && (
                <>
                  <div style={{ display: "flex", gap: 5 }}>
                    {(["v2", "pigat"] as const).map((key) => {
                      const mm = uq.models[key];
                      return (
                        <button key={key} className="run-btn" style={btn(model === key)}
                          disabled={!mm.available}
                          title={mm.available ? undefined : mm.reason}
                          onClick={() => setModel(key)}>
                          {key === "v2" ? "v2 quantile" : "PI-GAT"}
                        </button>
                      );
                    })}
                  </div>
                  {m && !m.available && <div className="sub" style={{ marginTop: 4 }}>{m.reason}</div>}
                  {mOk && (
                    <>
                      <div className="sub" style={{ marginTop: 6 }}>
                        {model === "v2"
                          ? "Three independent widths per object from 4 orbit inputs: the ellipsoid is axis-aligned in RSW."
                          : `Full correlated covariance from the catalogue graph (context: ${mOk.context_mode ?? "—"}): the ellipsoid can tilt.`}
                      </div>
                      <div style={{ display: "flex", gap: 5, marginTop: 8, alignItems: "center" }}>
                        {[1, 2, 3].map((kk) => (
                          <button key={kk} className="run-btn" style={btn(k === kk)}
                            onClick={() => setK(kk)}>
                            {kk}σ
                          </button>
                        ))}
                        <span className="muted" style={{ fontSize: 11.5 }}>
                          holds {(chi3Containment(k) * 100).toFixed(0)}% (3D)
                        </span>
                      </div>
                      <div style={{ display: "grid", gap: 4, marginTop: 8 }}>
                        <Check label="ellipsoids riding the objects" checked={showEll} onChange={setShowEll} />
                        <Check label="Pc band shells (0.5 / 0.997 ends)" checked={showBand}
                          onChange={setShowBand} disabled={!showEll} />
                        <Check label="encounter plane at TCA" checked={showPlane} onChange={setShowPlane} />
                        <Check label="sample cloud at TCA (1,500 draws each)" checked={showCloud}
                          onChange={setShowCloud} />
                      </div>

                      <ObjectUq name={scene.names.asset} color={ASSET_COLOR} m={mOk} role="asset" />
                      <ObjectUq name={scene.names.object} color={OBJECT_COLOR} m={mOk} role="object" />

                      <div style={{ fontSize: 12, marginTop: 8, lineHeight: 1.5 }}>
                        <div className="muted">encounter plane (combined)</div>
                        <div className="mono" style={{ fontSize: 11.5 }}>
                          1σ {fmtKm(planeSigmas(mOk.plane.cov_km2)[0])} × {fmtKm(planeSigmas(mOk.plane.cov_km2)[1])}
                          {" "}· miss {fmtKm(uq.plane.miss_plane_km)} · HBR {fmtKm(uq.hbr_km)}
                        </div>
                        <div style={{ marginTop: 4 }}>
                          Pc <b>{fmt.pc(mOk.pc)}</b>
                          {mOk.pc_band && mOk.pc_lo != null && mOk.pc_hi != null && (
                            <span className="muted"> (band {fmt.pc(mOk.pc_lo)} – {fmt.pc(mOk.pc_hi)})</span>
                          )}
                        </div>
                        {(() => {
                          const other = uq.models[model === "v2" ? "pigat" : "v2"];
                          return other.available ? (
                            <div className="muted">
                              {model === "v2" ? "PI-GAT" : "v2"} on the same encounter: Pc {fmt.pc(other.pc)}
                            </div>
                          ) : null;
                        })()}
                        {!isSynthetic && uq.stored_pc != null && (
                          <div className="muted">stored screening Pc {fmt.pc(uq.stored_pc)}</div>
                        )}
                      </div>
                    </>
                  )}
                </>
              )}

              <div className="legend" style={{ marginTop: 14, flexDirection: "column", gap: 6 }}>
                <div className="item"><span className="swatch" style={{ background: ASSET_COLOR }} />asset orbit, position, ellipsoid</div>
                <div className="item"><span className="swatch" style={{ background: OBJECT_COLOR }} />secondary orbit, position, ellipsoid</div>
                <div className="item"><span className="swatch" style={{ background: PLANE_COLOR }} />combined 1/2/3σ in the encounter plane
                  ({[1, 2, 3].map((kk) => `${(chi2Containment(kk) * 100).toFixed(0)}%`).join(" / ")})</div>
                <div className="item"><span className="swatch" style={{ background: HBR_COLOR }} />hard-body circle + in-plane miss</div>
                <div className="item"><span className="swatch" style={{ background: connectorColor }} />separation line · TCA point</div>
              </div>

              <p className="sub" style={{ marginTop: 12 }}>
                Pc is the share of the combined ellipse's probability that falls inside
                the hard-body circle. At TLE-grade uncertainty the ellipse is kilometres
                across and the circle metres, so Pc is set by how wide and how tilted
                the ellipse is where the circle sits — which is why the model's shape
                matters. Everything is drawn at true scale: zoom in to see the circle.
              </p>
              <p className="sub" style={{ marginTop: 8 }}>
                {isSynthetic
                  ? "The secondary's TLE is constructed; both models still evaluate it as they would any TLE (PI-GAT with the real catalogue as context, but no history for the object)."
                  : "Tracks and uncertainty re-propagated from current TLEs at the exactly refined TCA; they can differ slightly from the stored screening values."}
                {" "}Inertial (TEME) frame · drag to orbit, scroll to zoom.
              </p>
              {source.kind === "conjunction" && (
                <p style={{ marginTop: 10, fontSize: 13 }}>
                  <Link to={`/conjunctions/${source.id}`}>full analysis →</Link>
                </p>
              )}
            </>
          )}
        </div>
      </div>
    </div>
  );
}

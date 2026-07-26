import {
  useCallback, useEffect, useMemo, useRef, useState, type MutableRefObject,
} from "react";
import { Link } from "react-router-dom";
import * as THREE from "three";
import { Canvas, useFrame } from "@react-three/fiber";
import { Line, OrbitControls, Stars } from "@react-three/drei";
import { api, fmt, riskBand, type EncounterTracks } from "../api";
import { Earth, KM, PREFERS_REDUCED, type SimRef } from "./orbitScene";
import { Loader } from "./Loader";

/** Modal 3D view of a single conjunction: both full orbits, the two objects
 * flying a dense TCA±3 min window on a shared loopable clock, and a live
 * separation line between them. Opened by clicking a TCA marker on the map.
 *
 * Color follows the entity: the asset keeps the blue its orbit has on the
 * main map; the secondary gets the magenta series hue. The band color
 * (alert/watch) is reserved for the separation line + risk chip. */
const ASSET_COLOR = "#3987e5";   // --series-1
const OBJECT_COLOR = "#d55181";  // --series-3

const SPEEDS: [string, number][] = [
  ["⏸", 0], ["1×", 1], ["10×", 10], ["30×", 30], ["60×", 60],
];

type Vec3 = [number, number, number];

function fmtSep(km: number): string {
  if (km < 1) return `${Math.round(km * 1000)} m`;
  if (km < 100) return `${km.toFixed(2)} km`;
  return `${Math.round(km)} km`;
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

/** The animated layer: advances the loop clock, moves both bodies along
 * their fine tracks, stretches the separation line between them, and reports
 * (τ, separation) each frame for the imperatively-updated HUD. */
function EncounterFrame(props: {
  tracks: [Vec3[], Vec3[]]; // scene units, index-aligned on one time grid
  stepS: number;
  sim: SimRef;
  /* a ref, not state: pause/jump must reach the frame loop synchronously,
   * or frames keep advancing at the old speed until React commits */
  speedRef: MutableRefObject<number>;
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

export function EncounterInspector(props: { conjId: number; onClose: () => void }) {
  const { conjId, onClose } = props;
  const [data, setData] = useState<EncounterTracks | null>(null);
  const [error, setError] = useState<string | null>(null);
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

  useEffect(() => {
    let alive = true;
    api.encounter(conjId)
      .then((d) => alive && setData(d))
      .catch((e) => alive && setError(String(e)));
    return () => { alive = false; };
  }, [conjId]);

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
          width: "min(1180px, 96vw)", height: "min(740px, 92vh)", padding: 0,
          display: "flex", overflow: "hidden",
        }}
      >
        <div style={{ flex: 1, position: "relative", minWidth: 0, background: "#050507" }}>
          {scene && data && (
            <Canvas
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
                connectorColor={connectorColor}
                onTick={onTick}
              />
              <OrbitControls ref={controlsRef} enableDamping dampingFactor={0.08}
                target={scene.tcaMid} minDistance={0.002} maxDistance={120} />
            </Canvas>
          )}
          {!scene && !error && <Loader label="propagating encounter" />}
          {(error || (data && !scene)) && (
            <div style={{ padding: 24 }} className="sub">
              couldn't build the encounter view{error ? ` — ${error}` : " (no propagable TLEs)"}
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

        <div style={{ width: 292, flex: "none", overflowY: "auto", padding: 16,
          borderLeft: "1px solid var(--grid)" }}>
          <h2>Encounter inspector</h2>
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
                screened miss {fmtSep(data.miss_km)} · closing {data.rel_speed_kms.toFixed(1)} km/s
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
                  <button key={label} className="run-btn"
                    style={{
                      padding: "3px 9px", fontSize: 12,
                      ...(v === speed
                        ? { borderColor: "var(--series-1)", color: "var(--series-1)" }
                        : {}),
                    }}
                    onClick={() => setSpeedNow(v)}>
                    {label}
                  </button>
                ))}
                <button className="run-btn" style={{ padding: "3px 9px", fontSize: 12 }}
                  onClick={() => { sim.current = scene.tcaTau; setSpeedNow(0); }}>
                  → TCA
                </button>
              </div>

              <div className="sub" style={{ margin: "14px 0 4px" }}>view</div>
              <div style={{ display: "flex", gap: 5 }}>
                <button className="run-btn" style={{ padding: "3px 9px", fontSize: 12 }}
                  onClick={() => jumpTo(6)}>
                  full orbits
                </button>
                <button className="run-btn" style={{ padding: "3px 9px", fontSize: 12 }}
                  onClick={() => jumpTo(closeUpDist)}>
                  close-up
                </button>
              </div>

              <div className="legend" style={{ marginTop: 14, flexDirection: "column", gap: 6 }}>
                <div className="item"><span className="swatch" style={{ background: ASSET_COLOR }} />asset orbit + position</div>
                <div className="item"><span className="swatch" style={{ background: OBJECT_COLOR }} />secondary orbit + position</div>
                <div className="item"><span className="swatch" style={{ background: connectorColor }} />separation line · TCA point</div>
              </div>

              <p className="sub" style={{ marginTop: 12 }}>
                The animation replays TCA ± 3 min. The two orbits barely change —
                what changes is <i>where along them</i> each object is, and for a
                few seconds they arrive at the crossing almost together.
              </p>
              <p className="sub" style={{ marginTop: 8 }}>
                Tracks re-propagated from current TLEs; the live minimum can
                differ slightly from the screened miss distance if a fresher
                TLE has arrived since. Inertial (TEME) frame · drag to orbit,
                scroll to zoom.
              </p>
              <p style={{ marginTop: 10, fontSize: 13 }}>
                <Link to={`/conjunctions/${conjId}`}>full analysis →</Link>
              </p>
            </>
          )}
        </div>
      </div>
    </div>
  );
}

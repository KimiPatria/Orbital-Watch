import { useEffect, useMemo, useRef, useState } from "react";
import { Link } from "react-router-dom";
import * as THREE from "three";
import { Canvas, useFrame } from "@react-three/fiber";
import { Line, OrbitControls, Stars } from "@react-three/drei";
import {
  api, fmt, riskBand,
  type CatalogPositions, type Conjunction, type OrbitTracks, type TrackUncertainty,
  type WatchlistAsset,
} from "../api";
import { BrandSplash } from "../components/BrandSplash";
import {
  DEFAULT_SYNTHETIC, EncounterInspector, type EncounterSource,
} from "../components/EncounterInspector";
import { Loader } from "../components/Loader";
import {
  Earth, KM, PREFERS_REDUCED, SimDriver, type SimRef,
} from "../components/orbitScene";
import { UncertaintyEllipsoid, type Kin } from "../components/uncertaintyScene";

/** Uncertainty-ellipsoid display: off, true scale, or an explicitly
 * labelled exaggeration (at true scale a 25 km along-track sigma is 0.4% of
 * an Earth radius: invisible from orbit distance). */
const ELLIPSOID_SCALES: [string, number][] = [["off", 0], ["true scale", 1], ["×20", 20], ["×100", 100]];

const SPEEDS: [string, number][] = [
  ["⏸", 0], ["1×", 1], ["60×", 60], ["300×", 300], ["1200×", 1200],
];

function DebrisCloud(props: { data: CatalogPositions }) {
  const { positions, watchedPositions } = useMemo(() => {
    const other: number[] = [];
    const watched: number[] = [];
    for (const p of props.data.points) {
      const target = p.watched ? watched : other;
      target.push(p.r[0] * KM, p.r[1] * KM, p.r[2] * KM);
    }
    return {
      positions: new Float32Array(other),
      watchedPositions: new Float32Array(watched),
    };
  }, [props.data]);

  return (
    <group>
      <points>
        <bufferGeometry>
          <bufferAttribute attach="attributes-position" args={[positions, 3]} />
        </bufferGeometry>
        <pointsMaterial size={0.025} color="#898781" sizeAttenuation
          transparent opacity={0.75} depthWrite={false} />
      </points>
      <points>
        <bufferGeometry>
          <bufferAttribute attach="attributes-position" args={[watchedPositions, 3]} />
        </bufferGeometry>
        <pointsMaterial size={0.09} color="#3987e5" sizeAttenuation />
      </points>
    </group>
  );
}

/** A satellite flying its propagated track on the shared sim clock:
 * a bright core with a pulsing additive halo, optionally carrying its
 * uncertainty ellipsoid (oriented by its live RSW frame). */
function MovingSat(props: {
  points: [number, number, number][];
  stepS: number;
  sim: SimRef;
  uncertainty?: TrackUncertainty | null;
  ellipsoidScale: number;
}) {
  const grp = useRef<THREE.Group>(null);
  const halo = useRef<THREE.Mesh>(null);
  const kin = useRef<Kin>({ p: new THREE.Vector3(), v: new THREE.Vector3() });
  const n = props.points.length;
  const u = props.uncertainty;
  const drawEllipsoid = props.ellipsoidScale > 0 && !!u?.axes_rsw && !u.extrapolated;
  useFrame(({ clock }) => {
    if (!grp.current || n < 2) return;
    const span = (n - 1) * props.stepS;
    let t = props.sim.current % span;
    if (t < 0) t += span;
    const f = t / props.stepS;
    const i = Math.min(Math.floor(f), n - 2);
    const w = f - i;
    const a = props.points[i];
    const b = props.points[i + 1];
    grp.current.position.set(
      a[0] + (b[0] - a[0]) * w,
      a[1] + (b[1] - a[1]) * w,
      a[2] + (b[2] - a[2]) * w,
    );
    kin.current.p.copy(grp.current.position);
    kin.current.v.set(b[0] - a[0], b[1] - a[1], b[2] - a[2]);
    halo.current?.scale.setScalar(1 + 0.3 * Math.sin(clock.elapsedTime * 3));
  });
  if (n < 2) return null;
  return (
    <>
      <group ref={grp}>
        <mesh>
          <sphereGeometry args={[0.05, 12, 12]} />
          <meshBasicMaterial color="#bfe0ff" />
        </mesh>
        <mesh ref={halo}>
          <sphereGeometry args={[0.12, 12, 12]} />
          <meshBasicMaterial color="#3987e5" transparent opacity={0.4}
            blending={THREE.AdditiveBlending} depthWrite={false} />
        </mesh>
      </group>
      {drawEllipsoid && (
        <UncertaintyEllipsoid axes={u!.axes_rsw!} kin={kin} k={1} color="#7fb6ff"
          exaggerate={props.ellipsoidScale} opacity={0.22} />
      )}
    </>
  );
}

function ConjunctionMarker(props: {
  position: [number, number, number];
  color: string;
  onClick: () => void;
}) {
  const ref = useRef<THREE.Mesh>(null);
  const [hover, setHover] = useState(false);
  useFrame(({ clock }) => {
    const s = (hover ? 1.6 : 1) + 0.35 * Math.sin(clock.elapsedTime * 3.5);
    ref.current?.scale.setScalar(s);
  });
  useEffect(() => {
    document.body.style.cursor = hover ? "pointer" : "";
    return () => { document.body.style.cursor = ""; };
  }, [hover]);
  return (
    <group position={props.position}>
      <mesh ref={ref}>
        <sphereGeometry args={[0.05, 12, 12]} />
        <meshBasicMaterial color={props.color} />
      </mesh>
      {/* generous invisible hit target — the visible dot is only ~4 px */}
      <mesh
        onClick={(e) => { console.log("DEBUG marker click"); e.stopPropagation(); props.onClick(); }}
        onPointerOver={(e) => { e.stopPropagation(); setHover(true); }}
        onPointerOut={() => setHover(false)}
      >
        <sphereGeometry args={[0.35, 8, 8]} />
        <meshBasicMaterial transparent opacity={0} depthWrite={false} />
      </mesh>
    </group>
  );
}

/** Expanding, fading radar-ping shell around a marker. */
function PingShell(props: {
  position: [number, number, number];
  color: string;
  delay?: number;
}) {
  const ref = useRef<THREE.Mesh>(null);
  const mat = useRef<THREE.MeshBasicMaterial>(null);
  useFrame(({ clock }) => {
    const t = ((clock.elapsedTime + (props.delay ?? 0)) % 2.4) / 2.4;
    ref.current?.scale.setScalar(1 + t * 7);
    if (mat.current) mat.current.opacity = 0.45 * (1 - t);
  });
  return (
    <mesh ref={ref} position={props.position}>
      <sphereGeometry args={[0.06, 16, 16]} />
      <meshBasicMaterial ref={mat} color={props.color} transparent opacity={0.45}
        blending={THREE.AdditiveBlending} depthWrite={false} side={THREE.DoubleSide} />
    </mesh>
  );
}

export function OrbitView() {
  const [tracks, setTracks] = useState<OrbitTracks | null>(null);
  const [cloud, setCloud] = useState<CatalogPositions | null>(null);
  const [assets, setAssets] = useState<WatchlistAsset[]>([]);
  const [events, setEvents] = useState<Conjunction[]>([]);
  const [markers, setMarkers] = useState<{ pos: [number, number, number]; color: string; id: number }[]>([]);
  const [inspect, setInspect] = useState<EncounterSource | null>(null);
  const setInspectId = (id: number) => setInspect({ kind: "conjunction", id });
  const [showCloud, setShowCloud] = useState(true);
  const [ellScale, setEllScale] = useState(0);
  const [simSpeed, setSimSpeed] = useState(PREFERS_REDUCED ? 0 : 300);
  const sim = useRef(0);

  // Stage choreography: orbital loader while the scene warms up behind an
  // opaque cover → ORBITALWATCH splash once GL + data are ready → reveal.
  const [phase, setPhase] = useState<"loading" | "splash" | "live">("loading");
  const [canvasOn, setCanvasOn] = useState(false);
  const [glReady, setGlReady] = useState(false);
  const [dataReady, setDataReady] = useState(false);

  // Mount the Canvas a beat after the loader so its first paint isn't blocked
  // by the synchronous scene build (land-mask raster, geometry).
  useEffect(() => {
    const t = setTimeout(() => setCanvasOn(true), 80);
    return () => clearTimeout(t);
  }, []);

  useEffect(() => {
    const loads: Promise<unknown>[] = [
      api.watchlist().then(async (w) => {
        setAssets(w);
        if (w.length) {
          setTracks(await api.orbits(w.map((a) => a.norad_id), 100));
        }
      }),
      api.catalogPositions(6000).then(setCloud).catch(() => {}),
      api.conjunctions("upcoming=true&limit=12").then(async (evs) => {
        setEvents(evs);
        // Fetch geometry for the top events to place TCA markers
        const top = evs.slice(0, 6);
        const details = await Promise.all(top.map((e) => api.conjunction(e.id).catch(() => null)));
        const mk: { pos: [number, number, number]; color: string; id: number }[] = [];
        for (const d of details) {
          if (!d?.geometry) continue;
          const band = riskBand(d.pc, d.miss_km);
          const r = d.geometry.asset_r_teme;
          mk.push({
            id: d.id,
            pos: [r[0] * KM, r[1] * KM, r[2] * KM],
            color: band.label === "ALERT" ? "#d03b3b" : band.label === "WATCH" ? "#ec835a" : "#c3c2b7",
          });
        }
        setMarkers(mk);
      }),
    ];
    let alive = true;
    Promise.allSettled(loads).then(() => alive && setDataReady(true));
    // safety valve: never trap the view behind the cover if the API hangs
    const cap = setTimeout(() => setDataReady(true), 12000);
    return () => {
      alive = false;
      clearTimeout(cap);
    };
  }, []);

  useEffect(() => {
    if (phase === "loading" && glReady && dataReady) setPhase("splash");
  }, [phase, glReady, dataReady]);

  const scaledTracks = useMemo(
    () =>
      tracks?.tracks.map((t) => ({
        id: t.norad_id,
        pts: t.points_teme_km.map(
          (p) => [p[0] * KM, p[1] * KM, p[2] * KM] as [number, number, number],
        ),
      })) ?? [],
    [tracks],
  );

  return (
    <div className="grid" style={{ gridTemplateColumns: "1fr 300px", gap: 14, height: "100%" }}>
      <div className="card orbit-stage" style={{ padding: 0, overflow: "hidden", minHeight: 540 }}>
        {canvasOn && (
        <Canvas
          camera={{ position: [16, -20, 11], fov: 45, up: [0, 0, 1], near: 0.1, far: 500 }}
          style={{ background: "#050507" }}
          onCreated={() => setGlReady(true)}
          onPointerMissed={(e) => console.log("DEBUG pointer missed", e.clientX, e.clientY)}
        >
          <ambientLight intensity={0.55} />
          <directionalLight position={[50, -30, 20]} intensity={1.4} />
          <Stars radius={200} depth={60} count={3000} factor={4} fade speed={0.6} />
          <SimDriver sim={sim} speed={simSpeed} />
          <Earth gmst0={tracks?.gmst_rad_t0 ?? cloud?.gmst_rad ?? 0} sim={sim} />
          {showCloud && cloud && <DebrisCloud data={cloud} />}
          {scaledTracks.map((t) => (
            <Line
              key={t.id}
              points={t.pts}
              color="#3987e5"
              lineWidth={1.4}
              transparent
              opacity={0.55}
            />
          ))}
          {tracks && scaledTracks.map((t) => (
            <MovingSat key={t.id} points={t.pts} stepS={tracks.step_s} sim={sim}
              uncertainty={tracks.tracks.find((x) => x.norad_id === t.id)?.uncertainty}
              ellipsoidScale={ellScale} />
          ))}
          {markers.map((m) => (
            <group key={m.id}>
              <ConjunctionMarker position={m.pos} color={m.color}
                onClick={() => setInspectId(m.id)} />
              <PingShell position={m.pos} color={m.color} />
              <PingShell position={m.pos} color={m.color} delay={1.2} />
            </group>
          ))}
          <OrbitControls enableDamping dampingFactor={0.08} minDistance={7.5} maxDistance={120}
            autoRotate={!PREFERS_REDUCED} autoRotateSpeed={0.4} />
        </Canvas>
        )}
        {phase === "loading" && (
          <div className="stage-cover">
            <Loader label="loading 3D scene" />
          </div>
        )}
        {phase === "splash" && <BrandSplash onDone={() => setPhase("live")} />}
      </div>

      <div className="grid" style={{ alignContent: "start" }}>
        <div className="card">
          <h2>Scene</h2>
          <label style={{ display: "flex", gap: 8, alignItems: "center", cursor: "pointer" }}>
            <input type="checkbox" checked={showCloud} onChange={(e) => setShowCloud(e.target.checked)} />
            catalog cloud ({cloud ? cloud.count : "…"} objects)
          </label>
          <div style={{ margin: "12px 0 4px" }}>
            <div className="sub" style={{ marginBottom: 6 }}>time-lapse</div>
            <div style={{ display: "flex", gap: 5, flexWrap: "wrap" }}>
              {SPEEDS.map(([label, v]) => (
                <button key={label} className="run-btn"
                  style={{
                    padding: "3px 10px", fontSize: 12,
                    ...(v === simSpeed
                      ? { borderColor: "var(--series-1)", color: "var(--series-1)" }
                      : {}),
                  }}
                  onClick={() => setSimSpeed(v)}>
                  {label}
                </button>
              ))}
            </div>
            <p className="sub" style={{ marginTop: 8 }}>
              Satellites fly their propagated tracks while the Earth spins at the
              matched sidereal rate — same clock, just faster.
            </p>
          </div>
          <div style={{ margin: "12px 0 4px" }}>
            <div className="sub" style={{ marginBottom: 6 }}>
              uncertainty ellipsoids ({tracks?.uncertainty_model === "pigat_conformal" ? "PI-GAT" : "v2"}, 1σ)
            </div>
            <div style={{ display: "flex", gap: 5, flexWrap: "wrap" }}>
              {ELLIPSOID_SCALES.map(([label, v]) => (
                <button key={label} className="run-btn"
                  style={{
                    padding: "3px 10px", fontSize: 12,
                    ...(v === ellScale
                      ? { borderColor: "var(--series-1)", color: "var(--series-1)" }
                      : {}),
                  }}
                  onClick={() => setEllScale(v)}>
                  {label}
                </button>
              ))}
            </div>
            {(() => {
              const us = tracks?.tracks.map((t) => t.uncertainty).filter(Boolean) ?? [];
              const stale = us.filter((x) => x?.extrapolated);
              if (ellScale > 0 && stale.length) {
                const ages = stale.map((x) => x!.age_days ?? 0);
                return (
                  <p className="sub" style={{ marginTop: 8 }}>
                    {stale.length} of {us.length} TLEs are{" "}
                    {Math.round(Math.min(...ages)) === Math.round(Math.max(...ages))
                      ? Math.round(Math.min(...ages))
                      : `${Math.round(Math.min(...ages))}–${Math.round(Math.max(...ages))}`}{" "}
                    days old, past the 12 days the models were
                    fitted on, so their ellipsoids are not drawn (the sigma there is an
                    extrapolation, capped by v2). Fresh TLEs bring them back; the synthetic
                    encounter below always has valid ages.
                  </p>
                );
              }
              return ellScale > 1 ? (
                <p className="sub" style={{ marginTop: 8 }}>
                  Exaggerated ×{ellScale} so they read from orbit distance; the true shape
                  is the same needle along-track.
                </p>
              ) : null;
            })()}
          </div>
          <div className="legend" style={{ marginTop: 10, flexDirection: "column", gap: 6 }}>
            <div className="item"><span className="swatch" style={{ background: "#5ecbff" }} />coastlines (Earth-fixed, spins with GMST)</div>
            <div className="item"><span className="swatch" style={{ background: "#bfe0ff" }} />watchlist satellite (time-lapse position)</div>
            <div className="item"><span className="swatch" style={{ background: "#3987e5" }} />watchlist orbits (next ~100 min)</div>
            <div className="item"><span className="swatch" style={{ background: "#898781" }} />catalog objects (snapshot at t₀)</div>
            <div className="item"><span className="swatch" style={{ background: "#d03b3b" }} />conjunction TCA (alert)</div>
            <div className="item"><span className="swatch" style={{ background: "#ec835a" }} />conjunction TCA (watch)</div>
          </div>
          <p className="sub" style={{ marginTop: 10 }}>
            Inertial (TEME) frame · drag to orbit, scroll to zoom.
            Click a TCA marker to inspect that encounter in 3D.
            {tracks && <> Snapshot {fmt.date(tracks.t0)}.</>}
          </p>
        </div>

        <div className="card">
          <h2>Assets</h2>
          {assets.map((a) => (
            <div key={a.norad_id} style={{ padding: "4px 0", fontSize: 13 }}>
              <span style={{ color: "var(--series-1)" }}>●</span>{" "}
              {a.name || a.label || a.norad_id}
              <span className="muted"> · {a.upcoming_events} events</span>
            </div>
          ))}
        </div>

        <div className="card">
          <h2>Nearest events</h2>
          {events.slice(0, 6).map((e) => {
            const band = riskBand(e.pc, e.miss_km);
            return (
              <div key={e.id} style={{ padding: "5px 0", fontSize: 12.5 }}>
                <span className={band.cls}>{band.icon}</span>{" "}
                <Link to={`/conjunctions/${e.id}`}>
                  {e.asset_name || e.asset_norad} · {fmt.km(e.miss_km)} km
                </Link>{" "}
                <button className="run-btn" title="inspect encounter in 3D"
                  style={{ padding: "0 6px", fontSize: 11 }}
                  onClick={() => setInspectId(e.id)}>
                  ◉ 3D
                </button>
                <div className="muted">{fmt.date(e.tca)}</div>
              </div>
            );
          })}
          {events.length === 0 && (
            <div className="muted" style={{ fontSize: 12.5 }}>
              none upcoming — the archive's TLEs end in late July 2026, so its
              conjunctions are all in the past.
            </div>
          )}
          <button className="run-btn" style={{ marginTop: 10, padding: "4px 10px", fontSize: 12.5 }}
            onClick={() => setInspect({ kind: "synthetic", params: DEFAULT_SYNTHETIC })}>
            ◉ synthetic encounter
          </button>
          <div className="sub" style={{ marginTop: 4 }}>
            FLOCK 4G-15's real TLE against a constructed secondary, with both
            uncertainty models drawn at TCA. Not a real event.
          </div>
        </div>
      </div>

      {inspect !== null && (
        <EncounterInspector source={inspect} onClose={() => setInspect(null)} />
      )}
    </div>
  );
}

import { useEffect, useMemo, useRef, useState } from "react";
import { Link } from "react-router-dom";
import * as THREE from "three";
import { Canvas, useFrame } from "@react-three/fiber";
import { Line, OrbitControls, Stars } from "@react-three/drei";
import {
  api, fmt, riskBand,
  type CatalogPositions, type Conjunction, type OrbitTracks, type WatchlistAsset,
} from "../api";
import { coastlineSegments, landMaskTexture } from "../coastlines";
import { earthSphereGeometry } from "../earthSphere";

/** Scene scale: 1 unit = 1000 km (Earth radius ≈ 6.371). All positions come
 * from the backend in TEME km; we render TEME directly with z up. */
const KM = 1 / 1000;
const R_EARTH = 6371 * KM;

function Earth(props: { gmstRad: number }) {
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

  return (
    <group>
      <mesh geometry={oceanGeo} rotation={[0, 0, props.gmstRad]}>
        <meshStandardMaterial map={landTexture} roughness={0.9} metalness={0.1} />
      </mesh>
      <lineSegments rotation={[0, 0, props.gmstRad]} geometry={gridGeo}>
        <lineBasicMaterial color="#1d4d7d" transparent opacity={0.25} />
      </lineSegments>
      <lineSegments rotation={[0, 0, props.gmstRad]}>
        <bufferGeometry>
          <bufferAttribute attach="attributes-position" args={[coastlines, 3]} />
        </bufferGeometry>
        <lineBasicMaterial color="#5ecbff" transparent opacity={0.85} />
      </lineSegments>
      <mesh>
        <sphereGeometry args={[R_EARTH * 1.03, 48, 32]} />
        <meshBasicMaterial color="#2a6db5" transparent opacity={0.07}
          side={THREE.BackSide} blending={THREE.AdditiveBlending} depthWrite={false} />
      </mesh>
    </group>
  );
}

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

function ConjunctionMarker(props: { position: [number, number, number]; color: string }) {
  const ref = useRef<THREE.Mesh>(null);
  useFrame(({ clock }) => {
    const s = 1 + 0.35 * Math.sin(clock.elapsedTime * 3.5);
    ref.current?.scale.setScalar(s);
  });
  return (
    <mesh ref={ref} position={props.position}>
      <sphereGeometry args={[0.05, 12, 12]} />
      <meshBasicMaterial color={props.color} />
    </mesh>
  );
}

export function OrbitView() {
  const [tracks, setTracks] = useState<OrbitTracks | null>(null);
  const [cloud, setCloud] = useState<CatalogPositions | null>(null);
  const [assets, setAssets] = useState<WatchlistAsset[]>([]);
  const [events, setEvents] = useState<Conjunction[]>([]);
  const [markers, setMarkers] = useState<{ pos: [number, number, number]; color: string; id: number }[]>([]);
  const [showCloud, setShowCloud] = useState(true);

  useEffect(() => {
    api.watchlist().then(async (w) => {
      setAssets(w);
      if (w.length) {
        setTracks(await api.orbits(w.map((a) => a.norad_id), 100));
      }
    });
    api.catalogPositions(6000).then(setCloud).catch(() => {});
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
    });
  }, []);

  return (
    <div className="grid" style={{ gridTemplateColumns: "1fr 300px", gap: 14, height: "100%" }}>
      <div className="card" style={{ padding: 0, overflow: "hidden", minHeight: 540 }}>
        <Canvas
          camera={{ position: [16, -20, 11], fov: 45, up: [0, 0, 1], near: 0.1, far: 500 }}
          style={{ background: "#050507" }}
        >
          <ambientLight intensity={0.55} />
          <directionalLight position={[50, -30, 20]} intensity={1.4} />
          <Stars radius={200} depth={60} count={3000} factor={4} fade speed={0.4} />
          <Earth gmstRad={tracks?.gmst_rad_t0 ?? cloud?.gmst_rad ?? 0} />
          {showCloud && cloud && <DebrisCloud data={cloud} />}
          {tracks?.tracks.map((t) => (
            <Line
              key={t.norad_id}
              points={t.points_teme_km.map((p) => [p[0] * KM, p[1] * KM, p[2] * KM] as [number, number, number])}
              color="#3987e5"
              lineWidth={1.4}
              transparent
              opacity={0.9}
            />
          ))}
          {markers.map((m) => (
            <ConjunctionMarker key={m.id} position={m.pos} color={m.color} />
          ))}
          <OrbitControls enableDamping dampingFactor={0.08} minDistance={7.5} maxDistance={120} />
        </Canvas>
      </div>

      <div className="grid" style={{ alignContent: "start" }}>
        <div className="card">
          <h2>Scene</h2>
          <label style={{ display: "flex", gap: 8, alignItems: "center", cursor: "pointer" }}>
            <input type="checkbox" checked={showCloud} onChange={(e) => setShowCloud(e.target.checked)} />
            catalog cloud ({cloud ? cloud.count : "…"} objects)
          </label>
          <div className="legend" style={{ marginTop: 10, flexDirection: "column", gap: 6 }}>
            <div className="item"><span className="swatch" style={{ background: "#5ecbff" }} />coastlines (Earth-fixed, spins with GMST)</div>
            <div className="item"><span className="swatch" style={{ background: "#3987e5" }} />watchlist orbits (next ~100 min)</div>
            <div className="item"><span className="swatch" style={{ background: "#898781" }} />catalog objects (now)</div>
            <div className="item"><span className="swatch" style={{ background: "#d03b3b" }} />conjunction TCA (alert)</div>
            <div className="item"><span className="swatch" style={{ background: "#ec835a" }} />conjunction TCA (watch)</div>
          </div>
          <p className="sub" style={{ marginTop: 10 }}>
            Inertial (TEME) frame · drag to orbit, scroll to zoom.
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
                </Link>
                <div className="muted">{fmt.date(e.tca)}</div>
              </div>
            );
          })}
          {events.length === 0 && <div className="muted">none upcoming</div>}
        </div>
      </div>
    </div>
  );
}

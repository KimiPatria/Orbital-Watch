import { useThree, type ThreeEvent } from "@react-three/fiber";
import { useCallback, useEffect, useMemo, useRef } from "react";
import * as THREE from "three";
import { KM } from "../../components/orbitScene";
import { clock } from "../clock";
import { stateAt } from "../orbit";
import { satOf, select, type EventRow, type RiskLevel } from "../store";
import { RISK_COLOR } from "../ui";
import { LiveSegments, dotTexture } from "./bits";

const SIZE: Record<RiskLevel, number> = { ALERT: 12, WATCH: 7, LOW: 4 };
const LEVELS: RiskLevel[] = ["LOW", "WATCH", "ALERT"];

/** Where each listed event will happen: one mark at the asset's position at TCA. */
export function EventMarkers(props: { events: EventRow[]; selected: number | null; pickable: boolean }) {
  const byRisk = useMemo(() => {
    const g: Record<RiskLevel, EventRow[]> = { ALERT: [], WATCH: [], LOW: [] };
    for (const e of props.events) if (e.r && e.id !== props.selected) g[e.risk].push(e);
    return g;
  }, [props.events, props.selected]);
  return <>{LEVELS.map((l) => byRisk[l].length > 0 && (
    <Marks key={l} level={l} events={byRisk[l]} pickable={props.pickable} />
  ))}</>;
}

function Marks(props: { level: RiskLevel; events: EventRow[]; pickable: boolean }) {
  const { gl } = useThree();
  const geo = useMemo(() => {
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(
      new Float32Array(props.events.flatMap((e) => e.r!.map((x) => x * KM))), 3));
    return g;
  }, [props.events]);
  useEffect(() => () => geo.dispose(), [geo]);
  const ref = useRef<THREE.Points>(null);
  const hit = (e: ThreeEvent<MouseEvent | PointerEvent>) =>
    e.object === ref.current && e.index !== undefined ? props.events[e.index] : null;
  const pick = props.pickable ? {
    onClick: (e: ThreeEvent<MouseEvent>) => {
      const ev = hit(e);
      if (!ev || e.delta > 4) return;
      e.stopPropagation();
      select({ kind: "event", id: ev.id });
    },
    onPointerOver: () => { gl.domElement.style.cursor = "pointer"; },
    onPointerOut: () => { gl.domElement.style.cursor = ""; },
  } : { raycast: () => null };
  return (
    <points ref={ref} geometry={geo} frustumCulled={false} renderOrder={4} userData={{ marker: true }} {...pick}>
      <pointsMaterial size={SIZE[props.level]} sizeAttenuation={false} color={RISK_COLOR[props.level]}
        map={dotTexture()} alphaTest={0.3} transparent opacity={0.9} depthWrite={false} />
    </points>
  );
}

const LINK_S = 240;
const MAX_LINKS = 24;

/** Pairs that are passing each other right now, joined by a line: the list's
 * events as they happen while the clock runs. */
export function LiveLinks(props: { events: EventRow[] }) {
  const write = useCallback((out: Float32Array) => {
    let n = 0;
    for (const e of props.events) {
      if (Math.abs(e.tca - clock.t) > LINK_S * 1000) continue;
      const a = satOf(e.asset), b = satOf(e.object);
      const p = a && stateAt(a, clock.t), q = b && stateAt(b, clock.t);
      if (!p || !q) continue;
      for (let k = 0; k < 3; k++) { out[6 * n + k] = p.r[k] * KM; out[6 * n + 3 + k] = q.r[k] * KM; }
      if (++n === MAX_LINKS) break;
    }
    return n * 2;
  }, [props.events]);
  return <LiveSegments max={MAX_LINKS} color="#fbb360" write={write} />;
}

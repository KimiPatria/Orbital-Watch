import { Line } from "@react-three/drei";
import { useCallback, useMemo } from "react";
import { KM, R_EARTH } from "../../components/orbitScene";
import { clock, useClock } from "../clock";
import { gmst, orbitPath, stateAt, type Vec3 } from "../orbit";
import { satOf, select, useGlobe } from "../store";
import { Dot, LiveSegments, OrbitLine } from "./bits";
import { useTracked } from "./tracker";

const COLOR = "#ffffff";
const NEIGHBOUR = "#7ae1d8";

/** A picked catalogue object: its orbit, the point below it, and (after a PI-GAT
 * evaluation) the shell neighbours the graph model read it together with. */
export function SelectedObject(props: { norad: number }) {
  const sat = satOf(props.norad);
  const kin = useTracked("selected", sat);
  const neighbours = useGlobe((s) => s.neighbours);
  const ids = neighbours?.norad === props.norad ? neighbours.ids : [];
  const sats = useMemo(() => ids.map(satOf).filter((s) => s !== null), [neighbours, props.norad]);

  const nadir = useCallback((out: Float32Array) => {
    const p = kin.current.p;
    const k = R_EARTH / p.length();
    out.set([p.x, p.y, p.z, p.x * k, p.y * k, p.z * k]);
    return 2;
  }, [kin]);
  const links = useCallback((out: Float32Array) => {
    const p = kin.current.p;
    let n = 0;
    for (const s of sats) {
      const q = stateAt(s, clock.t);
      if (q) out.set([p.x, p.y, p.z, q.r[0] * KM, q.r[1] * KM, q.r[2] * KM], 6 * n++);
    }
    return 2 * n;
  }, [kin, sats]);

  if (!sat) return null;
  return (
    <>
      <OrbitLine sat={sat} color={COLOR} width={1.8} opacity={0.8} />
      <Dot kin={kin} size={20} color={COLOR} ring />
      <Dot kin={kin} size={7} color={COLOR} />
      <LiveSegments max={1} color={COLOR} opacity={0.4} write={nadir} />
      {sats.length > 0 && <LiveSegments max={sats.length} color={NEIGHBOUR} opacity={0.5} through write={links} />}
      {ids.map((id) => <Neighbour key={id} norad={id} />)}
    </>
  );
}

function Neighbour(props: { norad: number }) {
  const sat = satOf(props.norad);
  const kin = useTracked(`nb:${props.norad}`, sat);
  return sat && (
    <Dot kin={kin} size={8} color={NEIGHBOUR}
      onClick={(e) => { e.stopPropagation(); select({ kind: "object", norad: props.norad }); }} />
  );
}

/** One revolution of ground track, Earth-fixed: mount inside the turning Earth. */
export function GroundTrack(props: { norad: number }) {
  const sat = satOf(props.norad);
  const bucket = useClock(sat ? (sat.periodMin * 60_000) / 4 : 60_000);
  const pts = useMemo(() => {
    if (!sat) return [];
    const span = sat.periodMin * 60_000, n = 180;
    return orbitPath(sat, bucket, n).map((r, i): Vec3 => {
      const g = -gmst(bucket - span / 2 + (span * i) / n);
      const k = (R_EARTH * 1.004) / Math.hypot(...r);
      return [
        (r[0] * Math.cos(g) - r[1] * Math.sin(g)) * k,
        (r[0] * Math.sin(g) + r[1] * Math.cos(g)) * k, r[2] * k];
    });
  }, [sat, bucket]);
  if (pts.length < 2) return null;
  return <Line points={pts} color={COLOR} lineWidth={1} transparent opacity={0.35} raycast={() => null} />;
}

import { useEffect, useState } from "react";
import { api, type TrackUncertainty } from "../../api";
import { UncertaintyEllipsoid } from "../../components/uncertaintyScene";
import { clock, useClock } from "../clock";
import { satOf, select, useGlobe } from "../store";
import { ASSET_COLOR } from "../ui";
import { Dot, OrbitLine } from "./bits";
import { useTracked } from "./tracker";

/** The watched assets on their orbits. `except` is drawn by the encounter layer
 * instead, from the TLE it was screened with. */
export function Watchlist(props: { except: number | null }) {
  const watchlist = useGlobe((s) => s.watchlist);
  const layers = useGlobe((s) => s.layers);
  const unc = useUncertainty(layers.ellipsoids > 0);
  return (
    <>
      {watchlist.filter((a) => a.norad_id !== props.except).map((a) => (
        <Asset key={a.norad_id} norad={a.norad_id} orbit={layers.orbits}
          exaggerate={layers.ellipsoids} u={unc?.[a.norad_id]} />
      ))}
    </>
  );
}

function Asset(props: { norad: number; orbit: boolean; exaggerate: number; u?: TrackUncertainty }) {
  const selected = useGlobe((s) => s.selection?.kind === "object" && s.selection.norad === props.norad);
  const sat = satOf(props.norad);
  const kin = useTracked(String(props.norad), sat);
  if (!sat) return null;
  const { u, exaggerate } = props;
  return (
    <>
      {(props.orbit || selected) && (
        <OrbitLine sat={sat} color={ASSET_COLOR} width={selected ? 2.2 : 1} opacity={selected ? 0.95 : 0.4} />
      )}
      <Dot kin={kin} size={17} color={ASSET_COLOR} ring
        onClick={(e) => { e.stopPropagation(); select({ kind: "object", norad: props.norad }); }} />
      <Dot kin={kin} size={7} color="#d6e6ff" />
      {exaggerate > 0 && u?.axes_rsw && !u.extrapolated && (
        <UncertaintyEllipsoid axes={u.axes_rsw} kin={kin} k={1} color={ASSET_COLOR}
          exaggerate={exaggerate} opacity={0.22} />
      )}
    </>
  );
}

/** The served model's covariance per asset, re-asked as the scene clock moves. */
function useUncertainty(on: boolean) {
  const hour = useClock(3 * 3_600_000);
  const watchlist = useGlobe((s) => s.watchlist);
  const [data, setData] = useState<Record<string, TrackUncertainty> | null>(null);
  useEffect(() => {
    if (!on || !watchlist.length) return;
    let alive = true;
    api.globeUncertainty(watchlist.map((w) => w.norad_id), new Date(clock.t).toISOString())
      .then((d) => alive && setData(d.objects)).catch(() => {});
    return () => { alive = false; };
  }, [on, hour, watchlist]);
  return on ? data : null;
}

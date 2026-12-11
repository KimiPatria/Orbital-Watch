import { Button, HTMLSelect, Popover, SegmentedControl, Slider, Spinner, Switch, Tag } from "@blueprintjs/core";
import { Stars } from "@react-three/drei";
import { Canvas } from "@react-three/fiber";
import { useMemo, useRef, useState } from "react";
import { clock, useClock } from "./clock";
import { StageGuide } from "./Guide";
import { DAY_MS, stateAt, subPoint } from "./orbit";
import { CameraRig } from "./scene/CameraRig";
import { AGE_MAX_D, CatalogCloud, RAMP, SIGMA_RANGE, TYPE_COLOR } from "./scene/CatalogCloud";
import { Earth } from "./scene/Earth";
import { EncounterLayer, HBR_COLOR, PLANE_COLOR } from "./scene/EncounterLayer";
import { EventMarkers, LiveLinks } from "./scene/Events";
import { LabelDriver, LabelSpans, type LabelItem } from "./scene/Labels";
import { GroundTrack, SelectedObject } from "./scene/SelectedObject";
import { Tracker } from "./scene/tracker";
import { Watchlist } from "./scene/Watchlist";
import {
  getState, nameOf, satOf, select, setLayers, setView, useGlobe, type ColorBy, type EventRow, type Layers, type ViewMode,
} from "./store";
import { ASSET_COLOR, OBJECT_COLOR, RISK_COLOR, f } from "./ui";

/** TLEs propagated further than this from their epoch say nothing about where
 * anything was, so the catalogue is not drawn there (a 2009 replay, say). */
const CATALOG_REACH_MS = 45 * DAY_MS;

export function GlobeStage(props: { events: EventRow[] }) {
  const catalog = useGlobe((s) => s.catalog);
  const layers = useGlobe((s) => s.layers);
  const selection = useGlobe((s) => s.selection);
  const enc = useGlobe((s) => s.encounter);
  const view = useGlobe((s) => s.view);
  const neighbours = useGlobe((s) => s.neighbours);
  const watchlist = useGlobe((s) => s.watchlist);
  const day = useClock(DAY_MS);
  const labelLayer = useRef<HTMLDivElement>(null);
  const [cursor, setCursor] = useState({ x: 0, y: 0 });

  const near = !!catalog && Math.abs(day - catalog.epochMaxMs) < CATALOG_REACH_MS;
  const close = view !== "globe" && !!enc;
  const object = selection?.kind === "object" ? selection.norad : null;
  const watched = object !== null && watchlist.some((w) => w.norad_id === object);

  const labels = useMemo(() => {
    const out: LabelItem[] = [];
    if (layers.labels && near && !close) {
      for (const w of watchlist) {
        if (w.norad_id !== enc?.pair.asset.norad_id) {
          out.push({ key: String(w.norad_id), text: w.name ?? w.label ?? String(w.norad_id), cls: w.norad_id === object ? "sel" : undefined });
        }
      }
    }
    if (enc) {
      out.push({ key: "enc:a", text: enc.pair.asset.name, cls: "sel" });
      out.push({ key: "enc:b", text: enc.pair.object.name, cls: "obj" });
    } else if (object !== null && !watched) {
      out.push({ key: "selected", text: nameOf(object), cls: "sel" });
    }
    if (neighbours?.norad === object) {
      for (const id of neighbours.ids) out.push({ key: `nb:${id}`, text: nameOf(id), cls: "nb" });
    }
    return out;
  }, [layers.labels, near, close, watchlist, enc, object, watched, neighbours]);

  return (
    <div className="oc-stage" onPointerMove={(e) => {
      if (getState().hover === null) return;
      const b = e.currentTarget.getBoundingClientRect();
      setCursor({ x: e.clientX - b.left, y: e.clientY - b.top });
    }}>
      <Canvas
        camera={{ position: [10, -15, 6.5], fov: 45, up: [0, 0, 1], near: 1e-5, far: 800 }}
        gl={{ logarithmicDepthBuffer: true, antialias: true }}
        dpr={[1, 2]}
        onPointerMissed={(e) => { if (e.type === "click" && !close) select(null); }}
      >
        <color attach="background" args={["#07090c"]} />
        <Tracker />
        <Stars radius={300} depth={60} count={1800} factor={4} fade speed={0} />
        <Earth>{object !== null && near && <GroundTrack norad={object} />}</Earth>
        {catalog && near && layers.catalog && <CatalogCloud pickable={!close} />}
        {near && !close && <Watchlist except={enc?.pair.asset.norad_id ?? null} />}
        {near && layers.events && !close && (
          <EventMarkers events={props.events} pickable={!close}
            selected={selection?.kind === "event" ? selection.id : null} />
        )}
        {near && layers.links && !close && <LiveLinks events={props.events} />}
        {object !== null && near && satOf(object) && <SelectedObject key={object} norad={object} />}
        {enc && <EncounterLayer enc={enc} close={close} />}
        <CameraRig />
        <LabelDriver layer={labelLayer} />
      </Canvas>
      <LabelSpans items={labels} layer={labelLayer} />

      <div className="oc-float tl"><LayerMenu layers={layers} /></div>
      <div className="oc-float tr">{enc && <ViewSwitch view={view} />}</div>
      <div className="oc-float bl"><Legend close={close} near={near} /></div>
      {!near && catalog && (
        <div className="oc-float br"><div className="glass">
          Catalogue hidden: its TLEs do not reach {f.utc(day).slice(0, 10)}
        </div></div>
      )}
      <HoverCard at={cursor} />
      <StageGuide />
      {!catalog && <div className="oc-float" style={{ left: "50%", top: "50%", transform: "translate(-50%,-50%)" }}>
        <div className="glass" style={{ display: "flex", gap: 8, alignItems: "center" }}>
          <Spinner size={16} /> loading catalogue
        </div>
      </div>}
    </div>
  );
}

function HoverCard(props: { at: { x: number; y: number } }) {
  const norad = useGlobe((s) => s.hover);
  const catalog = useGlobe((s) => s.catalog);
  if (norad === null || !catalog) return null;
  const i = catalog.index.get(norad);
  const sat = satOf(norad), s = sat && stateAt(sat, clock.t);
  if (i === undefined) return null;
  return (
    <div className="oc-tooltip" style={{ left: props.at.x + 14, top: props.at.y + 10 }}>
      {catalog.name[i]}
      <small>
        {norad} · {catalog.type[i]}{catalog.country[i] && ` · ${catalog.country[i]}`}
        {s && ` · ${f.num(subPoint(s.r, clock.t).altKm)} km up`}
      </small>
    </div>
  );
}

const VIEWS: { value: ViewMode; label: string }[] = [
  { value: "globe", label: "Globe" }, { value: "approach", label: "Approach" },
  { value: "plane", label: "Encounter plane" }, { value: "above", label: "From above" },
];

function ViewSwitch(props: { view: ViewMode }) {
  const uq = useGlobe((s) => !!s.encounter?.uq);
  return (
    <SegmentedControl size="small" value={props.view} onValueChange={(v) => setView(v as ViewMode)}
      options={VIEWS.map((v) => ({ ...v, disabled: v.value === "plane" && !uq }))} />
  );
}

function LayerMenu(props: { layers: Layers }) {
  const l = props.layers;
  const toggle = (k: "catalog" | "orbits" | "labels" | "events" | "links", label: string) => (
    <Switch checked={l[k]} label={label} style={{ marginBottom: 4 }}
      onChange={(e) => setLayers({ [k]: e.currentTarget.checked })} />
  );
  return (
    <Popover placement="bottom-start" content={
      <div style={{ padding: 12, width: 250, fontSize: 12 }}>
        {toggle("catalog", "All catalogued objects")}
        {toggle("orbits", "Watchlist orbits")}
        {toggle("labels", "Names")}
        {toggle("events", "Conjunctions at closest approach")}
        {toggle("links", "Passes happening now")}
        <div style={{ margin: "10px 0 4px" }}>Colour objects by</div>
        <HTMLSelect fill value={l.colorBy} onChange={(e) => setLayers({ colorBy: e.currentTarget.value as ColorBy })}
          options={[
            { value: "type", label: "Object type" },
            { value: "sigma", label: "Position uncertainty (along-track)" },
            { value: "age", label: "TLE age" },
          ]} />
        <div style={{ margin: "12px 0 4px" }}>Watchlist uncertainty ellipsoids</div>
        <div style={{ padding: "0 12px" }}>
          <Slider min={0} max={3} stepSize={1} value={[0, 1, 20, 100].indexOf(l.ellipsoids)}
            onChange={(i) => setLayers({ ellipsoids: [0, 1, 20, 100][i] })}
            labelRenderer={(i) => ["off", "true", "×20", "×100"][i]} />
        </div>
      </div>
    }>
      <Button icon="layers" size="small" text="Layers" />
    </Popover>
  );
}

function Legend(props: { close: boolean; near: boolean }) {
  const colorBy = useGlobe((s) => s.layers.colorBy);
  const on = useGlobe((s) => s.layers.catalog);
  const exaggerate = useGlobe((s) => s.layers.ellipsoids);
  if (props.close) {
    return (
      <div className="glass oc-legend">
        <div><i style={{ background: ASSET_COLOR }} />asset</div>
        <div><i style={{ background: OBJECT_COLOR }} />secondary</div>
        <div><i className="line" style={{ background: PLANE_COLOR }} />combined 1/2/3σ in the encounter plane</div>
        <div><i className="line" style={{ background: HBR_COLOR }} />hard-body circle and miss</div>
      </div>
    );
  }
  if (!props.near || !on) return null;
  return (
    <div className="glass oc-legend">
      {colorBy === "type" ? (
        [["PAY", "payload"], ["R/B", "rocket body"], ["DEB", "debris"]].map(([k, label]) => (
          <div key={k}><i style={{ background: TYPE_COLOR[k] }} />{label}</div>
        ))
      ) : (
        <>
          <div>{colorBy === "sigma" ? "along-track 1σ (v2 model)" : "TLE age"}</div>
          <div>
            {colorBy === "sigma" ? `${SIGMA_RANGE[0]} km` : "0 d"}
            <i className="ramp" style={{ background: `linear-gradient(90deg, ${RAMP[0]}, ${RAMP[1]})` }} />
            {colorBy === "sigma" ? `${SIGMA_RANGE[1]} km` : `${AGE_MAX_D} d`}
          </div>
        </>
      )}
      <div><i style={{ background: RISK_COLOR.ALERT }} />alert at closest approach</div>
      <div><i style={{ background: RISK_COLOR.WATCH }} />watch at closest approach</div>
      {exaggerate > 1 && <div><Tag minimal intent="warning">ellipsoids drawn ×{exaggerate}</Tag></div>}
    </div>
  );
}

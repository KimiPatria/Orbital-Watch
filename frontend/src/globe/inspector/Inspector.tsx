import { Button, Spinner, Tab, Tabs, Tag } from "@blueprintjs/core";
import type { ReactNode } from "react";
import { clock } from "../clock";
import { nameOf, select, setLayout, setState, setView, useGlobe, type EventTab } from "../store";
import { isNotExported } from "../../api";
import { Figures, Note, RiskTag, Term, f } from "../ui";
import { AvoidanceTab } from "./AvoidanceTab";
import { BriefingTab } from "./BriefingTab";
import { EventOverview } from "./EventOverview";
import { ObjectInspector } from "./ObjectInspector";
import { ReplayInspector } from "./ReplayInspector";
import { SituationInspector } from "./SituationInspector";
import { SyntheticInspector } from "./SyntheticInspector";
import { UncertaintyTab } from "./UncertaintyTab";
import { EventVerdict } from "./VerdictLine";

/** Everything about what is selected; the situation when nothing is. */
export function Inspector() {
  const open = useGlobe((s) => s.inspectorOpen);
  return open ? <InspectorBody /> : (
    <aside className="oc-right collapsed" aria-label="inspector (collapsed)">
      <Button variant="minimal" icon="chevron-left" aria-label="show the inspector" title="Show the inspector ( ] )"
        onClick={() => setLayout({ inspectorOpen: true })} />
    </aside>
  );
}

function InspectorBody() {
  const sel = useGlobe((s) => s.selection);
  const error = useGlobe((s) => s.encounterError);
  const scenarios = useGlobe((s) => s.scenarios);
  if (!sel) return <Frame title="Situation" body={<SituationInspector />} />;
  if (sel.kind === "event") return <EventInspector id={sel.id} />;
  if (sel.kind === "object") {
    return <Frame title={nameOf(sel.norad)} sub={`NORAD ${sel.norad}`} close body={<ObjectInspector key={sel.norad} />} />;
  }
  const warn = error && <div style={{ padding: "0 12px" }}><Note warn>{error}</Note></div>;
  if (sel.kind === "replay") {
    const sc = scenarios.find((s) => s.id === sel.id);
    return <Frame title={sc?.title ?? sel.id} close
      tag={<Tag minimal intent="warning">{!sc || sc.outcome === "collision" ? "Historical replay" : "Case study"}</Tag>}
      body={<>{warn}<ReplayInspector /></>} />;
  }
  return <Frame title="Synthetic encounter" close
    tag={<Tag minimal intent="warning">Constructed, not a real event</Tag>} body={<>{warn}<SyntheticInspector /></>} />;
}

function Frame(props: { title: string; sub?: ReactNode; tag?: ReactNode; close?: boolean; head?: ReactNode; tabs?: boolean; body: ReactNode }) {
  return (
    <aside className="oc-right" aria-label="inspector">
      <header>
        <div className="oc-title">
          <div>
            <h1>{props.title}</h1>
            {props.sub && <p>{props.sub}</p>}
            {props.tag && <div style={{ marginTop: 4 }}>{props.tag}</div>}
          </div>
          <Button size="small" variant="minimal" icon="chevron-right" aria-label="hide the inspector" title="Hide the inspector ( ] )"
            onClick={() => setLayout({ inspectorOpen: false })} />
          {props.close && <Button size="small" variant="minimal" icon="cross" aria-label="clear selection" onClick={() => select(null)} />}
        </div>
        {props.head}
      </header>
      {props.tabs ? props.body : <div className="oc-scroll">{props.body}</div>}
    </aside>
  );
}

function EventInspector(props: { id: number }) {
  const row = useGlobe((s) => s.eventById.get(props.id));
  const detail = useGlobe((s) => s.detail);
  const enc = useGlobe((s) => s.encounter);
  const error = useGlobe((s) => s.encounterError);
  const view = useGlobe((s) => s.view);
  const tab = useGlobe((s) => s.eventTab);
  const setTab = (t: EventTab) => setState({ eventTab: t });
  const pc = row?.pc ?? detail?.pc ?? null;
  const missKm = row?.missKm ?? detail?.miss_km ?? null;
  if (missKm === null) {
    return <Frame title={`Event ${props.id}`} close body={
      <div style={{ padding: 12 }}>{error ? <Note warn>{error}</Note> : <Spinner size={18} />}</div>} />;
  }
  const tca = row?.tca ?? Date.parse(detail!.tca);
  return (
    <Frame close tabs title={`${row?.assetName ?? detail?.asset_norad} / ${row?.objectName ?? detail?.object_norad}`}
      sub={<><Term k="tca">TCA</Term> {f.utc(tca, true)} · event {props.id}</>}
      head={<>
        <div className="oc-row">
          <RiskTag pc={pc} missKm={missKm} />
          <span style={{ flex: 1 }} />
          {view === "globe"
            ? <Button size="small" intent="primary" icon="zoom-in" text="Go to encounter" disabled={!enc} onClick={() => setView("approach")} />
            : <Button size="small" icon="globe" text="Back to globe" onClick={() => setView("globe")} />}
          <Button size="small" icon="time" aria-label="set the clock to closest approach" onClick={() => clock.set(enc?.tca ?? tca)} />
        </div>
        <EventVerdict id={props.id} />
        <Figures items={[
          { label: "Pc", term: "pc", value: f.pc(pc), tone: (pc ?? 0) >= 1e-4 ? "danger" : (pc ?? 0) >= 1e-6 ? "warning" : undefined },
          { label: "Miss", term: "miss", value: f.dist(missKm), tone: missKm <= 1 ? "danger" : missKm <= 5 ? "warning" : undefined },
          { label: "Closing speed", term: "speed", value: `${(row?.speedKms ?? detail!.rel_speed_kms).toFixed(1)} km/s` },
        ]} />
        {error && <Note warn={!isNotExported(error)}>{isNotExported(error) ? "Full detail for this pass is not in the published snapshot, which carries it only for watch-level events." : error}</Note>}
      </>}
      body={<>
        <Tabs id="event" selectedTabId={tab} onChange={(t) => setTab(t as EventTab)}>
          <Tab id="overview" title="Overview" />
          <Tab id="uncertainty" title="Uncertainty" />
          <Tab id="avoidance" title="Avoidance" />
          <Tab id="briefing" title="Briefing" />
        </Tabs>
        <div className="oc-scroll" key={`${props.id}-${tab}`}>
          {tab === "overview" && <EventOverview />}
          {tab === "uncertainty" && <UncertaintyTab />}
          {tab === "avoidance" && <AvoidanceTab />}
          {tab === "briefing" && <BriefingTab />}
        </div>
      </>} />
  );
}

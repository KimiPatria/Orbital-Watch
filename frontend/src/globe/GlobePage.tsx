import { Button, NonIdealState, Tooltip, useHotkeys } from "@blueprintjs/core";
import type { IconName } from "@blueprintjs/icons";
import { useEffect, useMemo, useRef } from "react";
import { useSearchParams } from "react-router-dom";
import { STATIC } from "../api";
import { usePipelineStatus } from "../ws";
import { clock } from "./clock";
import "./console.css";
import { Dock } from "./dock/Dock";
import { GlobeStage } from "./GlobeStage";
import { Inspector } from "./inspector/Inspector";
import { DEFAULT_SYNTHETIC } from "./inspector/SyntheticInspector";
import { AssetsPanel } from "./panels/AssetsPanel";
import { BriefingsPanel } from "./panels/BriefingsPanel";
import { EventsPanel } from "./panels/EventsPanel";
import { ManeuversPanel } from "./panels/ManeuversPanel";
import { PlansPanel } from "./panels/PlansPanel";
import { ScenariosPanel } from "./panels/ScenariosPanel";
import {
  filterEvents, getState, loadAll, play, select, selectionToQuery, setLayout, setState, setView, useGlobe, useNow,
  type EventTab, type PanelId, type Selection,
} from "./store";
import { startTour, TOURS } from "./tour";

const RAIL: { id: PanelId; icon: IconName; label: string }[] = [
  { id: "events", icon: "intersection", label: "Conjunctions" },
  { id: "assets", icon: "satellite", label: "Watchlist" },
  { id: "plans", icon: "route", label: "Drag plans" },
  { id: "maneuvers", icon: "flash", label: "Detected manoeuvres" },
  { id: "briefings", icon: "document", label: "Briefings" },
  { id: "scenarios", icon: "history", label: "Replays and synthetic encounters" },
];

/** The console: list, globe, timeline and inspector, all on one selection. */
export function GlobePage() {
  const error = useGlobe((s) => s.loadError);
  const loaded = useGlobe((s) => !!s.catalog);
  const all = useGlobe((s) => s.events);
  const filters = useGlobe((s) => s.filters);
  const panel = useGlobe((s) => s.panel);
  const live = usePipelineStatus();
  // the look-ahead window moves with the clock; a minute of it is fine enough
  const minute = useNow(60_000);
  const bucket = filters.windowH === null ? 0 : minute;
  const events = useMemo(() => filterEvents(all, filters, bucket), [all, filters, bucket]);

  useEffect(() => { void loadAll(); }, []);
  const idleAt = live?.stage === "idle" ? live.at : null;
  useEffect(() => { if (idleAt) void loadAll(); }, [idleAt]);
  useSelectionInUrl(loaded);

  useHotkeys(useMemo(() => [
    { combo: "space", global: true, label: "Play or pause the clock", onKeyDown: playPause },
    { combo: "esc", global: true, label: "Back to the globe, then clear the selection", onKeyDown: back },
    { combo: "[", global: true, label: "Show or hide the list panel",
      onKeyDown: () => setLayout({ panel: getState().panel ? null : "events" }) },
    { combo: "]", global: true, label: "Show or hide the inspector",
      onKeyDown: () => setLayout({ inspectorOpen: !getState().inspectorOpen }) },
    { combo: "\\", global: true, label: "Show or hide the charts",
      onKeyDown: () => setLayout({ dockOpen: !getState().dockOpen }) },
  ], []));

  if (error && !loaded && STATIC) {
    return <NonIdealState icon="offline" title="The data snapshot did not load"
      description={<>The published data could not be read. ({error})</>}
      action={<Button text="Try again" icon="refresh" onClick={() => void loadAll()} />} />;
  }
  if (error && !loaded) {
    return <NonIdealState icon="offline" title="The API is not answering"
      description={<>Start it in <code>backend/</code> with <code>uvicorn app.main:app --port 8010</code>. ({error})</>}
      action={<Button text="Try again" icon="refresh" onClick={() => void loadAll()} />} />;
  }

  return (
    <div className="oc">
      <div className="oc-left">
        <nav className="oc-rail" aria-label="lists">
          {RAIL.map((r) => (
            <Tooltip key={r.id} content={r.label} placement="right">
              <Button variant="minimal" icon={r.icon} aria-label={r.label} active={panel === r.id}
                onClick={() => setLayout({ panel: panel === r.id ? null : r.id })} />
            </Tooltip>
          ))}
        </nav>
        {panel && (
          <section className="oc-panel" aria-label={RAIL.find((r) => r.id === panel)?.label}>
            {panel === "events" && <EventsPanel events={events} />}
            {panel === "assets" && <AssetsPanel />}
            {panel === "plans" && <PlansPanel />}
            {panel === "maneuvers" && <ManeuversPanel />}
            {panel === "briefings" && <BriefingsPanel />}
            {panel === "scenarios" && <ScenariosPanel />}
          </section>
        )}
      </div>
      <GlobeStage events={events} />
      <Dock events={events} />
      <Inspector />
    </div>
  );
}

function playPause(e: KeyboardEvent) {
  // a focused control owns its own space bar
  if ((e.target as Element).closest("button, a, input, select, textarea, [role=tab], [role=radio], [role=slider], [tabindex='0']")) return;
  e.preventDefault();
  play(clock.rate ? 0 : getState().view === "globe" ? 60 : 5);
}

function back() {
  if (getState().view !== "globe") setView("globe");
  else select(null);
}

/** Selection <-> address bar: any selection can be linked to, and the browser's
 * Back button steps through them. */
function useSelectionInUrl(loaded: boolean) {
  const selection = useGlobe((s) => s.selection);
  const [params, setParams] = useSearchParams();
  const first = useRef(true);

  // address bar -> selection, unless it already says so
  useEffect(() => {
    if (!loaded) return;
    const tour = params.get("tour");
    if (tour && TOURS[tour]) {
      // the tour writes its own selections into the address bar as it goes
      first.current = false;
      startTour(tour);
      return;
    }
    const panel = params.get("panel");
    if (first.current && RAIL.some((r) => r.id === panel)) setState({ panel: panel as PanelId });
    const tab = params.get("tab");
    if (tab && TABS.includes(tab as EventTab)) setState({ eventTab: tab as EventTab });
    const asked = fromParams(params), now = getState().selection;
    // returning to a bare "/" from another page keeps what was open here
    if (selectionToQuery(asked) !== selectionToQuery(now) && (asked || !first.current)) select(asked);
    first.current = false;
  }, [loaded, params]);

  // selection -> address bar
  useEffect(() => {
    if (first.current) return;
    const q = selectionToQuery(selection);
    if (q !== selectionToQuery(fromParams(new URLSearchParams(window.location.search)))) setParams(q);
  }, [selection, setParams]);
}

const TABS: EventTab[] = ["overview", "uncertainty", "avoidance", "briefing"];

function fromParams(p: URLSearchParams): Selection | null {
  const event = Number(p.get("event")), object = Number(p.get("object")), replay = p.get("replay");
  return event ? { kind: "event", id: event }
    : object ? { kind: "object", norad: object }
    : replay ? { kind: "replay", id: replay }
    : p.get("synthetic") && !STATIC ? { kind: "synthetic", params: DEFAULT_SYNTHETIC } : null;
}

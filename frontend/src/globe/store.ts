/** Shared state of the globe console: the data every panel reads, and what is
 * selected. One module-level store with selector subscriptions, so the 3D scene,
 * the timeline and the panels stay linked without prop-drilling or re-rendering
 * each other.
 *
 * Rule of the console: selecting something anywhere selects it everywhere. */
import { useSyncExternalStore } from "react";
import {
  api, riskBand,
  type Anomaly, type BriefingSummary, type CampaignForConjunction, type CampaignSummary,
  type ConjunctionDetail, type EncounterPair, type EncounterUncertainty, type GlobeCatalog,
  type GlobeEvents, type ReplayScenario, type SpaceWeather, type Status, type SteerableAsset,
  type SyntheticEncounter, type SyntheticParams, type WatchlistAsset,
} from "../api";
import { clock, useClock, useClockRate } from "./clock";
import { DAY_MS, makeSat, refineTca, type Sat } from "./orbit";

/* ---------------------------------------------------------------- types -- */

export type RiskLevel = "ALERT" | "WATCH" | "LOW";

export interface EventRow {
  id: number;
  asset: number;
  object: number;
  /** UTC ms. */
  tca: number;
  missKm: number;
  speedKms: number;
  pc: number | null;
  pcLo: number | null;
  pcHi: number | null;
  assetName: string;
  objectName: string;
  objectType: string;
  /** Asset position at TCA as screened, TEME km. */
  r: [number, number, number] | null;
  superseded: boolean;
  cleared: boolean;
  /** Superseded or cleared: on record, but not a pass to act on. */
  retired: boolean;
  screenings: number;
  risk: RiskLevel;
}

/** The catalogue with lazily built propagators. `i` is the column index. */
export interface Catalog extends GlobeCatalog {
  index: Map<number, number>;
  epochMaxMs: number;
}

export type Selection =
  | { kind: "event"; id: number }
  | { kind: "object"; norad: number }
  | { kind: "replay"; id: string; asOf?: string }
  | { kind: "synthetic"; params: SyntheticParams };

/** The pair the scene and the inspector are looking at, whatever its source. */
export interface Encounter {
  source: "screening" | "replay" | "synthetic";
  /** Conjunction id for `screening`. */
  id: number | null;
  pair: EncounterPair;
  satA: Sat;
  satB: Sat;
  /** Closest approach re-propagated from `pair`, UTC ms, sub-ms precise. */
  tca: number;
  missKm: number;
  speedKms: number;
  /** "screening" / "archive" / "constructed": the TLEs the event was made from.
   *  "current": the history lost them, so geometry can differ from the record. */
  tleSource: "screening" | "current" | "archive" | "constructed";
  uq: EncounterUncertainty | null;
  uqError: string | null;
  synthetic: SyntheticEncounter["synthetic"] | null;
}

export type PanelId = "events" | "assets" | "plans" | "briefings" | "maneuvers" | "scenarios";
export type DockTab = "timeline" | "approach" | "plan" | "leadup" | "weather";
/** Camera framings. `globe` looks at Earth; the rest look at the encounter. */
export type ViewMode = "globe" | "approach" | "plane" | "above";
export type ColorBy = "type" | "sigma" | "age";
export type EventTab = "overview" | "uncertainty" | "avoidance" | "briefing";
export interface TourState { id: string; step: number }

export interface Filters {
  assets: number | null;
  risk: "ALERT" | "WATCH" | "ALL";
  text: string;
  /** Look-ahead from the scene clock, hours; null = whole archive. */
  windowH: number | null;
}
export interface Layers {
  catalog: boolean;
  colorBy: ColorBy;
  orbits: boolean;
  labels: boolean;
  events: boolean;
  links: boolean;
  /** Ellipsoid exaggeration on the watchlist: 0 = off, 1 = true scale. */
  ellipsoids: number;
}
export interface UqView {
  model: "v2" | "pigat";
  k: 1 | 2 | 3;
  ellipsoids: boolean;
  band: boolean;
  plane: boolean;
  cloud: boolean;
  plan: boolean;
}

export interface GState {
  loadError: string | null;
  status: Status | null;
  catalog: Catalog | null;
  events: EventRow[];
  eventById: Map<number, EventRow>;
  /** Screened time spans, UTC ms: outside them, no events means nobody looked. */
  coverage: [number, number][];
  watchlist: WatchlistAsset[];
  vehicles: SteerableAsset[];
  campaigns: CampaignSummary[];
  briefings: BriefingSummary[];
  anomalies: Anomaly[];
  scenarios: ReplayScenario[];
  weather: SpaceWeather | null;

  panel: PanelId | null;
  dock: DockTab;
  view: ViewMode;
  filters: Filters;
  layers: Layers;
  uq: UqView;

  selection: Selection | null;
  /** Where the clock was before an encounter was opened (null: none is open).
   * Lists keep counting from here, so visiting an event does not empty them. */
  anchor: number | null;
  /** Stored record of the selected event (screening geometry, objects, briefing). */
  detail: ConjunctionDetail | null;
  encounter: Encounter | null;
  encounterError: string | null;
  /** Drag-avoidance answer for the selected event. */
  campaign: CampaignForConjunction | null;
  campaignError: string | null;
  /** PI-GAT graph neighbours to draw around an object. */
  neighbours: { norad: number; ids: number[] } | null;
  /** Catalogue object under the pointer on the globe. */
  hover: number | null;

  /** Inspector and dock body shown (false: collapsed to a strip). */
  inspectorOpen: boolean;
  dockOpen: boolean;
  /** Inspector tab for events; kept across events, so stepping compares like with like. */
  eventTab: EventTab;
  /** The guided walkthrough in progress, if any (globe/tour.ts). */
  tour: TourState | null;
}

/* ---------------------------------------------------------------- layout -- */

/** What the user chose to show, kept between visits. Absent on a first visit:
 * then the globe gets the screen and the rest opens as it is needed. */
const LAYOUT_KEY = "ocw.layout.v1";
interface StoredLayout { panel: PanelId | null; inspector: boolean; dock: boolean }
function storedLayout(): StoredLayout | null {
  try {
    const v = JSON.parse(localStorage.getItem(LAYOUT_KEY) ?? "null");
    return v && typeof v === "object" ? v : null;
  } catch { return null; }
}
const firstLayout: StoredLayout = storedLayout() ?? { panel: null, inspector: false, dock: false };
/** True until the visitor has changed the layout once. */
export const firstVisit = storedLayout() === null;

/** Show or hide a part of the console because the user asked: remembered. */
export function setLayout(patch: Partial<{ panel: PanelId | null; inspectorOpen: boolean; dockOpen: boolean }>) {
  setState(patch);
  try {
    localStorage.setItem(LAYOUT_KEY, JSON.stringify({
      panel: state.panel, inspector: state.inspectorOpen, dock: state.dockOpen,
    } satisfies StoredLayout));
  } catch { /* private mode: the layout just is not remembered */ }
}

const initial: GState = {
  loadError: null, status: null, catalog: null, events: [], eventById: new Map(), coverage: [],
  watchlist: [], vehicles: [], campaigns: [], briefings: [], anomalies: [], scenarios: [],
  weather: null,
  panel: firstLayout.panel, dock: "timeline", view: "globe",
  filters: { assets: null, risk: "WATCH", text: "", windowH: 24 },
  layers: { catalog: true, colorBy: "type", orbits: true, labels: true, events: true, links: true, ellipsoids: 0 },
  uq: { model: "v2", k: 1, ellipsoids: true, band: false, plane: true, cloud: false, plan: true },
  selection: null, anchor: null, detail: null, encounter: null, encounterError: null, campaign: null, campaignError: null,
  neighbours: null, hover: null,
  inspectorOpen: firstLayout.inspector, dockOpen: firstLayout.dock, eventTab: "overview", tour: null,
};

/* ---------------------------------------------------------------- store -- */

let state = initial;
const subs = new Set<() => void>();
export const getState = () => state;
export function setState(patch: Partial<GState>) {
  state = { ...state, ...patch };
  subs.forEach((f) => f());
}
const subscribe = (f: () => void) => { subs.add(f); return () => { subs.delete(f); }; };

/** Subscribe to a slice. The selector must return a stable reference (a field,
 * or a primitive), never a fresh object or array. */
export function useGlobe<T>(select: (s: GState) => T): T {
  return useSyncExternalStore(subscribe, () => select(state));
}

/** The time lists and look-ahead windows count from: the scene clock, or where
 * it was before the open encounter was visited. */
export function useNow(stepMs: number): number {
  const anchor = useGlobe((s) => s.anchor);
  const rate = useClockRate();
  // at most one refresh per real second: a simulated minute lasts 17 ms at 3600x
  const step = Math.max(stepMs, rate * 1000);
  const t = useClock(step);
  return anchor === null ? t : Math.floor(anchor / stepMs) * stepMs;
}

/** Move the scene clock because the user asked to: lists follow it from here on. */
export function goTo(t: number) {
  if (state.anchor !== null) setState({ anchor: null });
  clock.setLoop(null);
  clock.set(t);
}

/** Set the playback speed. On the globe, playing counts as moving the clock. */
export function play(rate: number) {
  if (rate && state.view === "globe" && state.anchor !== null) setState({ anchor: null });
  clock.setRate(rate);
}

/** The parts of [a, b] nobody screened. No events there says nothing about risk. */
export function unscreened(coverage: [number, number][], a: number, b: number): [number, number][] {
  const out: [number, number][] = [];
  let t = a;
  for (const [lo, hi] of coverage) {
    if (hi <= t) continue;
    if (lo >= b) break;
    if (lo > t) out.push([t, lo]);
    t = hi;
  }
  if (t < b) out.push([t, b]);
  return out;
}

/* ------------------------------------------------------------- catalogue -- */

const satCache = new Map<number, Sat | null>();

/** Propagator for a catalogue object, built on first use. */
export function satOf(norad: number): Sat | null {
  const cached = satCache.get(norad);
  if (cached !== undefined) return cached;
  const cat = state.catalog;
  const i = cat?.index.get(norad);
  if (!cat || i === undefined) return null;
  let sat: Sat | null = null;
  try { sat = makeSat(cat.line1[i], cat.line2[i]); } catch { /* not propagable */ }
  satCache.set(norad, sat);
  return sat;
}

export function nameOf(norad: number): string {
  const { catalog, watchlist } = state;
  const i = catalog?.index.get(norad);
  return (i !== undefined ? catalog!.name[i] : watchlist.find((w) => w.norad_id === norad)?.label)
    ?? `#${norad}`;
}

/* --------------------------------------------------------------- loading -- */

function toEvents(d: GlobeEvents): EventRow[] {
  return d.id.map((id, i) => ({
    id, asset: d.asset[i], object: d.object[i], tca: d.tca[i] * 1000,
    missKm: d.miss_km[i], speedKms: d.rel_speed_kms[i],
    pc: d.pc[i], pcLo: d.pc_lo[i], pcHi: d.pc_hi[i],
    assetName: d.asset_name[i] ?? `#${d.asset[i]}`,
    objectName: d.object_name[i] ?? `#${d.object[i]}`,
    objectType: d.object_type[i] ?? "UNK", r: d.r[i],
    superseded: d.superseded[i], cleared: d.cleared[i], retired: d.superseded[i] || d.cleared[i],
    screenings: d.screenings[i],
    risk: riskBand(d.pc[i], d.miss_km[i]).label as RiskLevel,
  }));
}

/** A catalogue older than this cannot describe "now": its TLEs are past the ages
 * the uncertainty models were fitted on, so the clock starts in the archive. */
export const MAX_LIVE_AGE_D = 12;

/** Where the clock belongs when nothing else says: now, or the catalogue's own
 * epoch when the archive is too old to propagate to now. */
export function homeTime(): number {
  const e = state.catalog?.epochMaxMs;
  return e && Date.now() - e > MAX_LIVE_AGE_D * DAY_MS ? e : Date.now();
}
export const isArchive = (s: GState) =>
  !!s.catalog && Date.now() - s.catalog.epochMaxMs > MAX_LIVE_AGE_D * DAY_MS;

let clockPlaced = false;

/** Loads (or reloads, after a pipeline run) everything the console shows.
 * Resolves when the globe has what it needs; the rest fills in as it lands. */
export function loadAll(): Promise<void> {
  if (loading) { again = true; return loading; }
  return (loading = load().finally(() => {
    loading = null;
    if (again) { again = false; void loadAll(); }
  }));
}
let loading: Promise<void> | null = null;
let again = false;

async function load(): Promise<void> {
  const soft = <K extends keyof GState>(key: K, p: Promise<GState[K]>) =>
    p.then((v) => setState({ [key]: v } as unknown as Partial<GState>)).catch(() => {});

  void soft("vehicles", api.vehicles().then((v) => v.assets));
  void soft("campaigns", api.campaigns());
  void soft("briefings", api.briefings());
  void soft("anomalies", api.anomalies());
  void soft("scenarios", api.replayScenarios());
  void soft("weather", api.spaceWeather());

  try {
    const [status, watchlist, cat, ev] = await Promise.all([
      api.status(), api.watchlist(), api.globeCatalog(), api.globeEvents(),
    ]);
    satCache.clear();
    const events = toEvents(ev);
    setState({
      loadError: null, status, watchlist, events,
      eventById: new Map(events.map((e) => [e.id, e])),
      coverage: ev.coverage.map(([a, b]) => [a * 1000, b * 1000]),
      catalog: {
        ...cat,
        index: new Map(cat.norad.map((n, i) => [n, i])),
        epochMaxMs: cat.epoch_max ? Date.parse(cat.epoch_max) : Date.now(),
      },
    });
    if (!clockPlaced) {
      clockPlaced = true;
      const served: UqView["model"] = status.models.uncertainty.model === "pigat" ? "pigat" : "v2";
      setState({ uq: { ...state.uq, model: served } });
      // something opened while loading already set the clock; lists go home instead
      if (state.anchor !== null) setState({ anchor: homeTime() });
      else clock.set(homeTime());
    } else {
      refreshSelected();
    }
  } catch (e) {
    setState({ loadError: e instanceof Error ? e.message : String(e) });
  }
}

/** A finished job may have written a plan, a briefing or new values for the open event. */
function refreshSelected() {
  if (state.selection?.kind !== "event") return;
  const mine = token;
  api.conjunction(state.selection.id).then((d) => mine === token && setState({ detail: d })).catch(() => {});
  reloadCampaign();
}

/* ------------------------------------------------------------- selection -- */

let token = 0;

const selectionCleared: Partial<GState> = {
  detail: null, encounter: null, encounterError: null, campaign: null, campaignError: null, neighbours: null,
};

/** Select anything, from anywhere. Events, replays and synthetic scenarios also
 * load their encounter, move the clock to its closest approach and pause. */
export function select(sel: Selection | null, opts: { keepView?: boolean } = {}) {
  const mine = ++token;
  clock.setLoop(null);
  const view: ViewMode = opts.keepView ? state.view : "globe";
  const visits = !!sel && sel.kind !== "object";
  const dock: DockTab = opts.keepView && visits && view !== "globe" ? state.dock
    : sel?.kind === "replay" ? "leadup" : state.dock === "weather" ? "weather" : "timeline";
  let anchor = visits ? state.anchor ?? clock.t : null;
  if (!visits && state.anchor !== null) clock.set(state.anchor);
  const row = sel?.kind === "event" ? state.eventById.get(sel.id) : undefined;
  // a pass outside the listed window takes the lists with it
  if (row && anchor !== null && state.filters.windowH !== null
    && (row.tca < anchor || row.tca > anchor + state.filters.windowH * 3_600_000)) anchor = null;
  setState({
    ...selectionCleared, selection: sel, anchor, view: sel && sel.kind !== "object" ? view : "globe", dock,
    ...(sel && { inspectorOpen: true }),
    // a replay's story is its lead-up chart
    ...(sel?.kind === "replay" && { dockOpen: true }),
  });
  if (!sel || sel.kind === "object") return;
  clock.setRate(0);

  const live = () => mine === token;
  const fail = (e: unknown) => {
    if (live()) setState({ encounterError: e instanceof Error ? e.message : String(e) });
  };
  const place = (e: Omit<Encounter, "satA" | "satB" | "tca" | "missKm" | "speedKms">, around: number) => {
    const satA = makeSat(...e.pair.asset.tle), satB = makeSat(...e.pair.object.tle);
    const at = refineTca(satA, satB, around);
    if (!at) throw new Error("these TLEs do not propagate to the encounter");
    setState({ encounter: { ...e, satA, satB, ...at } });
    if (state.view !== "globe") clock.setLoop([at.tca - APPROACH_HALF_MS, at.tca + APPROACH_HALF_MS]);
    clock.set(at.tca);
  };

  if (sel.kind === "event") {
    if (row) clock.set(row.tca);
    api.conjunction(sel.id).then((d) => live() && setState({ detail: d })).catch(fail);
    api.campaignFor(sel.id).then((c) => live() && setState({ campaign: c }))
      .catch((e) => live() && setState({ campaignError: String(e) }));
    api.encounter(sel.id).then((d) => {
      if (!live()) return;
      if (!d.pair) throw new Error("no TLEs for this encounter");
      place({
        source: "screening", id: sel.id, pair: d.pair, tleSource: d.tle_source ?? "current",
        uq: null, uqError: null, synthetic: null,
      }, Date.parse(d.tca));
      // separate and later: PI-GAT builds its catalogue graph on the first ask
      return api.encounterUncertainty(sel.id)
        .then((uq) => patchUq(live, uq, null))
        .catch((e) => patchUq(live, null, String(e)));
    }).catch(fail);
  } else if (sel.kind === "replay") {
    api.replayEncounter(sel.id, sel.asOf).then((d) => {
      if (!live()) return;
      place({
        source: "replay", id: null, pair: d.pair, tleSource: "archive",
        uq: d.uncertainty, uqError: null, synthetic: null,
      }, Date.parse(d.uncertainty.tca));
      pickModel(d.uncertainty);
    }).catch(fail);
  } else {
    api.syntheticEncounter(sel.params).then((d) => {
      if (!live()) return;
      const { asset, object } = d.synthetic;
      place({
        source: "synthetic", id: null, pair: { asset, object }, tleSource: "constructed",
        uq: d.uncertainty, uqError: null, synthetic: d.synthetic,
      }, Date.parse(d.tca));
      pickModel(d.uncertainty);
    }).catch(fail);
  }
}

function patchUq(live: () => boolean, uq: EncounterUncertainty | null, uqError: string | null) {
  if (!live() || !state.encounter) return;
  setState({ encounter: { ...state.encounter, uq, uqError } });
  if (uq) pickModel(uq);
}

/** Keep the chosen model unless it cannot answer for this encounter. */
function pickModel(uq: EncounterUncertainty) {
  if (!uq.models[state.uq.model].available) {
    const other = state.uq.model === "v2" ? "pigat" : "v2";
    if (uq.models[other].available) setState({ uq: { ...state.uq, model: other } });
  }
}

/** Reload the selected event's drag plan (after a re-plan finishes). */
export function reloadCampaign() {
  const sel = state.selection;
  if (sel?.kind !== "event") return;
  const mine = token;
  api.campaignFor(sel.id).then((c) => mine === token && setState({ campaign: c })).catch(() => {});
}

/** Change the camera framing. The close views also loop the clock around TCA. */
export function setView(view: ViewMode) {
  const enc = state.encounter;
  if (view !== "globe" && !enc) return;
  if (view === "globe") {
    clock.setLoop(null);
  } else if (enc) {
    clock.setLoop([enc.tca - APPROACH_HALF_MS, enc.tca + APPROACH_HALF_MS]);
    const away = Math.abs(clock.t - enc.tca) > APPROACH_HALF_MS;
    if (away || view !== "approach") clock.set(enc.tca);
    if (view !== "approach" || clock.rate > 30) clock.setRate(0);
  }
  setState({ view, dock: view === "globe" ? state.dock : "approach" });
}
export const APPROACH_HALF_MS = 180_000;

export const setFilters = (f: Partial<Filters>) => setState({ filters: { ...state.filters, ...f } });
export const setLayers = (l: Partial<Layers>) => setState({ layers: { ...state.layers, ...l } });
export const setUq = (u: Partial<UqView>) => setState({ uq: { ...state.uq, ...u } });

/* --------------------------------------------------------------- filters -- */

const RANK: Record<RiskLevel, number> = { LOW: 0, WATCH: 1, ALERT: 2 };

/** Events passing the filters, in TCA order. The list, the markers on the globe
 * and the timeline all use this one function, so they can never disagree. */
export function filterEvents(events: EventRow[], f: Filters, now: number): EventRow[] {
  const min = f.risk === "ALL" ? 0 : RANK[f.risk];
  const q = f.text.trim().toLowerCase();
  const hi = f.windowH === null ? Infinity : now + f.windowH * 3_600_000;
  const lo = f.windowH === null ? -Infinity : now;
  return events.filter((e) =>
    !e.retired && RANK[e.risk] >= min
    && (f.assets === null || e.asset === f.assets)
    && e.tca >= lo && e.tca <= hi
    && (!q || e.objectName.toLowerCase().includes(q) || e.assetName.toLowerCase().includes(q)
      || String(e.object).includes(q) || String(e.id) === q));
}

/* -------------------------------------------------------------- deep links -- */

export function selectionToQuery(sel: Selection | null): string {
  if (!sel) return "";
  if (sel.kind === "event") return `event=${sel.id}`;
  if (sel.kind === "object") return `object=${sel.norad}`;
  if (sel.kind === "replay") return `replay=${sel.id}`;
  return "synthetic=1";
}

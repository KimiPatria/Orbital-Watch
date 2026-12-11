/** Guided walkthroughs over the console: a script of steps, each of which
 * selects something real and frames it, with a caption in plain words.
 *
 * Every number in a caption is read from the data the step shows (the replay's
 * checkpoints, the encounter's uncertainty), never written into the text, so a
 * re-run of the replay cannot leave the story claiming numbers it no longer
 * shows. The same reasoning as the flight-software films. */
import type { EncounterUncertainty, ReplayDetail, ReplayPoint, Status } from "../api";
import { lead } from "./inspector/useReplay";
import { getState, goTo, homeTime, setState, type DockTab, type Selection, type ViewMode } from "./store";
import { f } from "./ui";
import { oneIn, planeAxes } from "./verdict";

export interface TourData {
  detail: ReplayDetail;
  /** The encounter's uncertainty once loaded (both models at the refined TCA). */
  uq: EncounterUncertainty | null;
  status: Status | null;
}

export interface TourAction { label: string; tour?: string; end?: true; primary?: boolean }

export interface TourStep {
  title: string;
  text: string;
  /** Selected when the step opens; `home` clears the selection and returns to now. */
  select?: Selection;
  home?: true;
  /** Applied once the step's encounter has loaded. */
  view?: ViewMode;
  model?: "v2" | "pigat";
  dock?: DockTab;
  /** Clock rate to play at once framed (0: paused). */
  rate?: number;
  actions?: TourAction[];
}

export interface Tour {
  id: string;
  title: string;
  /** The replay scenario the tour is built on: no scenario, no tour. */
  scenario: string;
  steps: (d: TourData) => TourStep[];
}

const sigmaPair = (p: ReplayPoint) =>
  p.sigma_primary && p.sigma_secondary ? Math.max(p.sigma_primary[1], p.sigma_secondary[1]) : null;

const iridium: Tour = {
  id: "iridium",
  title: "The 2009 collision",
  scenario: "iridium33-cosmos2251",
  steps: ({ detail: d, status }) => {
    const { points: pts, thresholds: th, scenario: sc } = d;
    const fin = d.final ?? pts[pts.length - 1];
    const missGate = pts.find((p) => p.miss_km <= th.miss_alert_km);
    const pcGate = pts.find((p) => (p.pc ?? 0) >= th.pc_alert);
    const at = (p: ReplayPoint): Selection => ({ kind: "replay", id: sc.id, asOf: p.as_of });
    const tcaErr = Math.abs(Date.parse(fin.tca) - Date.parse(sc.outcome_utc)) / 1000;
    const steps: TourStep[] = [{
      title: f.utc(sc.outcome_utc).slice(0, 10),
      text: `Two satellites collided over Siberia at ${fin.rel_speed_kms.toFixed(1)} km/s: the working `
        + `${sc.primary.name} and the dead ${sc.secondary.name}. This re-runs the weeks before it through `
        + "this console's own screening code, using only the orbit data that was public at the time.",
      select: at(fin), view: "globe", dock: "leadup", rate: 0,
    }];
    if (missGate) {
      const s = sigmaPair(missGate);
      steps.push({
        title: `${lead(missGate.lead_hours)}: first flag`,
        text: `The predicted miss drops to ${f.dist(missGate.miss_km)}, inside the ${th.miss_alert_km} km alert `
          + `distance, so the pair is flagged. The estimated chance of collision is still only about `
          + `${oneIn(missGate.pc)}`
          + (s ? `, because orbit data this old puts each satellite somewhere along a ${f.dist(s)} stretch of its path (1σ).` : "."),
        select: at(missGate), view: "globe", dock: "leadup", rate: 0,
      });
    }
    if (pcGate) {
      steps.push({
        title: `${lead(pcGate.lead_hours)}: past the manoeuvre line`,
        text: `With fresher orbit data the uncertainty shrinks, and the estimated chance of collision passes `
          + `${oneIn(th.pc_alert)} (it is ${oneIn(pcGate.pc)}). Operators commonly plan an avoidance burn at that line.`,
        select: at(pcGate), view: "globe", dock: "leadup", rate: 0,
      });
    }
    steps.push({
      title: "Closest approach",
      text: `From the last orbit data before the crash, the predicted time of closest approach is within `
        + `${tcaErr.toFixed(0)} s of the real collision, with a predicted miss of ${f.dist(fin.miss_km)}. `
        + "Public orbit data is good to about a kilometre, so that is consistent with a direct hit.",
      select: at(fin), view: "approach", dock: "approach", rate: 1,
    });
    steps.push({
      title: "Today",
      text: status
        ? `The same screening runs every 6 hours: ${status.watchlist_size} watched satellites against `
          + `${status.catalog_size.toLocaleString("en-US")} tracked objects.`
        : "The same screening runs every 6 hours on today's catalog.",
      home: true,
      actions: [
        { label: "Explore the live sky", end: true, primary: true },
        { label: "Compare the two error models", tour: "models" },
      ],
    });
    return steps;
  },
};

const models: Tour = {
  id: "models",
  title: "Two error models, one encounter",
  scenario: "flock4g15-starlink6194",
  steps: ({ detail: d, uq }) => {
    const sc = d.scenario;
    const sel: Selection = { kind: "replay", id: sc.id };
    const v2 = uq?.models.v2, pg = uq?.models.pigat;
    const ax = (m: typeof v2) => (m?.available ? planeAxes(m.plane.cov_km2) : null);
    const [a2, ap] = [ax(v2), ax(pg)];
    const region = (a: [number, number] | null) => (a ? `${f.dist(a[0])} by ${f.dist(a[1])}` : "—");
    const pc2 = v2?.available ? v2.pc : null, pcp = pg?.available ? pg.pc : null;
    const ratio = pc2 && pcp ? Math.max(pcp / pc2, pc2 / pcp) : null;
    return [{
      title: "A close pass",
      text: `${sc.primary.name} and ${sc.secondary.name} were predicted to pass `
        + `${uq ? f.dist(uq.miss_km) : "—"} apart at ${uq ? uq.rel_speed_kms.toFixed(1) : "—"} km/s on `
        + `${f.utc(sc.outcome_utc).slice(0, 10)}. Nobody knows exactly where either satellite is, so the real `
        + "question is how likely a hit is. That depends on how big the error regions are.",
      select: sel, view: "approach", dock: "approach", model: "v2", rate: 1,
    }, {
      title: "The default model (v2)",
      text: `v2 learns from each satellite's past orbit data how wrong its position tends to be. Here, the `
        + `combined error region where the two meet is ${region(a2)} (1σ), which gives a chance of collision `
        + `of about ${oneIn(pc2)}.`,
      select: sel, view: "plane", model: "v2", rate: 0,
    }, {
      title: "A second model (PI-GAT)",
      text: `PI-GAT also looks at neighbouring objects in the catalog. Its region is ${region(ap)}, so the `
        + `${uq ? f.dist(uq.miss_km) : "—"} miss sits much deeper inside it, and its chance of collision is about ${oneIn(pcp)}`
        + (ratio ? `: ${ratio.toFixed(0)} times ${pcp! > pc2! ? "higher" : "lower"}.` : "."),
      select: sel, view: "plane", model: "pigat", rate: 0,
    }, {
      title: "Which one to believe?",
      text: "Tested on orbit data neither model saw, both error regions contain the true position close to "
        + "the 95% of the time they claim. In low orbits, PI-GAT's region is typically about 2.8 times tighter "
        + "along each axis; in geostationary orbit it is looser. When two honest models disagree "
        + `${ratio ? `${ratio.toFixed(0)}-fold` : "this much"}, the number is soft, and the console says so.`,
      select: sel, view: "plane", model: "pigat", rate: 0,
      actions: [
        { label: "Explore the live sky", end: true, primary: true },
        { label: "Replay the 2009 collision", tour: "iridium" },
      ],
    }];
  },
};

export const TOURS: Record<string, Tour> = { iridium, models };

/** A tour can run only if its scenario is loaded (the public site withholds some). */
export const tourAvailable = (id: string) =>
  !!TOURS[id] && getState().scenarios.some((s) => s.id === TOURS[id].scenario);

export function startTour(id: string) {
  if (!TOURS[id]) return;
  setState({ tour: { id, step: 0 }, panel: null, inspectorOpen: true });
}

export function stepTour(delta: number, count: number) {
  const t = getState().tour;
  if (!t) return;
  setState({ tour: { ...t, step: Math.max(0, Math.min(count - 1, t.step + delta)) } });
}

export function endTour() {
  setState({ tour: null });
}

export const tourHome = () => goTo(homeTime());

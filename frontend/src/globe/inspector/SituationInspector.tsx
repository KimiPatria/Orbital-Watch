import { Button, Spinner, Tag } from "@blueprintjs/core";
import { useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { api, type ModelProvenance, type PigatInfo, type Status } from "../../api";
import { clock } from "../clock";
import { DAY_MS } from "../orbit";
import {
  filterEvents, homeTime, isArchive, MAX_LIVE_AGE_D, nameOf, select, unscreened, useGlobe, useNow,
  type RiskLevel,
} from "../store";
import { clickRow } from "../panels/AssetsPanel";
import { Block, f, Figures, KV, Note, Term } from "../ui";

const HOUR_MS = 3_600_000;

/** What the inspector shows with nothing selected: how the watchlist stands at
 * the scene clock, and how much the data and models behind it can be trusted. */
export function SituationInspector() {
  const status = useGlobe((s) => s.status);
  const error = useGlobe((s) => s.loadError);
  if (!status) {
    return <div style={{ padding: 12 }}>{error ? <Note warn>Backend unreachable: {error}</Note> : <Spinner size={16} />}</div>;
  }
  return (
    <>
      <Outlook status={status} />
      <Data status={status} />
      <Screening run={status.last_screening as Run | null} status={status} />
      <Models status={status} />
      <DragPlans />
      <CatalogMix />
    </>
  );
}

/* --------------------------------------------------------------- events -- */

function Outlook({ status }: { status: Status }) {
  const events = useGlobe((s) => s.events);
  const coverage = useGlobe((s) => s.coverage);
  const now = useNow(60_000);
  const upcoming = useMemo(
    () => filterEvents(events, { assets: null, risk: "ALL", text: "", windowH: 72 }, now), [events, now]);
  const byAsset = useMemo(() => {
    const m = new Map<number, { norad: number; alert: number; watch: number; pc: number; missKm: number }>();
    for (const e of upcoming) {
      let a = m.get(e.asset);
      if (!a) m.set(e.asset, a = { norad: e.asset, alert: 0, watch: 0, pc: 0, missKm: Infinity });
      if (e.risk === "ALERT") a.alert++;
      if (e.risk === "WATCH") a.watch++;
      a.pc = Math.max(a.pc, e.pc ?? 0);
      a.missKm = Math.min(a.missKm, e.missKm);
    }
    return [...m.values()].sort((a, b) => b.pc - a.pc);
  }, [upcoming]);

  const count = (risk: RiskLevel, hours: number) =>
    upcoming.filter((e) => e.risk === risk && e.tca <= now + hours * HOUR_MS).length;
  const figure = (risk: RiskLevel, hours: number) => {
    const n = count(risk, hours);
    const gap = unscreened(coverage, now, now + hours * HOUR_MS);
    const blind = gap.length === 1 && gap[0][0] === now && gap[0][1] === now + hours * HOUR_MS;
    const tone: "danger" | "warning" = risk === "ALERT" ? "danger" : "warning";
    return { label: `${risk === "ALERT" ? "Alerts" : "Watch"} ${hours} h`, value: blind ? "?" : f.num(n),
      hint: blind ? "not screened" : gap.length ? "part screened" : undefined, tone: n ? tone : undefined };
  };
  const th = status.thresholds;
  const gaps = unscreened(coverage, now, now + 72 * HOUR_MS);

  return (
    <>
      <Block title="Next 72 hours" right={<span>from {f.utc(now)}</span>}>
        <Figures items={[figure("ALERT", 24), figure("WATCH", 24), figure("ALERT", 72), figure("WATCH", 72)]} />
        <KV rows={[
          ["Screened events in 72 h", f.num(upcoming.length), `Every pass within ${th.screen_km} km of a watchlist asset.`],
          [<Term k="alert">Alert</Term>, `Pc ≥ ${th.pc_alert.toExponential(0)} or miss ≤ ${th.miss_alert_km} km`],
          [<Term k="watch">Watch</Term>, "Pc ≥ 1e-6 or miss ≤ 5 km"],
        ]} />
        {gaps.length > 0 && (
          <Note warn>
            Not screened: {gaps.map(([a, b]) => `${f.short(a)} to ${f.short(b)}`).join(", ")}. No events there does not mean no risk.
          </Note>
        )}
      </Block>
      <Block title="By asset, next 72 hours" flush>
        {byAsset.length ? (
          <table className="oc-table">
            <thead><tr><th>Asset</th><th className="r">Alert</th><th className="r">Watch</th><th className="r">Closest</th><th className="r">Max Pc</th></tr></thead>
            <tbody>
              {byAsset.map((a) => (
                <tr key={a.norad} {...clickRow(() => select({ kind: "object", norad: a.norad }))}>
                  <td>{nameOf(a.norad)}</td>
                  <td className="r">{a.alert || "—"}</td>
                  <td className="r">{a.watch || "—"}</td>
                  <td className="r">{f.dist(a.missKm)}</td>
                  <td className="r">{f.pc(a.pc)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        ) : <div style={{ padding: "0 12px 8px" }}><Note>No events on record for the next 72 h of scene time. Move the clock along the timeline.</Note></div>}
      </Block>
    </>
  );
}

/* ----------------------------------------------------------------- data -- */

function Data({ status }: { status: Status }) {
  const epoch = useGlobe((s) => s.catalog?.epochMaxMs);
  const archive = useGlobe(isArchive);
  const now = useNow(60_000);
  const age = epoch === undefined ? null : (now - epoch) / DAY_MS;
  return (
    <Block title="Data" right={archive && <Tag minimal intent="warning">archive</Tag>}>
      {archive && epoch !== undefined && (
        <>
          <Note warn>
            The newest TLE is {Math.floor((Date.now() - epoch) / DAY_MS)} days old. Past {MAX_LIVE_AGE_D} days
            TLEs cannot describe today, so the clock runs in the archive from {f.utc(homeTime())}.
          </Note>
          <div className="oc-row">
            <Button size="small" icon="time" text="Back to archive start" onClick={() => clock.set(homeTime())} />
          </div>
        </>
      )}
      <KV rows={[
        ["Newest TLE", f.utc(epoch)],
        ["Its age at the scene clock", age === null ? "—" : age < -0.01 ? "newer than the clock" : `${Math.max(age, 0).toFixed(1)} d`,
          "Position uncertainty is modelled from this age, object by object."],
        ["Last TLE ingest", f.utc(status.last_ingest)],
        ["Last SATCAT ingest", f.utc(status.last_satcat), "Object types, owners and sizes."],
        ["Catalogue objects", f.num(status.catalog_size)],
        ["Watchlist assets", f.num(status.watchlist_size)],
      ]} />
    </Block>
  );
}

const TYPE_NAME: [string, string][] = [["PAY", "Payloads"], ["DEB", "Debris"], ["R/B", "Rocket bodies"], ["UNK", "Unknown type"]];

function CatalogMix() {
  const catalog = useGlobe((s) => s.catalog);
  const counts = useMemo(() => {
    const n = new Map<string, number>();
    catalog?.type.forEach((t) => n.set(t, (n.get(t) ?? 0) + 1));
    return n;
  }, [catalog]);
  if (!catalog) return null;
  return (
    <Block title="Catalogue by type">
      <KV rows={TYPE_NAME.map(([type, name]) => {
        const n = counts.get(type);
        return !!n && [name, `${f.num(n)} (${n / catalog.count < 0.001 ? "<0.1" : f.num((100 * n) / catalog.count, 1)}%)`];
      })} />
      <Note>Only these objects are screened. This is not the full public catalogue.</Note>
    </Block>
  );
}

/* ------------------------------------------------------------ screening -- */

/** A `screening_runs` row; totals are null until the run finishes. */
interface Run {
  started_at: string;
  finished_at: string | null;
  status: string;
  assets: number | null;
  catalog_size: number | null;
  candidates: number | null;
  events_found: number | null;
  /** JSON per-asset counts, or the error text of a failed run. */
  detail: string | null;
}

function perAsset(run: Run): [number, { candidates: number; events: number }][] {
  try {
    const d: Record<string, { candidates: number; events: number }> = JSON.parse(run.detail ?? "{}");
    return Object.entries(d).map(([id, n]): [number, typeof n] => [Number(id), n]).sort((a, b) => b[1].events - a[1].events);
  } catch {
    return [];
  }
}

function Screening({ run, status }: { run: Run | null; status: Status }) {
  if (!run) return <Block title="Last screening"><Note>No screening has run yet.</Note></Block>;
  const assets = run.status === "done" ? perAsset(run) : [];
  const took = run.finished_at ? (Date.parse(run.finished_at) - Date.parse(run.started_at)) / 1000 : null;
  return (
    <>
      <Block title="Last screening" right={run.status !== "done" &&
        <Tag minimal intent={run.status === "failed" ? "danger" : "primary"}>{run.status}</Tag>}>
        <KV rows={[
          ["Started", f.utc(run.started_at)],
          took !== null && ["Took", `${took.toFixed(0)} s`],
          ["Assets × objects", `${f.num(run.assets)} × ${f.num(run.catalog_size)}`],
          ["Candidate objects", f.num(run.candidates), "Objects whose altitude band meets an asset's. The rest cannot come close."],
          ["Events found", f.num(run.events_found), `Passes within ${status.thresholds.screen_km} km.`],
          ["Look-ahead", `${status.thresholds.horizon_days} d`],
        ]} />
        {run.status === "failed" && run.detail && <Note warn>{run.detail}</Note>}
      </Block>
      {assets.length > 0 && (
        <Block title="Last screening by asset" closed flush>
          <table className="oc-table">
            <thead><tr><th>Asset</th><th className="r">Candidates</th><th className="r">Events</th></tr></thead>
            <tbody>
              {assets.map(([id, n]) => (
                <tr key={id} className="click" onClick={() => select({ kind: "object", norad: id })}>
                  <td>{nameOf(id)}</td><td className="r">{f.num(n.candidates)}</td><td className="r">{f.num(n.events)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </Block>
      )}
    </>
  );
}

/* --------------------------------------------------------------- models -- */

const MODEL_NAME: Record<string, string> = { quantile: "v2 quantile", pigat: "PI-GAT" };

/** Which model serves only changes with a backend restart, and this panel
 * remounts on every deselect: ask once. */
let pigatOnce: Promise<PigatInfo> | null = null;
const loadPigat = () => (pigatOnce ??= api.pigat().catch((e) => { pigatOnce = null; throw e; }));

const trained = (m: ModelProvenance) =>
  m.trained_at ? `${m.trained_at.slice(0, 10)}, ${f.num(m.n_samples)} samples` : "not trained (physics prior)";

function Models({ status }: { status: Status }) {
  const { uncertainty: uq, anomaly } = status.models;
  const [pigat, setPigat] = useState<PigatInfo | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    let live = true;
    loadPigat().then((p) => live && setPigat(p)).catch((e) => live && setError(String(e)));
    return () => { live = false; };
  }, []);

  const served = pigat && (MODEL_NAME[pigat.served_model] ?? pigat.served_model);
  return (
    <Block title="Models" right={<Link to="/model">Model report</Link>}>
      <KV rows={[
        ["Uncertainty, in use", served ?? (error ? "unknown" : "…"), "The model screening uses for stored Pc values."],
        ["Trained", trained(uq), uq.notes],
        ["Calibration", uq.calibration ?? "none"],
        ["Source", uq.data_source],
        pigat && ["PI-GAT", !pigat.available ? "not available"
          : pigat.served_model === "pigat" ? "serving" : "ready, not used for screening",
          pigat.reason ?? `Set ${pigat.enable} and restart the backend to screen with it.`],
        ["Maneuver detector", trained(anomaly)],
        anomaly.threshold !== undefined && ["Flag threshold",
          `${anomaly.threshold}${anomaly.target_fpr ? `, ${f.num(100 * anomaly.target_fpr, 1)}% false flags` : ""}`,
          "Target false-flag rate, set on objects that never maneuver."],
        ["LLM briefings today", `${status.llm.calls_today} of ${status.llm.daily_cap}`, "Past the cap, briefings use the template."],
        ["LLM", status.llm.enabled ? status.llm.model : `${status.llm.model} (disabled)`],
      ]} />
      {pigat?.fallback_reason && (
        <Note warn>{MODEL_NAME[pigat.active_model] ?? pigat.active_model} is configured but not serving: {pigat.fallback_reason}</Note>
      )}
      {error && <Note warn>Model status unavailable: {error}</Note>}
    </Block>
  );
}

/* ----------------------------------------------------------- drag plans -- */

function DragPlans() {
  const campaigns = useGlobe((s) => s.campaigns);
  const vehicles = useGlobe((s) => s.vehicles);
  const steerable = vehicles.filter((v) => v.steerable);
  // newest first: only an event's latest plan is in force
  const inForce = campaigns.filter((c, i) => campaigns.findIndex((x) => x.conjunction_id === c.conjunction_id) === i);
  const n = (status: string) => inForce.filter((c) => c.status === status).length;
  const latest = campaigns.reduce<string | null>((a, c) => (a && a > c.planned_at ? a : c.planned_at), null);
  return (
    <Block title="Drag avoidance plans" planned>
      <KV rows={[
        ["Certified", f.num(n("certified")), "The plan clears the alert gate with margin, on paper."],
        ["Infeasible", f.num(n("infeasible"))],
        ["Steerable assets", `${steerable.length} of ${vehicles.length}`, steerable.map((v) => v.label ?? v.norad_id).join(", ")],
        latest !== null && ["Last planned", f.utc(latest)],
      ]} />
      <Note>Predictions only. Nothing has been flown.</Note>
    </Block>
  );
}

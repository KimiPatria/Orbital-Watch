import { Button, Spinner, Tag } from "@blueprintjs/core";
import { useEffect, useState } from "react";
import { api, STATIC, type ReplayDetail } from "../../api";
import { EncounterPlane } from "../../components/EncounterPlane";
import { usePipelineStatus } from "../../ws";
import { getState, select, useGlobe } from "../store";
import { Block, f, Figures, KV, Note } from "../ui";
import { UncertaintyTab } from "./UncertaintyTab";
import { EncounterVerdict } from "./VerdictLine";
import { checkpointIndex, lead, loadReplay, useReplay } from "./useReplay";

/** A known past event, re-run from the TLEs public at the time. Archive data:
 * tagged as such at the top, never mixed with live screening. */
export function ReplayInspector() {
  const sel = useGlobe((s) => s.selection);
  return sel?.kind === "replay" ? <Replay key={sel.id} id={sel.id} asOf={sel.asOf} /> : null;
}

function Replay({ id, asOf }: { id: string; asOf?: string }) {
  const { detail, error } = useReplay(id);
  const points = detail?.points ?? [];
  const at = points[checkpointIndex(points, asOf)];
  // a case study is about its uncertainty, a collision replay about its lead-up
  const caseStudy = !!detail && detail.scenario.outcome !== "collision";

  return (
    <>
      <div style={{ padding: "8px 12px 0" }}><EncounterVerdict /></div>
      {caseStudy && <UncertaintyTab />}
      <Block title={caseStudy ? "Lead-up" : "Verdict"} icon="history">
        {detail && points.length > 0 && <Verdict d={detail} />}
        {detail && points.length === 0 && (
          <Note>
            No results yet. A run screens {detail.scenario.window_days} days of archival TLEs for both
            objects, from the snapshots committed in data/replay/.
          </Note>
        )}
        {!detail && (error ? <Note warn>Replay unavailable: {error}</Note> : <Spinner size={16} />)}
        {!STATIC && <RunReplay id={id} detail={detail} />}
      </Block>

      {detail && <Facts d={detail} />}

      {!caseStudy && <UncertaintyTab />}

      <Block title="Encounter plane" right={at && <span>as of {lead(at.lead_hours)}</span>}>
        <Plane />
      </Block>

      <Block title="What this does and does not show" closed>
        <Note>
          Shows the method on a known case: given only the public TLEs of the time, the code that
          screens the live catalogue finds the real encounter. Nothing was retrained on this archive.
        </Note>
        <Note>
          Does not show that this system existed then, or that TLE screening alone would have been
          decisive. Operational assessment uses precise ephemerides and per-object covariances that
          public TLEs do not carry.
        </Note>
        <Note>Miss estimates are good to about 1 km. Uncertainty is modelled, not tracked.</Note>
      </Block>
    </>
  );
}

function Verdict({ d }: { d: ReplayDetail }) {
  const trainedNow = useGlobe((s) => s.status?.models.uncertainty.trained_at);
  const { points, final, first_flagged: flag, scenario: sc, thresholds: th } = d;
  const pcGate = (pc: number | null) => (pc ?? 0) >= th.pc_alert;
  const flagged = points.filter((p) => pcGate(p.pc) || p.miss_km <= th.miss_alert_km).length;
  const firstByPc = points.find((p) => pcGate(p.pc));
  const gate = `Pc ≥ ${th.pc_alert.toExponential(0)} or miss ≤ ${th.miss_alert_km} km, the live alert gate.`;
  const trainedThen = final?.geometry?.uncertainty_provenance.trained_at;

  return (
    <>
      <Figures items={[
        {
          label: "First flag", value: flag ? lead(flag.lead_hours) : "never",
          hint: flag && (pcGate(flag.pc) ? "by Pc" : "by miss"),
        },
        { label: "Final Pc", term: "pc", value: f.pc(final?.pc), hint: final && `at ${lead(final.lead_hours)}` },
        { label: "Final miss", term: "miss", value: f.dist(final?.miss_km), hint: sc.outcome === "collision" ? `real: ${sc.outcome}` : "predicted" },
        // only a real event has a time to be wrong about
        ...(sc.outcome === "collision" ? [{
          label: "TCA error", term: "tca" as const,
          value: final ? `${Math.abs(Date.parse(final.tca) - Date.parse(sc.outcome_utc)) / 1000} s` : "—",
          hint: `vs ${sc.outcome_utc.slice(11, 16)}Z`,
        }] : []),
      ]} />
      <KV rows={[
        ["Updates past the alert gate", `${flagged} of ${points.length}`, gate],
        ["Pc gate first crossed", firstByPc ? lead(firstByPc.lead_hours) : "never",
          "The miss gate alone can trip much earlier, while Pc is still low."],
        ["TLE updates replayed", `${points.length} over ${sc.window_days} d`,
          "One checkpoint each time a new TLE for either object became available."],
        ["Last run", f.utc(sc.computed_at)],
      ]} />
      {trainedThen && trainedNow && trainedThen !== trainedNow && (
        <Note warn>
          These stored results used the uncertainty model of {trainedThen.slice(0, 10)}. The encounter
          below is recomputed with the current models, so its numbers differ. Re-run to update.
        </Note>
      )}
    </>
  );
}

function RunReplay({ id, detail }: { id: string; detail: ReplayDetail | null }) {
  const live = usePipelineStatus();
  const [starting, setStarting] = useState(false);
  const [refused, setRefused] = useState<string | null>(null);
  const idle = live?.stage === "idle";
  const running = starting || live?.stage === "replay" || (!!detail?.running && !idle);

  // the replay worker reports on the pipeline's bus; idle means results are stored
  useEffect(() => {
    if (!idle) return;
    setStarting(false);
    loadReplay(id);
    // a first run is also what caches the TLEs the scene needs
    if (getState().encounterError) select({ kind: "replay", id }, { keepView: true });
  }, [idle, live?.at, id]);

  const run = async () => {
    setStarting(true);
    setRefused(null);
    const res = await api.runReplay(id).catch(() => null);
    if (res?.ok) return;
    setStarting(false);
    setRefused(res?.status === 409 ? "A replay is already running." : "The replay could not be started.");
  };

  return (
    <>
      <div className="oc-row">
        <Button size="small" icon="repeat" loading={running} onClick={run}
          text={detail?.points.length ? "Re-run replay" : "Run replay"} />
        {running && <span>{live?.stage === "replay" ? live.message : "Starting"}</span>}
      </div>
      {refused && <Note warn>{refused}</Note>}
      {idle && live.message === "replay failed" && <Note warn>The last replay run failed.</Note>}
    </>
  );
}

function Plane() {
  const enc = useGlobe((s) => s.encounter);
  const error = useGlobe((s) => s.encounterError);
  const model = useGlobe((s) => s.uq.model);
  if (error) return <Note warn>No encounter geometry: {error}</Note>;
  if (!enc?.uq) return <Spinner size={16} />;
  const m = enc.uq.models[model];
  if (!m.available) return <Note warn>{m.reason}</Note>;
  const { cov_km2, cov_lo_km2: lo, cov_hi_km2: hi } = m.plane;
  return (
    <>
      <Note>
        Recomputed from this checkpoint's TLEs with {model === "v2" ? "the v2 quantile model" : "PI-GAT"}.
      </Note>
      <EncounterPlane cov={cov_km2} mu={[enc.uq.plane.miss_plane_km, 0]} hbrKm={enc.uq.hbr_km}
        covBand={lo && hi ? { lo, hi } : null} />
    </>
  );
}

function Facts({ d }: { d: ReplayDetail }) {
  const { scenario: sc, final } = d;
  return (
    <>
      {d.anomaly_scan.length > 0 && (
        <Block title="Maneuver check">
          <KV rows={d.anomaly_scan.map((a) => [
            a.name,
            a.flags.length
              ? <Tag minimal intent="warning">{a.flags.length} of {a.pairs_scored} TLE pairs flagged</Tag>
              : `none flagged in ${a.pairs_scored} TLE pairs`,
            `Highest score ${a.max_score}, flagged above ${a.threshold}. Same frozen detector as live.`,
          ])} />
        </Block>
      )}
      <Block title={sc.outcome === "collision" ? "What happened" : "The case"}>
        <Note>{sc.outcome_note}</Note>
        <Frozen id={sc.id} />
        <KV rows={[
          [sc.outcome === "collision" ? "Event" : "Predicted closest approach", f.utc(sc.outcome_utc)],
          final && ["Relative speed", `${final.rel_speed_kms.toFixed(2)} km/s`],
          ["Source", sc.tle_source_label ?? "Space-Track GP history"],
          ["Archival TLEs", `${sc.cached_tles.primary} + ${sc.cached_tles.secondary}`,
            `${sc.primary.name} + ${sc.secondary.name}`],
          ["Data tag", <code>{d.data_source}</code>],
        ]} />
      </Block>
    </>
  );
}

/** On the public site a case study can be a frozen record (export_static.py
 * freeze-case): say when it was computed and why it is not recomputed. */
function Frozen({ id }: { id: string }) {
  const [prov, setProv] = useState<{ frozen_at: string; database_last_ingest: string | null } | null>(null);
  useEffect(() => {
    if (!STATIC) return;
    let live = true;
    fetch(`/data/case_studies/${id}/provenance.json`)
      .then((r) => (r.ok && (r.headers.get("content-type") ?? "").includes("json") ? r.json() : null))
      .then((p) => live && setProv(p)).catch(() => {});
    return () => { live = false; };
  }, [id]);
  if (!prov) return null;
  return (
    <Note>
      A recorded result, computed on {prov.frozen_at.slice(0, 10)} from the catalog as of{" "}
      {prov.database_last_ingest?.slice(0, 10) ?? "the time"}. PI-GAT reads neighbouring objects from that
      day's catalog, which the live database no longer keeps, so this case is not recomputed.
    </Note>
  );
}

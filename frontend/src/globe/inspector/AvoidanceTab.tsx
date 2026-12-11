/** Differential-drag avoidance for the selected event: can it be steered clear,
 * by when must someone decide, and how far to trust the answer. */
import { Button, Spinner, Switch, Tag } from "@blueprintjs/core";
import { useEffect, useMemo, useRef, useState } from "react";
import { Link } from "react-router-dom";
import {
  api, STATIC, type CampaignDetail, type CampaignForConjunction, type CampaignUplink, type VehicleProperties,
} from "../../api";
import { EncounterPlane } from "../../components/EncounterPlane";
import { usePipelineStatus } from "../../ws";
import { clock } from "../clock";
import { reloadCampaign, setState, setUq, setView, useGlobe } from "../store";
import { Block, f, Figures, KV, Note } from "../ui";

type Detail = NonNullable<CampaignDetail["detail"]>;
/** What the planner stores beyond the shared type. A refusal nests its
 * diagnosis one level down, under `detail.detail`. */
type Stored = Detail & {
  miss_after_pessimistic_km?: number;
  detail?: Pick<Detail, "best_displacement_km" | "displacement_sigma_km"
    | "sigma_alongtrack_combined_km" | "uncertainty_budget"> & {
    worst_case_pc?: number; best_miss_km?: number; pc_reduction_required?: number;
  };
};

/** Shifts are known to kilometres at best, so no decimals above 10 km. */
const km = (v: number | null | undefined) => (v == null ? "—" : `${v.toFixed(Math.abs(v) < 10 ? 1 : 0)} km`);
const pct = (v: number | null | undefined) => (v == null ? "—" : `${(v * 100).toFixed(1)}%`);
const accel = (v: number | null | undefined) => (v == null ? "—" : `${v.toExponential(1)} m/s²`);

function goTo(utc: string) {
  setView("globe"); // the close views loop the clock around TCA
  clock.set(Date.parse(utc));
}

export function AvoidanceTab() {
  const c = useGlobe((s) => s.campaign);
  const failed = useGlobe((s) => s.campaignError);
  if (!c && failed) return <div style={{ padding: "0 12px" }}><Note warn>Drag plan unavailable: {failed}</Note></div>;
  if (!c) return <div className="oc-row" style={{ padding: "0 12px" }}><Spinner size={16} /> Loading drag plan</div>;
  if (!c.steerable) {
    return (
      <Block title="Not steerable by drag">
        <Note>{c.reason_not_steerable}</Note>
        <div className="oc-row">
          <Button size="small" text="Show steerable assets" onClick={() => setState({ panel: "plans" })} />
        </div>
      </Block>
    );
  }
  const p = c.campaign;
  const d = (p?.detail ?? null) as Stored | null;
  return (
    <>
      {p && <OutOfDate p={p} />}
      {!p ? (
        <Block title="Drag avoidance" planned>
          <Note>No plan yet. The asset can be steered by changing its frontal area.</Note>
          <PlanButton c={c} />
        </Block>
      ) : p.status === "certified"
        ? <Certified c={c} p={p} d={d} />
        : <Refused c={c} p={p} d={d} />}
      <EarlierPlans conjunction={c.conjunction_id} current={p?.id} />
      {d && <Accuracy d={d} />}
      {p?.status === "certified" && <Block title="Uplink message" closed planned><Uplink id={p.id} /></Block>}
      {c.vehicle && <Vehicle v={c.vehicle} />}
      <Scope d={d} />
    </>
  );
}

/** A plan keeps the values it was made from. When the event was recalculated
 * since, the two disagree, and the tab has to say which one is current. */
function OutOfDate({ p }: { p: CampaignDetail }) {
  const event = useGlobe((s) => s.detail);
  const at = event?.geometry?.recomputed?.at;
  if (!event || event.id !== p.conjunction_id || !at || Date.parse(p.planned_at) >= Date.parse(at)) return null;
  return (
    <Block title="Plan is older than the event's values">
      <table className="oc-table">
        <thead><tr><th /><th className="r">Plan, {f.utc(p.planned_at).slice(0, 10)}</th><th className="r">Event, {f.utc(at).slice(0, 10)}</th></tr></thead>
        <tbody>
          <tr><td>Pc</td><td className="r">{f.pc(p.pc_before)}</td><td className="r"><b>{f.pc(event.pc)}</b></td></tr>
          <tr><td>Miss</td><td className="r">{f.dist(p.miss_before_km)}</td><td className="r"><b>{f.dist(event.miss_km)}</b></td></tr>
        </tbody>
      </table>
      <Note warn>The event was recalculated after this plan was made. Everything below, including the verdict, rests on the older values.</Note>
    </Block>
  );
}

/* ------------------------------------------------------------- planning -- */

function PlanButton({ c }: { c: CampaignForConjunction }) {
  return STATIC ? null : <PlanButtonLive c={c} />;
}

function PlanButtonLive({ c }: { c: CampaignForConjunction }) {
  const tca = useGlobe((s) => s.eventById.get(c.conjunction_id)?.tca ?? s.encounter?.tca);
  const live = usePipelineStatus();
  const [started, setStarted] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const watching = useRef(false);

  useEffect(() => {
    if (live?.stage === "campaign") {
      watching.current = true;
      if (live.error) setError(live.message);
    } else if (live?.stage === "idle" && watching.current) {
      watching.current = false;
      setStarted(false);
      if (live.message.endsWith("failed")) setError((e) => e ?? live.message);
      reloadCampaign();
      api.campaigns().then((campaigns) => setState({ campaigns })).catch(() => {});
    }
  }, [live]);

  const plan = async () => {
    setError(null);
    setStarted(true);
    watching.current = true;
    const res = await api.planCampaign(c.conjunction_id).catch(() => null);
    if (res?.ok) return;
    setStarted(false);
    setError(res?.status === 409 ? "Another plan is already running." : "The planner did not start.");
  };

  // The wall clock, not the scene clock: the server plans from its own "now",
  // and a refusal for a past event would replace the plan shown here.
  const past = tca !== undefined && tca <= Date.now();
  const busy = started || (live ? live.stage === "campaign" : c.planning);
  return (
    <>
      <div className="oc-row">
        <Button size="small" icon="path-search" loading={busy} disabled={past || tca === undefined}
          text={c.campaign ? "Plan again" : "Plan avoidance"} onClick={plan} />
        {busy && <span>{live?.stage === "campaign" ? live.message : "Starting planner"}</span>}
      </div>
      {past && <Note>Closest approach is in the past, so it can no longer be planned for.</Note>}
      {error && <Note warn>{error}</Note>}
    </>
  );
}

/* -------------------------------------------------------------- verdicts -- */

type PlanProps = { c: CampaignForConjunction; p: CampaignDetail; d: Stored | null };
const planned = (p: CampaignDetail) => `#${p.plan_id}, ${f.utc(p.planned_at)}`;

function Certified({ c, p, d }: PlanProps) {
  const showPlan = useGlobe((s) => s.uq.plan);
  const margin = d?.thresholds ? `±${d.thresholds.margin_sigma}σ` : "the error margin";
  const curve = d?.decision_curve ?? [];
  // every start after the last certified one fails; one such row makes the point
  const shown = curve.slice(0, curve.reduce((last, r, i) => (r.certified ? i : last), -1) + 2);
  const deadline = curve.find((r) => r.start_utc === p.decision_by);
  const by = p.decision_by;
  return (
    <>
      <Block title="Drag plan" planned right={<Tag minimal intent="success">Certified</Tag>}>
        <Figures items={[
          { label: "Decide by", value: by ? f.short(by) : "—", hint: deadline && `${deadline.lead_hours.toFixed(0)} h before TCA` },
          { label: "Lead time", value: `${f.num(p.lead_hours)} h`, hint: "when planned" },
        ]} />
        <Figures items={[
          { label: "Along-track shift", value: km(p.displacement_km), hint: `±${km(p.displacement_sigma_km)} (1σ)` },
          { label: "Pc after", value: f.pc(p.pc_after), hint: `from ${f.pc(p.pc_before)}` },
          { label: "Miss after", value: km(p.miss_after_km), hint: `from ${km(p.miss_before_km)}` },
        ]} />
        <KV rows={[
          [`Worst Pc within ${margin}`, f.pc(p.pc_after_pessimistic), "The highest Pc if the shift turns out smaller or larger than predicted."],
          d?.miss_after_pessimistic_km != null && [`Worst miss within ${margin}`, km(d.miss_after_pessimistic_km)],
          ["Position uncertainty to beat", km(d?.sigma_alongtrack_combined_km ?? d?.baseline?.sigma_alongtrack_combined_km),
            "Combined along-track 1σ of the pair at TCA, modelled from TLE age. A smaller shift would not be certified."],
          d?.thresholds && ["Gate", `Pc < ${f.pc(d.thresholds.pc_alert)}, miss > ${km(d.thresholds.miss_alert_km)}`],
          !!p.tca_after && ["TCA after", f.utc(p.tca_after, true)],
          d?.baseline && ["Baseline vs screening", `${f.dist(d.baseline.miss_drift_km)} apart`,
            "Before and after are both recomputed from the TLEs current at planning time, through the screening chain."],
          ["Plan", planned(p)],
        ]} />
        {d?.baseline?.stale && <Note warn>Newer TLEs have moved this event since it was screened.</Note>}
        <Note>Counterfactual. Drag schedules have been flown only in <Link to="/flight">simulation</Link>.</Note>
        <Switch checked={showPlan} label="Draw planned position on the globe" style={{ margin: "8px 0 0" }}
          onChange={(e) => setUq({ plan: e.currentTarget.checked })} />
        <div className="oc-row">
          <Button size="small" icon="timeline-line-chart" text="Charts" onClick={() => setState({ dock: "plan" })} />
          {by && <Button size="small" icon="time" text="Go to deadline" onClick={() => goTo(by)} />}
        </div>
        <PlanButton c={c} />
      </Block>

      {shown.length > 0 && (
        <Block title="How late can it start?" planned flush>
          <table className="oc-table">
            <thead><tr><th>Start</th><th className="r">Lead</th><th className="r">Shift</th><th className="r">Pc</th><th /></tr></thead>
            <tbody>
              {shown.map((r) => (
                <tr key={r.start_utc} className="click" title="Move the clock here" onClick={() => goTo(r.start_utc)}>
                  <td>{f.short(r.start_utc)}</td>
                  <td className="r">{r.lead_hours.toFixed(0)} h</td>
                  <td className="r">{km(r.displacement_km)}</td>
                  <td className="r">{f.pc(r.pc)}</td>
                  <td className="r"><Tag minimal intent={r.certified ? "success" : "danger"}>{r.certified ? "in time" : "too late"}</Tag></td>
                </tr>
              ))}
            </tbody>
          </table>
        </Block>
      )}

      {p.schedule && (
        <Block title="Commanded schedule" planned flush>
          <table className="oc-table">
            <thead><tr><th>Start</th><th className="r">Hold</th><th className="r">Area</th><th className="r">Drag</th></tr></thead>
            <tbody>
              {p.schedule.segments.map((s) => (
                <tr key={s.start_s} className="click" title="Move the clock here" onClick={() => goTo(s.start_utc)}>
                  <td>{f.short(s.start_utc)}</td>
                  <td className="r">{s.duration_h.toFixed(1)} h</td>
                  <td className="r">{s.area_m2.toFixed(3)} m²</td>
                  <td className="r">{s.area_ratio > 1 ? "▲ high" : s.area_ratio < 1 ? "▼ low" : "nominal"} ×{s.area_ratio.toFixed(2)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <div style={{ padding: "0 12px 6px" }}><Note>High drag lowers the orbit, which moves the asset ahead.</Note></div>
        </Block>
      )}

      {d?.geometry_before && d.geometry_after && (
        <Block title="Encounter plane, planned vs unmitigated" planned closed>
          <EncounterPlane cov={d.geometry_before.plane_cov_km2} mu={d.geometry_before.plane_mu_km}
            hbrKm={d.geometry_before.hbr_km}
            planned={{
              cov: d.geometry_after.plane_cov_km2, mu: d.geometry_after.plane_mu_km,
              displacementKm: p.displacement_km ?? 0, displacementSigmaKm: p.displacement_sigma_km ?? 0,
            }} />
          <Note>Dashed: where the secondary would cross after the schedule. The wider rings carry the plan's own error.</Note>
        </Block>
      )}
    </>
  );
}

function Refused({ c, p, d }: PlanProps) {
  const r = d?.detail;
  const best = r?.best_displacement_km, need = r?.sigma_alongtrack_combined_km;
  return (
    <Block title="Drag plan" planned right={<Tag minimal intent="warning">No feasible plan</Tag>}>
      {best != null && need != null && (
        <Figures items={[
          { label: "Best shift", value: km(best), hint: `±${km(r?.displacement_sigma_km)} (1σ)`, tone: Math.abs(best) < need ? "warning" : undefined },
          { label: "Must exceed", value: km(need), hint: "position 1σ" },
          { label: "Worst-case Pc", value: f.pc(r?.worst_case_pc), hint: `from ${f.pc(p.pc_before)}` },
        ]} />
      )}
      <KV rows={[
        r?.best_miss_km != null && ["Miss with best shift", `${km(r.best_miss_km)}, from ${km(p.miss_before_km)}`],
        r?.pc_reduction_required != null && ["Pc reduction required", `${r.pc_reduction_required}×`],
        p.lead_hours != null && ["Lead time when planned", `${f.num(p.lead_hours)} h`, "The shift grows with the square of lead time."],
        ["Plan", planned(p)],
      ]} />
      <Note>{p.reason.charAt(0).toUpperCase() + p.reason.slice(1)}</Note>
      <PlanButton c={c} />
    </Block>
  );
}

function EarlierPlans(props: { conjunction: number; current?: number }) {
  const all = useGlobe((s) => s.campaigns);
  const rows = useMemo(
    () => all.filter((x) => x.conjunction_id === props.conjunction && x.id !== props.current),
    [all, props.conjunction, props.current]);
  if (!rows.length) return null;
  return (
    <Block title={`Replaced plans (${rows.length})`} planned flush>
      <table className="oc-table">
        <thead><tr><th>Planned</th><th>Result</th><th className="r">Lead</th><th className="r">Shift</th><th className="r">Pc after</th></tr></thead>
        <tbody>
          {rows.map((x) => (
            <tr key={x.id}>
              <td>{f.short(x.planned_at)}</td>
              <td>{x.status === "certified" ? "certified" : "refused"}</td>
              <td className="r">{f.num(x.lead_hours)} h</td>
              <td className="r">{km(x.displacement_km)}</td>
              <td className="r">{f.pc(x.pc_after)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </Block>
  );
}

/* ------------------------------------------------------------ background -- */

const BUDGET: Record<string, string> = {
  density_model: "Density model", execution: "Schedule execution",
  sgp4_vs_physical_disagreement: "SGP4 vs density model", altitude_feedback: "Altitude feedback",
  total_fractional: "Total",
};

function Accuracy({ d }: { d: Stored }) {
  const a = d.drag_authority, budget = d.uncertainty_budget ?? d.detail?.uncertainty_budget, w = d.space_weather;
  const rho = d.density;
  if (!a && !budget) return null;
  return (
    <>
      {a && (
        <Block title="Drag authority" closed>
          <KV rows={[
            ["Nominal acceleration", accel(a.accel_nominal_m_s2), a.note],
            ["Source", a.source === "sgp4_bstar" ? "SGP4 B*" : a.source.replace(/_/g, " ")],
            ["From SGP4 B*", accel(a.sgp4_accel_m_s2)],
            ["From density model", accel(a.physical_accel_m_s2)],
            ["Disagreement", pct(a.model_disagreement)],
            ["Fit residual", pct(a.fit_residual)],
            rho && ["Density", `${rho.rho.toExponential(2)} kg/m³ at ${rho.alt_km.toFixed(0)} km`,
              rho.source === "learned_correction"
                ? `The app's model corrected by ${rho.log_correction >= 0 ? "+" : ""}${pct(Math.exp(rho.log_correction) - 1)}, by a network trained on Swarm satellite densities.`
                : `The app's density model. ${rho.reason ?? ""}`],
            rho && ["Density source", rho.source === "learned_correction" ? "learned correction" : "app model"],
            rho?.sigma_frac != null && ["Density error, measured", `±${pct(rho.sigma_frac)}`,
              "1σ, from Swarm densities in 2023; it covered 68% of 2024–26 orbits."],
          ]} />
        </Block>
      )}
      {budget && (
        <Block title="Shift error budget" closed right={`±${pct(budget.total_fractional)}`}>
          <KV rows={[
            ...Object.entries(budget).map(([k, v]): [string, string] => [BUDGET[k] ?? k.replace(/_/g, " "), pct(v)]),
            w && ["Space weather at start", `F10.7 ${f.num(w.at_start.f107)}, Ap ${f.num(w.at_start.ap)}`],
            w && ["Forecast days used", w.forecast_days_in_window, "Forecast days add more error than observed ones."],
          ]} />
        </Block>
      )}
    </>
  );
}

function Uplink({ id }: { id: number }) {
  const [u, setU] = useState<CampaignUplink | null>(null);
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    let live = true;
    setU(null);
    setFailed(false);
    api.campaignUplink(id).then((x) => live && setU(x)).catch(() => live && setFailed(true));
    return () => { live = false; };
  }, [id]);
  if (failed) return <Note warn>The uplink message could not be loaded.</Note>;
  if (!u) return <Spinner size={16} />;
  const { format: m, decoded: x } = u;
  return (
    <>
      <KV rows={[
        ["Format", `${m.magic} v${m.version}, ${m.bytes} bytes`, "Fixed-size little-endian records, encoded from this plan and checked by decoding them back."],
        ["Layout", `${m.header_bytes} B header + ${x.segments.length} × ${m.segment_bytes} B + CRC32`],
        ["Plan / supersedes", `${x.plan_id} / ${x.supersedes}`],
        ["Commandable area", `${x.area_min_m2} to ${x.area_max_m2} m²`],
        ["Expires", `+${(x.valid_until_s / 3600).toFixed(1)} h, then ${x.safe_area_m2} m²`, "Deadman: with no newer message the vehicle returns to its safe area."],
        ["Planned area-time", `${f.num(x.planned_area_time_m2_s)} m²·s`],
      ]} />
      <p className="oc-hex">{u.hex}</p>
    </>
  );
}

function Vehicle({ v }: { v: VehicleProperties }) {
  return (
    <Block title="Vehicle assumptions" closed right={<Tag minimal>{v.source}</Tag>}>
      <KV rows={[
        ["Class", v.vehicle_class],
        ["Mass", `${v.mass_kg} kg`],
        ["Frontal area", `${v.area_min_m2} to ${v.area_max_m2} m²`],
        ["Nominal / safe area", `${v.area_nominal_m2} / ${v.safe_area_m2} m²`],
        ["Drag range", `×${v.area_ratio_min.toFixed(1)} to ×${v.area_ratio_max.toFixed(1)}`, "Relative to the nominal area."],
        ["Drag coefficient", v.drag_coefficient],
        ["Cd·A/m, nominal", `${v.cd_area_over_mass_nominal.toFixed(4)} m²/kg`],
        ["Attitude change", `${v.slew_time_s} s`],
      ]} />
      <Note>{v.assumption_note}</Note>
    </Block>
  );
}

function Scope({ d }: { d: Stored | null }) {
  const m = d?.model_validity;
  return (
    <Block title="Scope and limits" closed>
      <Note>The orbits and the screened encounter are real. Mass and frontal areas are assumed.</Note>
      <Note>Density uses a solar-flux forecast, which cannot anticipate a geomagnetic storm. Near solar minimum the same attitude moves the asset far less.</Note>
      <Note>Drag acts along-track, where TLE positions are least certain. A plan must beat both its own error and the pair's position uncertainty. Refusing is the right answer when it cannot.</Note>
      {m && (
        <KV rows={[
          ["Altitude change", f.dist(Math.abs(m.altitude_change_km)) + (m.altitude_change_km < 0 ? " lower" : " higher")],
          ["Density scale height", km(m.scale_height_km)],
          ["Radial shift not modelled", f.dist(m.radial_term_neglected_km), m.note],
        ]} />
      )}
    </Block>
  );
}

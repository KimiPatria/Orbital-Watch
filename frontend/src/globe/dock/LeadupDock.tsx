import { Slider } from "@blueprintjs/core";
import { useEffect, useMemo, useState } from "react";
import type { ReplayDetail } from "../../api";
import { LineChart } from "../../components/LineChart";
import { checkpointIndex, lead, useReplay } from "../inspector/useReplay";
import { select, useGlobe } from "../store";
import { f, KV, Note } from "../ui";

/** How a replayed encounter looked as each new TLE arrived. Moving the slider
 * shows the whole scene as it would have been predicted at that checkpoint. */
export function LeadupDock() {
  const sel = useGlobe((s) => s.selection);
  return sel?.kind === "replay" ? <Leadup id={sel.id} asOf={sel.asOf} /> : null;
}

function Leadup({ id, asOf }: { id: string; asOf?: string }) {
  const { detail, error } = useReplay(id);
  if (detail?.points.length) return <Charts d={detail} asOf={asOf} />;
  return (
    <div className="oc-cells"><div className="cell">
      <Note warn={!!error}>
        {error ? `Replay unavailable: ${error}`
          : detail ? "No replay results yet. Run the replay from the inspector."
            : "Loading replay"}
      </Note>
    </div></div>
  );
}

const day = (leadHours: number) => -leadHours / 24;
const xFmt = (v: number) => (v > -0.05 ? "event" : `T−${Math.abs(v).toFixed(1)}d`);

function Charts({ d, asOf }: { d: ReplayDetail; asOf?: string }) {
  const { points, scenario, thresholds: th } = d;
  const selected = checkpointIndex(points, asOf);
  const [i, setI] = useState(selected);
  useEffect(() => setI(selected), [selected]);
  const p = points[Math.min(i, points.length - 1)];

  const shared = useMemo(() => ({
    yLog: true, compact: true, height: 142, xLabel: "before event", xFmt,
    annotations: [
      { x: 0, label: `actual ${scenario.outcome}`, color: "var(--status-critical)" },
      // named in the slider cell: a label here would sit on the others
      { x: day(p.lead_hours), label: "" },
    ],
  }), [scenario.outcome, p]);
  const pcSeries = useMemo(() => [{
    name: "predicted Pc", color: "var(--series-1)",
    points: points.flatMap((q) => (q.pc ? [{ x: day(q.lead_hours), y: q.pc }] : [])),
  }], [points]);
  // a one-point band draws nothing but stretches the axis, so the event label
  // clears the alert line
  const headroom = useMemo(() => [{
    name: "headroom", color: "none", points: [{ x: 0, lo: th.pc_alert, hi: 10 * th.pc_alert }],
  }], [th.pc_alert]);
  const missSeries = useMemo(() => [{
    name: "predicted miss", color: "var(--series-1)",
    points: points.map((q) => ({ x: day(q.lead_hours), y: q.miss_km })),
  }], [points]);

  return (
    <div className="oc-cells">
      <div className="cell">
        <h3>Pc predicted at each TLE update</h3>
        <LineChart {...shared} series={pcSeries} bands={headroom} yFmt={(v) => v.toExponential(1)}
          refLines={[{ y: th.pc_alert, label: `alert ${th.pc_alert.toExponential(0)}`, color: "var(--status-warning)" }]} />
      </div>
      <div className="cell">
        <h3>Miss predicted at each TLE update</h3>
        <LineChart {...shared} series={missSeries} yFmt={f.dist}
          refLines={[{ y: th.miss_alert_km, label: `alert ${th.miss_alert_km} km`, color: "var(--status-warning)" }]} />
      </div>
      <div className="cell narrow">
        <h3>Checkpoint {i + 1} of {points.length} (dotted line)</h3>
        {points.length > 1 && (
          <div style={{ padding: "0 8px" }}>
            <Slider min={0} max={points.length - 1} value={i} labelRenderer={false} onChange={setI}
              handleHtmlProps={{ "aria-label": "Replay checkpoint" }}
              onRelease={(v) => v !== selected && select({ kind: "replay", id: scenario.id, asOf: points[v].as_of }, { keepView: true })} />
          </div>
        )}
        <KV rows={[
          [f.utc(p.as_of), lead(p.lead_hours)],
          ["Pc", f.pc(p.pc)],
          ["Miss", f.dist(p.miss_km)],
          ["TLE ages", `${p.primary_age_days.toFixed(1)} d / ${p.secondary_age_days.toFixed(1)} d`,
            `Age at this checkpoint: ${scenario.primary.name} / ${scenario.secondary.name}`],
          p.sigma_primary && p.sigma_secondary && ["Along-track 1σ at TCA",
            `${f.dist(p.sigma_primary[1])} / ${f.dist(p.sigma_secondary[1])}`,
            "Modelled from TLE age. It is why Pc stays low early on, even when the miss is small."],
        ]} />
      </div>
    </div>
  );
}

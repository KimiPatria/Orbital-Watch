/** How the selected event's certified drag plan plays out over time. */
import { useMemo } from "react";
import { LineChart, type Band, type Series, type XAnnotation } from "../../components/LineChart";
import { useClock } from "../clock";
import { useGlobe } from "../store";
import { f, Note } from "../ui";

const hours = (v: number) => `+${v.toFixed(0)}h`;

export function PlanDock() {
  const campaign = useGlobe((s) => s.campaign);
  const eventSelected = useGlobe((s) => s.selection?.kind === "event");
  const now = useClock(600_000);
  const plan = campaign?.campaign;
  const timeline = plan?.status === "certified" ? plan.detail?.timeline : undefined;

  const charts = useMemo(() => {
    if (!timeline?.length) return null;
    const shift: Series[] = [
      { name: "so far", color: "var(--series-1)", points: timeline.map((p) => ({ x: p.hours, y: p.displacement_km })) },
      { name: "at TCA if stopped", color: "var(--series-2)", points: timeline.map((p) => ({ x: p.hours, y: p.final_displacement_km })) },
    ];
    const error: Band[] = [{
      name: "±1σ", color: "var(--series-2)",
      points: timeline.map((p) => ({ x: p.hours, lo: p.final_displacement_km - p.sigma_km, hi: p.final_displacement_km + p.sigma_km })),
    }];
    const pc: Series[] = [{
      name: "Pc if stopped here", color: "var(--series-1)",
      points: timeline.flatMap((p) => (p.pc_if_stopped_here ? [{ x: p.hours, y: p.pc_if_stopped_here }] : [])),
    }];
    return { shift, error, pc };
  }, [timeline]);

  if (!timeline || !charts) {
    return (
      <div className="oc-cells"><div className="cell">
        <Note>{!eventSelected ? "Select an event to see its drag plan."
          : !campaign ? "Loading drag plan." : "This event has no certified drag plan."}</Note>
      </div></div>
    );
  }

  const at = (now - Date.parse(timeline[0].t_utc)) / 3_600_000;
  const marker: XAnnotation[] = at >= 0 && at <= timeline[timeline.length - 1].hours
    ? [{ x: at, label: "scene clock" }] : [];
  const gate = plan?.detail?.thresholds?.pc_alert;
  return (
    <div className="oc-cells">
      <div className="cell">
        <h3>Planned shift, km</h3>
        <div className="legend">
          {charts.shift.map((s) => (
            <div className="item" key={s.name}><span className="swatch" style={{ background: s.color }} />{s.name}</div>
          ))}
        </div>
        <LineChart compact height={140} showLegend={false} series={charts.shift} bands={charts.error}
          annotations={marker} xLabel="hours into the plan" xFmt={hours} yFmt={(v) => v.toFixed(0)} />
      </div>
      <div className="cell">
        <h3>Pc if the plan stops here</h3>
        <LineChart compact yLog height={140} series={charts.pc}
          // same marker and x axis as the chart beside it; a label here would sit on the gate line
          annotations={marker.map((m) => ({ ...m, label: "" }))}
          refLines={gate ? [{ y: gate, label: `alert gate ${f.pc(gate)}`, color: "var(--status-warning)" }] : []}
          xLabel="hours into the plan" xFmt={hours} yFmt={f.pc} />
      </div>
    </div>
  );
}

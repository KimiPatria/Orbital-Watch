import { Tag } from "@blueprintjs/core";
import { STATIC } from "../../api";
import { DEFAULT_SYNTHETIC } from "../inspector/SyntheticInspector";
import { select, useGlobe } from "../store";
import { Block, f, Note } from "../ui";

/** .oc-ev is laid out for the virtual event list; here the rows just stack. */
const ROW = { position: "static", width: "100%", height: "auto" } as const;
const END = { justifySelf: "end" } as const;

export function ScenariosPanel() {
  const scenarios = useGlobe((s) => s.scenarios);
  const sel = useGlobe((s) => s.selection);
  const syn = sel?.kind === "synthetic" ? sel.params : DEFAULT_SYNTHETIC;

  return (
    <>
      <header><h2>Scenarios <small>{scenarios.length + (STATIC ? 0 : 1)}</small></h2></header>
      <div className="oc-scroll">
        <Block title="Historical replays" flush>
          <div style={{ padding: "0 12px 8px" }}>
            <Note>Known past events and case studies, re-run from archival TLEs through the live screening code. Not live data.</Note>
          </div>
          {scenarios.length === 0 && <div style={{ padding: "0 12px 8px" }}><Note>No replay scenarios loaded.</Note></div>}
          {scenarios.map((s) => (
            <button key={s.id} type="button" style={ROW}
              className={`oc-ev${sel?.kind === "replay" && sel.id === s.id ? " sel" : ""}`}
              onClick={() => select({ kind: "replay", id: s.id })}>
              <b>{s.title}</b>
              <Tag minimal style={END} intent={s.outcome === "collision" ? "danger" : "none"}>{s.outcome === "collision" ? s.outcome : "case study"}</Tag>
              <span>{f.utc(s.outcome_utc)}</span>
              <span className="r">{s.points ? `${s.points} checkpoints` : "not run yet"}</span>
              <span>{s.primary.name} ({s.primary.norad_id})</span>
              <span className="r">{s.window_days} d window</span>
              <span>{s.secondary.name} ({s.secondary.norad_id})</span>
            </button>
          ))}
        </Block>
        {!STATIC && <Block title="Synthetic encounter" planned flush>
          <div style={{ padding: "0 12px 8px" }}>
            <Note>A constructed pass with the miss, angle and TLE ages you set. No such object exists, so it is not a warning.</Note>
          </div>
          <button type="button" style={ROW} className={`oc-ev${sel?.kind === "synthetic" ? " sel" : ""}`}
            onClick={() => select({ kind: "synthetic", params: syn })}>
            <b>Build an encounter</b>
            <Tag minimal style={END}>constructed</Tag>
            <span>{syn.miss_m} m {syn.miss_axis} miss, {syn.crossing_deg}° crossing</span>
            <span className="r">TLEs {syn.asset_age_d} d / {syn.object_age_d} d old</span>
          </button>
        </Block>}
      </div>
    </>
  );
}

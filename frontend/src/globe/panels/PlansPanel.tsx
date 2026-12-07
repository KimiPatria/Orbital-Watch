/** Drag-avoidance plans, one row per event, and which assets can be steered. */
import { Tag } from "@blueprintjs/core";
import { useMemo } from "react";
import type { CampaignSummary } from "../../api";
import { select, useGlobe } from "../store";
import { Block, f, KV, Note, type Row } from "../ui";

const outcome = (p: CampaignSummary) => (p.status === "certified" ? "certified" : "refused");
const pcChange = (p: CampaignSummary) =>
  `planned at Pc ${f.pc(p.pc_before)}${p.pc_after == null ? "" : ` → ${f.pc(p.pc_after)}`}`;

export function PlansPanel() {
  const campaigns = useGlobe((s) => s.campaigns);
  const vehicles = useGlobe((s) => s.vehicles);
  const selected = useGlobe((s) => (s.selection?.kind === "event" ? s.selection.id : null));

  // newest first from the API, so the first plan of each group is the current one
  const groups = useMemo(() => {
    const by = new Map<number, CampaignSummary[]>();
    for (const c of campaigns) by.set(c.conjunction_id, [...(by.get(c.conjunction_id) ?? []), c]);
    return [...by.values()];
  }, [campaigns]);
  const steerable = vehicles.filter((v) => v.vehicle);
  const fixed = vehicles.filter((v) => !v.vehicle);

  return (
    <>
      <header><h2>Drag plans <small>{groups.length}</small></h2></header>
      <div className="oc-scroll">
        <Block title="Latest plan per event" planned flush>
          <table className="oc-table">
            <tbody>
              {groups.map(([p, ...older]) => [
                <tr key={p.id} tabIndex={0} className={`click${p.conjunction_id === selected ? " sel" : ""}`}
                  onClick={() => select({ kind: "event", id: p.conjunction_id })}
                  onKeyDown={(e) => e.key === "Enter" && select({ kind: "event", id: p.conjunction_id })}>
                  <td>
                    {p.asset_name ?? `#${p.asset_norad}`} / {p.object_name ?? `#${p.object_norad}`}
                    <small>TCA {f.short(p.tca)} · {pcChange(p)}</small>
                  </td>
                  <td className="r">
                    <Tag minimal intent={p.status === "certified" ? "success" : "warning"}>{outcome(p)}</Tag>
                  </td>
                </tr>,
                older.length > 0 && (
                  <tr key={`${p.id}-older`}>
                    <td colSpan={2}>
                      <details>
                        <summary>{older.length} replaced {older.length === 1 ? "plan" : "plans"}</summary>
                        <KV rows={older.map((o): Row => [`${f.short(o.planned_at)} ${outcome(o)}`, pcChange(o)])} />
                      </details>
                    </td>
                  </tr>
                ),
              ])}
            </tbody>
          </table>
          {!groups.length && (
            <div style={{ padding: "0 12px 6px" }}>
              <Note>No plans yet. The pipeline plans for every alert-level event on a steerable asset.</Note>
            </div>
          )}
        </Block>

        <Block title="Steerable assets" flush right={`${steerable.length} of ${vehicles.length}`}>
          <table className="oc-table">
            <thead><tr><th>Asset</th><th className="r">Mass</th><th className="r">Area, m²</th><th className="r">Max drag</th></tr></thead>
            <tbody>
              {steerable.map(({ norad_id, label, vehicle: v }) => v && (
                <tr key={norad_id} tabIndex={0} className="click"
                  onClick={() => select({ kind: "object", norad: norad_id })}
                  onKeyDown={(e) => e.key === "Enter" && select({ kind: "object", norad: norad_id })}>
                  <td>{label ?? `#${norad_id}`}<small>{norad_id} · {v.vehicle_class}</small></td>
                  <td className="r">{v.mass_kg} kg</td>
                  <td className="r">{v.area_min_m2}–{v.area_max_m2}</td>
                  <td className="r">×{v.area_ratio_max.toFixed(1)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <div style={{ padding: "0 12px 6px" }}>
            {steerable.length > 0 && <Note warn>Vehicle properties are assumed, not operator figures.</Note>}
            {fixed.length > 0 && (
              <Note>
                No vehicle properties, so not candidates: {fixed.map((v) => v.label ?? `#${v.norad_id}`).join(", ")}.
                Most are too massive to steer by drag, or have thrusters.
              </Note>
            )}
          </div>
        </Block>

        {steerable.length > 0 && (
          <Block title="Basis for the assumptions" closed>
            {steerable.map((v) => <Note key={v.norad_id}><b>{v.label}</b>: {v.vehicle?.assumption_note}</Note>)}
          </Block>
        )}
      </div>
    </>
  );
}

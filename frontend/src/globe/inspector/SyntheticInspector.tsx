import { Button, HTMLSelect, NumericInput } from "@blueprintjs/core";
import { useState } from "react";
import type { SyntheticParams } from "../../api";
import { select, useGlobe } from "../store";
import { Block, KV, Note, f, type Row } from "../ui";
import { UncertaintyTab } from "./UncertaintyTab";

export const DEFAULT_SYNTHETIC: SyntheticParams = {
  miss_m: 400, crossing_deg: 60, asset_age_d: 2, object_age_d: 1.5, miss_axis: "radial",
};

type NumKey = "miss_m" | "crossing_deg" | "asset_age_d" | "object_age_d";
/** key, label, step, min, max: the limits are the API's. */
const FIELDS: [NumKey, string, number, number, number][] = [
  ["miss_m", "Miss (m)", 50, 0, 50000],
  ["crossing_deg", "Crossing angle (°)", 5, 5, 175],
  ["asset_age_d", "Asset TLE age (d)", 0.5, 0, 10],
  ["object_age_d", "Secondary TLE age (d)", 0.5, 0.05, 10],
];

function Form(props: { params: SyntheticParams; builtAsset?: number; busy: boolean }) {
  const [p, setP] = useState(props.params);
  const watchlist = useGlobe((s) => s.watchlist);
  return (
    <>
      <KV rows={[
        // when the request names no asset the API picks one: show which
        ["Asset", <HTMLSelect key="a" minimal value={p.asset ?? props.builtAsset ?? ""}
          onChange={(e) => setP({ ...p, asset: Number(e.currentTarget.value) || undefined })}
          options={[{ value: "", label: "default", disabled: true },
            ...watchlist.map((w) => ({ value: w.norad_id, label: w.label ?? w.name ?? `#${w.norad_id}` }))]} />],
        // uncontrolled: a controlled number would swallow "1." while typing 1.5
        ...FIELDS.map(([key, label, step, min, max]): Row => [label,
          <NumericInput majorStepSize={null} key={key} size="small" inputSize={7} defaultValue={p[key]} min={min} max={max}
            stepSize={step} minorStepSize={0.01} clampValueOnBlur aria-label={label}
            onValueChange={(v) => Number.isFinite(v) && setP((q) => ({ ...q, [key]: v }))} />]),
        ["Miss along", <HTMLSelect key="m" minimal value={p.miss_axis} options={["radial", "lateral"]}
          onChange={(e) => setP({ ...p, miss_axis: e.currentTarget.value as SyntheticParams["miss_axis"] })} />],
      ]} />
      <Button size="small" icon="refresh" text="Rebuild scenario" loading={props.busy}
        onClick={() => select({ kind: "synthetic", params: p })} />
    </>
  );
}

export function SyntheticInspector() {
  const params = useGlobe((s) => (s.selection?.kind === "synthetic" ? s.selection.params : null));
  const synth = useGlobe((s) => s.encounter?.synthetic);
  const error = useGlobe((s) => s.encounterError);
  if (!params) return null;

  return (
    <>
      <Block title="Scenario" planned>
        <Form key={JSON.stringify(params)} params={params}
          builtAsset={synth?.asset.norad_id} busy={!synth && !error} />
        <Note>{synth?.note ?? "A real asset TLE and a constructed secondary, built on request and not stored."}</Note>
        {error && <Note warn>Could not build the scenario: {error}</Note>}
      </Block>
      {synth && (
        <Block title="Requested and achieved" planned flush>
          <table className="oc-table">
            <thead><tr><th /><th className="r">Requested</th><th className="r">Achieved</th></tr></thead>
            <tbody>
              <tr>
                <td>In-plane miss</td>
                <td className="r">{f.dist(params.miss_m / 1000)}</td>
                <td className="r">{f.dist(synth.achieved.miss_plane_m / 1000)}</td>
              </tr>
              <tr>
                <td>Crossing</td>
                <td className="r">{params.crossing_deg.toFixed(1)}°</td>
                <td className="r">{synth.achieved.crossing_deg.toFixed(1)}°</td>
              </tr>
              <tr>
                <td>TCA time</td>
                <td className="r">{f.utc(synth.requested_tca, true).slice(11)}</td>
                <td className="r">{f.utc(synth.achieved.tca, true).slice(11)}</td>
              </tr>
            </tbody>
          </table>
        </Block>
      )}
      {!error && <UncertaintyTab />}
    </>
  );
}

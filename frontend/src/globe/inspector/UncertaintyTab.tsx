import { SegmentedControl, Switch } from "@blueprintjs/core";
import type { ReactNode } from "react";
import type { UqModel, UqObject } from "../../api";
import { chi2Containment, chi3Containment, planeSigmas } from "../../components/uncertaintyScene";
import { MAX_LIVE_AGE_D, setUq, useGlobe, type UqView } from "../store";
import { Block, KV, Note, Term, f } from "../ui";

type Ready = Extract<UqModel, { available: true }>;

const CONTEXT: Record<string, string> = { catalog_graph: "catalogue graph", isolated: "no neighbours" };
const LAYERS: ["ellipsoids" | "band" | "plane" | "cloud", string, string][] = [
  ["ellipsoids", "Ellipsoids", "Each object's uncertainty, moving with it"],
  ["band", "Band shells", "Ellipsoids at the 50% and 99.7% ends of the band"],
  ["plane", "Encounter plane", "Combined 1/2/3σ rings and the hard-body circle at TCA"],
  ["cloud", "Sample cloud", "1,500 draws per object at TCA"],
];
const pct = (p: number) => `${(p * 100).toFixed(0)}%`;

/** R/S/W correlations, or "none" when the covariance is axis-aligned. */
function correlations(o: UqObject): string {
  const c = o.bands.nominal?.corr_rsw;
  if (!c) return "—";
  const v = [c.RS, c.RW, c.SW];
  return v.every((x) => Math.abs(x) < 0.005) ? "none"
    : v.map((x) => `${x < 0 ? "−" : "+"}${Math.abs(x).toFixed(2)}`).join(" ");
}

function Compare(props: { heads: [ReactNode, ReactNode]; rows: [ReactNode, ReactNode, ReactNode][] }) {
  return (
    <table className="oc-table">
      <thead><tr><th /><th className="r">{props.heads[0]}</th><th className="r">{props.heads[1]}</th></tr></thead>
      <tbody>
        {props.rows.map(([label, a, b], i) => (
          <tr key={i}><td>{label}</td><td className="r">{a}</td><td className="r">{b}</td></tr>
        ))}
      </tbody>
    </table>
  );
}

/** What the models say at closest approach, and what the 3D scene draws of it.
 * Works for screened, replayed and constructed encounters alike. */
export function UncertaintyTab() {
  const enc = useGlobe((s) => s.encounter);
  const error = useGlobe((s) => s.encounterError);
  const view = useGlobe((s) => s.uq);

  const uq = enc?.uq;
  if (!uq) {
    const failed = error ?? enc?.uqError;
    return (
      <Block title="Uncertainty">
        <Note warn={!!failed}>
          {failed ? `Uncertainty unavailable: ${failed}`
            : enc ? "Evaluating both models at TCA. The first PI-GAT query of a day takes about 10 s."
            : "Loading the encounter…"}
        </Note>
      </Block>
    );
  }

  const { v2, pigat } = uq.models;
  const model = uq.models[view.model];
  const ready = model.available ? model : null;
  const both = (label: ReactNode, cell: (m: Ready) => ReactNode): [ReactNode, ReactNode, ReactNode] =>
    [label, v2.available ? cell(v2) : "—", pigat.available ? cell(pigat) : "—"];
  const perObject = (label: string, cell: (o: UqObject) => ReactNode): [ReactNode, ReactNode, ReactNode] =>
    [label, ready && cell(ready.asset), ready && cell(ready.object)];
  const stale = ready && Math.max(ready.asset.tle_age_days, ready.object.tle_age_days) > MAX_LIVE_AGE_D;

  return (
    <>
      <Block title="Pc by model" flush>
        <Compare heads={[<Term k="v2">v2 quantile</Term>, <Term k="pigat">PI-GAT</Term>]} rows={[
          both(<Term k="pc">Pc</Term>, (m) => <b>{f.pc(m.pc)}</b>),
          both(<Term k="pc_band">Pc band</Term>, (m) => (m.pc_band ? `${f.pc(m.pc_lo)} to ${f.pc(m.pc_hi)}` : "—")),
          both(<Term k="sigma">Combined 1σ</Term>, (m) => planeSigmas(m.plane.cov_km2).map(f.dist).join(" × ")),
          both("Context", (m) => (m.context_mode ? CONTEXT[m.context_mode] ?? m.context_mode : "not used")),
        ]} />
        <div style={{ padding: "4px 12px" }}>
          <KV rows={[
            enc.source === "screening" && ["Pc on record", f.pc(uq.stored_pc),
              "The value stored with the event and shown in the header."],
            ["In-plane miss", f.dist(uq.plane.miss_plane_km)],
            ["Combined hard-body radius", f.dist(uq.hbr_km)],
          ]} />
          {!v2.available && <Note warn>v2 unavailable: {v2.reason}</Note>}
          {!pigat.available && <Note warn>PI-GAT unavailable: {pigat.reason}</Note>}
        </div>
      </Block>

      <Block title="Shown in 3D">
        <div className="oc-row">
          <SegmentedControl size="small" value={view.model}
            onValueChange={(v) => setUq({ model: v as UqView["model"] })}
            options={[
              { value: "v2", label: "v2 quantile", disabled: !v2.available },
              { value: "pigat", label: "PI-GAT", disabled: !pigat.available },
            ]} />
          <SegmentedControl size="small" value={String(view.k)}
            onValueChange={(v) => setUq({ k: Number(v) as UqView["k"] })}
            options={[1, 2, 3].map((k) => ({ value: String(k), label: `${k}σ` }))} />
          <span title="Share of a 3D Gaussian inside the ellipsoid">holds {pct(chi3Containment(view.k))} in 3D</span>
        </div>
        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "6px 12px" }}>
          {LAYERS.map(([key, label, title]) => (
            <Switch key={key} label={label} title={title} checked={view[key]} style={{ margin: 0 }}
              disabled={!ready || (key === "band" && !view.ellipsoids)}
              onChange={(e) => setUq({ [key]: e.currentTarget.checked })} />
          ))}
        </div>
      </Block>

      {ready && (
        <Block title={`Per object, ${view.model === "v2" ? "v2 quantile" : "PI-GAT"}`} flush>
          <Compare heads={["Asset", "Secondary"]} rows={[
            perObject("TLE age at TCA", (o) => `${o.tle_age_days.toFixed(2)} d`),
            perObject("1σ radial (R)", (o) => f.dist(o.bands.nominal?.sigma_rsw_km[0])),
            perObject("1σ along-track (S)", (o) => f.dist(o.bands.nominal?.sigma_rsw_km[1])),
            perObject("1σ cross-track (W)", (o) => f.dist(o.bands.nominal?.sigma_rsw_km[2])),
            perObject("ρ RS RW SW", correlations),
          ]} />
          <div style={{ padding: "0 12px 6px" }}>
            {stale && <Note warn>A TLE here is older than {MAX_LIVE_AGE_D} d, the oldest the models were fitted on.</Note>}
            <Note>
              {view.model === "v2"
                ? "Three independent widths per object, so the ellipsoid stays aligned with R, S and W."
                : "A full covariance with correlations, so the ellipsoid can tilt."}
            </Note>
          </div>
        </Block>
      )}

      <Block title="How to read the scene" closed>
        <KV rows={[
          ["Plane rings, 1/2/3σ", [1, 2, 3].map((k) => pct(chi2Containment(k))).join(" / "),
            "Share of a 2D Gaussian inside each ring. The real error has heavier tails."],
          ["Scale", "true", "The rings are kilometres across and the hard-body circle metres. Zoom in to see the circle."],
          ["Pc", "share inside the circle", "The part of the combined uncertainty that falls inside the hard-body circle. It depends on how wide and how tilted the ellipse is there."],
          ["Frame", "inertial (TEME)"],
        ]} />
      </Block>
    </>
  );
}

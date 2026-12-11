import { Button } from "@blueprintjs/core";
import { useEffect, useState, type ReactNode } from "react";
import { api, type EventManeuver, type RiskOutlook } from "../../api";
import { LineChart } from "../../components/LineChart";
import { EncounterPlane } from "../../components/EncounterPlane";
import { getState, select, useGlobe, type EventRow } from "../store";
import { Block, Figures, KV, Note, Term, f } from "../ui";

const TYPES: Record<string, string> = { PAY: "payload", "R/B": "rocket body", DEB: "debris" };
const text = (v: unknown) => (v ? String(v) : "—");

/** The screening that replaced a superseded one: same pair, same pass. */
function newerScreening(row: EventRow) {
  return getState().events.find((e) => !e.superseded && e.asset === row.asset
    && e.object === row.object && Math.abs(e.tca - row.tca) < 600_000);
}

const pcText = (logPc: number) => (logPc <= -30 ? "<1e-30" : `1e${logPc.toFixed(1)}`);

/** Where the final Pc of this pass is heading, from its warnings 2+ days out. */
function Outlook({ id }: { id: number }) {
  const [o, setO] = useState<RiskOutlook | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    let live = true;
    setO(null);
    setError(null);
    api.eventOutlook(id).then((d) => live && setO(d))
      .catch((e) => live && setError(e instanceof Error ? e.message : String(e)));
    return () => { live = false; };
  }, [id]);
  if (error) return <Block title="Pc at each TLE update"><Note warn>Not loaded: {error}</Note></Block>;
  if (!o) return null;
  const series = [{
    name: "Pc at each TLE update", color: "var(--series-1)",
    points: o.history.map((h) => ({ x: -h.time_to_tca, y: Math.max(h.log_pc, -30) })),
  }];
  // The server sends a forecast only from a model that did at least as well as the latest
  // Pc on this system's own passes (docs/risk-forecast.md). None has, so far.
  const fc = o.forecast;
  return (
    <Block title={fc ? "Risk outlook" : "Pc at each TLE update"}>
      {fc && (
        <>
          <Figures items={[
            { label: "Ends ≥ 1e-6", value: `${Math.round(fc.p_high * 100)}%`, tone: fc.called_high ? "warning" : undefined,
              hint: fc.called_high ? "called high-risk" : "chance" },
            { label: "Final Pc, likely", value: pcText(fc.final_log_pc.q50), hint: `10–90%: ${pcText(fc.final_log_pc.q10)} to ${pcText(fc.final_log_pc.q90)}` },
            { label: "Pc then", value: pcText(fc.latest_log_pc), hint: `${fc.warnings_used} update${fc.warnings_used > 1 ? "s" : ""}` },
          ]} />
          <Note>Forecast from the TLE updates up to 2 days before closest approach ({f.utc(fc.as_of)}).</Note>
        </>
      )}
      {o.history.length > 1
        ? <LineChart compact height={120} series={series} xFmt={(v) => `${v.toFixed(1)} d`} yFmt={(v) => (v <= -30 ? "<1e-30" : (10 ** v).toExponential(1))}
            refLines={[{ y: -6, label: "1e-6" }]} xLabel="days from closest approach" />
        : <Note>{o.history.length ? "One TLE update so far." : "No stored TLE update in the week before closest approach."}</Note>}
      {!fc && (
        <Note>
          Each point re-screens the pass with the TLEs in force at that update. No forecast of the final Pc is
          shown: one trained on ESA's conjunction messages did worse here than reading the latest Pc.
        </Note>
      )}
    </Block>
  );
}

/** A burn after the TLE an object was screened with makes its prediction wrong. */
function ManeuverCheck({ id, names }: { id: number; names: Record<EventManeuver["role"], string> }) {
  const [items, setItems] = useState<EventManeuver[]>([]);
  useEffect(() => {
    let live = true;
    setItems([]);
    api.eventManeuvers(id).then((d) => live && setItems(d)).catch(() => {});
    return () => { live = false; };
  }, [id]);
  const moved = items.filter((m) => m.status === "burned_after" || m.status === "unsettled");
  if (!moved.length) return null;
  return (
    <Block title="This screening may be invalid" icon="warning-sign">
      {moved.map((m) => (
        <Note warn key={m.role}>
          {names[m.role]} {m.status === "burned_after"
            ? `probably burned after the TLE used here (by ${f.utc(m.burn)}), so its predicted position is likely wrong.`
            : `probably burned shortly before the TLE used here (by ${f.utc(m.burn)}), so that TLE may not have settled yet.`}
          {" "}On satellites with known burns, {Math.round((m.real_share ?? 0) * 100)}% of alarms this strong were real.
        </Note>
      ))}
    </Block>
  );
}

export function EventOverview() {
  const detail = useGlobe((s) => s.detail);
  const tleSource = useGlobe((s) => s.encounter?.tleSource);
  const error = useGlobe((s) => s.encounterError);
  const row = useGlobe((s) => (s.detail ? s.eventById.get(s.detail.id) : undefined));
  const [showBand, setShowBand] = useState(false);

  if (!detail) {
    return (
      <Block title="Encounter">
        <Note warn={!!error}>{error ? `Event unavailable: ${error}` : "Loading the event record…"}</Note>
      </Block>
    );
  }

  const g = detail.geometry;
  const prov = g?.uncertainty_provenance;
  const newer = row?.superseded ? newerScreening(row) : undefined;
  const { asset, object, sigma_asset: sA, sigma_object: sO } = detail;
  const hasBand = detail.pc_lo != null && detail.pc_hi != null && detail.pc_hi > detail.pc_lo;

  const planeBand = g?.plane_cov_lo_km2 && g.plane_cov_hi_km2
    ? { lo: g.plane_cov_lo_km2, hi: g.plane_cov_hi_km2 } : null;

  const objects: [ReactNode, ReactNode, ReactNode][] = [
    [<Term k="tle_age">TLE age at TCA</Term>, g ? `${g.asset_tle_age_days.toFixed(1)} d` : "—", g ? `${g.object_tle_age_days.toFixed(1)} d` : "—"],
    [<Term k="sigma">1σ radial (R)</Term>, f.dist(sA?.[0]), f.dist(sO?.[0])],
    [<Term k="rsw">1σ along-track (S)</Term>, f.dist(sA?.[1]), f.dist(sO?.[1])],
    ["1σ cross-track (W)", f.dist(sA?.[2]), f.dist(sO?.[2])],
    ["NORAD", detail.asset_norad, detail.object_norad],
    ["Type", ...([asset, object].map((o) => TYPES[String(o.object_type)] ?? "unknown") as [string, string])],
    ["Country", text(asset.country), text(object.country)],
    ["Launched", text(asset.launch_date), text(object.launch_date)],
    ["RCS class", ...([asset, object].map((o) => String(o.rcs_size || "unknown").toLowerCase()) as [string, string])],
  ];
  const inspect = (label: string, norad: number) => (
    <Button size="small" variant="minimal" endIcon="chevron-right" text={label}
      title="Select this object" onClick={() => select({ kind: "object", norad })} />
  );

  return (
    <>
      <ManeuverCheck id={detail.id} names={{ asset: "The asset", object: "The secondary" }} />
      <Outlook id={detail.id} />
      <Block title="Encounter">
        <KV rows={[
          ["Pc band", hasBand ? `${f.pc(detail.pc_lo)} to ${f.pc(detail.pc_hi)}` : "not stored",
            "Pc recomputed across the calibrated error band, from the model's median to its 99.7% width."],
          ["Relative speed", `${detail.rel_speed_kms.toFixed(2)} km/s`],
          [<Term k="hbr">Combined hard-body radius</Term>, `${detail.hbr_m.toFixed(0)} m`],
          g && ["Relative position R / S / W", `${g.rel_r_rsw_km.map((v) => v.toFixed(2)).join(" / ")} km`,
            "Secondary relative to the asset at closest approach: radial, along-track, cross-track."],
          row && [<Term k="superseded">Screenings of this pass</Term>, row.screenings],
        ]} />
        {row?.cleared && (
          <Note warn>A later screening with fresher TLEs no longer finds this pass, so it is left out of the lists.</Note>
        )}
        {row?.superseded && (
          <Note warn>
            An older screening. This pass was screened again from fresher TLEs.{" "}
            {newer && <Button size="small" variant="minimal" text="Open latest"
              onClick={() => select({ kind: "event", id: newer.id })} />}
          </Note>
        )}
        {tleSource === "current" && (
          <Note warn>
            The TLEs of this screening are no longer stored. The 3D geometry is re-propagated
            from newer ones and can differ from the values here.
          </Note>
        )}
      </Block>

      {/* off by default: the 99.7% ring can be 20x the nominal one and shrink the plot to a dot */}
      <Block title="Encounter plane at TCA" right={planeBand && (
        <Button size="small" variant="minimal" active={showBand} text="Error band"
          title="Add the same encounter at the model's median and 99.7% error"
          onClick={() => setShowBand(!showBand)} />
      )}>
        {g ? (
          <>
            <EncounterPlane cov={g.plane_cov_km2} mu={g.plane_mu_km} hbrKm={g.hbr_km} size={340}
              covBand={showBand ? planeBand : null} />
            <KV rows={[
              showBand && ["Dotted rings", "median and 99.7% error", "The same encounter at each end of the calibrated band. The Pc band is this picture, integrated."],
              ["Hard-body circle", "enlarged when too small to see", "Both objects' combined radius, centred on the asset. Pc is the share of the uncertainty that falls inside it."],
              ["Uncertainty source", `${prov?.data_source.replace("_", " ") ?? "unknown"}, ${prov?.calibration?.includes("conformal") ? "calibrated" : "not calibrated"}`,
                prov?.calibration?.includes("conformal")
                  ? "On held-out objects, the stated levels contained the true error as often as they claim."
                  : prov?.notes],
            ]} />
            <Note>
              Rings are modelled from TLE age; public TLEs carry no covariance. The solid ring is the
              68.3% level, the outer ones 2× and 3× it, not Gaussian contours.
            </Note>
          </>
        ) : <Note>No geometry was stored for this event.</Note>}
      </Block>

      <Block title="Objects" flush>
        <table className="oc-table">
          <thead>
            <tr>
              <th />
              <th className="r">{inspect("Asset", detail.asset_norad)}</th>
              <th className="r">{inspect("Secondary", detail.object_norad)}</th>
            </tr>
          </thead>
          <tbody>
            {objects.map(([label, a, b], i) => (
              <tr key={i}><td>{label}</td><td className="r">{a}</td><td className="r">{b}</td></tr>
            ))}
          </tbody>
        </table>
        <div style={{ padding: "0 12px 6px" }}><Note>
          {g?.recomputed
            ? `Recalculated ${f.utc(g.recomputed.at).slice(0, 10)} from the TLEs the event was screened with. At screening: Pc ${f.pc(g.recomputed.previous.pc)}, miss ${f.dist(g.recomputed.previous.miss_km)}.`
            : "1σ values are the ones stored at screening."}
        </Note></div>
      </Block>
    </>
  );
}

/** The plain-English line above an encounter's numbers (globe/verdict.ts). */
import { useEffect, useState } from "react";
import { api, type EncounterUncertainty, type UqModel } from "../../api";
import { MAX_LIVE_AGE_D, useGlobe } from "../store";
import { planeAxes, verdict, type Verdict, type VerdictInput } from "../verdict";

/** riskBand's watch line (api.ts): not a server setting. */
const PC_WATCH = 1e-6;

function Line({ v }: { v: Verdict }) {
  return (
    <div className={`oc-verdict tone-${v.tone}`} role="status">
      <b>{v.headline}</b> {v.detail}
      {v.qualifiers.length > 0 && <ul>{v.qualifiers.map((q) => <li key={q}>{q}</li>)}</ul>}
    </div>
  );
}

const pcOf = (m: UqModel | undefined) => (m?.available ? m.pc : null);
const bothPc = (uq: EncounterUncertainty | null | undefined) =>
  uq ? { v2: pcOf(uq.models.v2), pigat: pcOf(uq.models.pigat) } : null;

/** A screened event: the stored Pc and miss, qualified by what else is known. */
export function EventVerdict({ id }: { id: number }) {
  const row = useGlobe((s) => s.eventById.get(id));
  const detail = useGlobe((s) => (s.detail?.id === id ? s.detail : null));
  const uq = useGlobe((s) => (s.encounter?.id === id ? s.encounter.uq : null));
  const th = useGlobe((s) => s.status?.thresholds);
  const [moved, setMoved] = useState(false);
  useEffect(() => {
    let live = true;
    setMoved(false);
    api.eventManeuvers(id)
      .then((ms) => live && setMoved(ms.some((m) => m.status === "burned_after" || m.status === "unsettled")))
      .catch(() => {});
    return () => { live = false; };
  }, [id]);

  const missKm = row?.missKm ?? detail?.miss_km;
  if (missKm == null || !th) return null;
  const g = detail?.geometry;
  const ages = g ? [
    { name: row?.assetName ?? String(detail!.asset_norad), days: g.asset_tle_age_days },
    { name: row?.objectName ?? String(detail!.object_norad), days: g.object_tle_age_days },
  ] : [];
  const stale = ages.filter((a) => a.days > MAX_LIVE_AGE_D).sort((a, b) => b.days - a.days)[0] ?? null;
  const input: VerdictInput = {
    pc: row?.pc ?? detail?.pc ?? null,
    pcLo: row?.pcLo ?? detail?.pc_lo, pcHi: row?.pcHi ?? detail?.pc_hi,
    missKm, pcAlert: th.pc_alert, pcWatch: PC_WATCH, missAlertKm: th.miss_alert_km,
    sigmaMajorKm: g?.plane_cov_km2 ? planeAxes(g.plane_cov_km2)[0] : null,
    modelPc: bothPc(uq),
    maneuvered: moved,
    prior: g?.uncertainty_provenance.data_source === "prior",
    staleTle: stale,
  };
  return <Line v={verdict(input)} />;
}

/** A replay checkpoint or case study: the selected model at the refined TCA. */
export function EncounterVerdict() {
  const uq = useGlobe((s) => s.encounter?.uq);
  const model = useGlobe((s) => s.uq.model);
  const th = useGlobe((s) => s.status?.thresholds);
  if (!uq || !th) return null;
  const m = uq.models[model];
  if (!m.available) return null;
  return <Line v={verdict({
    pc: m.pc, pcLo: m.pc_lo, pcHi: m.pc_hi, missKm: uq.miss_km,
    pcAlert: th.pc_alert, pcWatch: PC_WATCH, missAlertKm: th.miss_alert_km,
    sigmaMajorKm: planeAxes(m.plane.cov_km2)[0],
    modelPc: bothPc(uq),
  })} />;
}

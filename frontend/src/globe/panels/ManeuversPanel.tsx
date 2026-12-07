/** Orbit changes the maneuver detector flagged in the TLE history. */
import { useEffect, useMemo, useState } from "react";
import { InputGroup } from "@blueprintjs/core";
import { api, type Anomaly, type AnomalyModelInfo } from "../../api";
import { clock } from "../clock";
import { select, useGlobe } from "../store";
import { f, Note } from "../ui";
import { clickRow } from "./AssetsPanel";

export function ManeuversPanel() {
  const anomalies = useGlobe((s) => s.anomalies);
  const selected = useGlobe((s) => (s.selection?.kind === "object" ? s.selection.norad : null));
  const [text, setText] = useState("");
  const [model, setModel] = useState<AnomalyModelInfo | null>(null);
  useEffect(() => {
    let live = true;
    api.anomalyModel().then((m) => live && setModel(m)).catch(() => {});
    return () => { live = false; };
  }, []);

  const rows = useMemo(() => {
    const q = text.trim().toLowerCase();
    return anomalies
      .filter((a) => !q || a.name?.toLowerCase().includes(q) || String(a.norad_id).includes(q))
      .sort((a, b) => Date.parse(b.epoch) - Date.parse(a.epoch));
  }, [anomalies, text]);

  const open = (a: Anomaly) => {
    select({ kind: "object", norad: a.norad_id });
    clock.set(Date.parse(a.epoch));
  };

  return (
    <>
      <header>
        <h2>Maneuvers <small>{rows.length === anomalies.length ? rows.length : `${rows.length} of ${anomalies.length}`} flags</small></h2>
      </header>
      <div className="oc-tools">
        <InputGroup size="small" fill leftIcon="search" placeholder="Name or NORAD number"
          aria-label="Search maneuver flags" value={text} onValueChange={setText} />
        <About model={model} anomalies={anomalies} />
      </div>
      <div className="oc-scroll">
        {rows.length === 0 ? (
          <div className="oc-tools"><Note>{anomalies.length ? "No flag matches." : "No flags recorded."}</Note></div>
        ) : (
          <table className="oc-table">
            <thead><tr><th>Object</th><th>Epoch (UTC)</th><th className="r">Score</th></tr></thead>
            <tbody>
              {rows.map((a) => (
                <tr key={a.id} {...clickRow(() => open(a), a.norad_id === selected)}>
                  <td className="oc-clip">{a.name ?? `#${a.norad_id}`}<small>{a.kind ?? "unclassified"}</small></td>
                  <td style={{ whiteSpace: "nowrap" }}>{f.short(a.epoch)}</td>
                  <td className="r">{f.num(a.score, a.score < 100 ? 1 : 0)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </>
  );
}

function About({ model, anomalies }: { model: AnomalyModelInfo | null; anomalies: Anomaly[] }) {
  const op = model?.operating_point;
  const trained = model?.provenance.trained_at;
  // Each detector version has its own score scale, so flags stored before the
  // current one was trained cannot be read against its threshold.
  const older = trained
    ? anomalies.filter((a) => {
        const at = (a as Anomaly & { detected_at?: string }).detected_at;
        return at !== undefined && Date.parse(at) < Date.parse(trained);
      }).length
    : 0;
  return (
    <div>
      <Note>
        A flag is an orbit change larger than propagation error explains.
        {op && ` The threshold (${op.threshold.toFixed(1)}) is tuned on debris, which cannot maneuver: ${(op.fpr_never_maneuvers * 100).toFixed(1)}% of its TLE updates are flagged anyway.`}
      </Note>
      {older > 0 && (
        <Note warn>
          {older === anomalies.length ? "All" : older} {older === anomalies.length ? "flags" : `of ${anomalies.length} flags`} come
          from an earlier detector. Their scores use another scale and that rate does not cover them.
        </Note>
      )}
    </div>
  );
}

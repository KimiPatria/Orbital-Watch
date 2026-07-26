import { useEffect, useState } from "react";
import { api, fmt, type UncertaintyModelInfo } from "../api";
import { LineChart, type Series } from "../components/LineChart";
import { Loader } from "../components/Loader";

/** Makes the uncertainty-growth model legible: how modeled 1-sigma position
 * error grows with TLE age, per RSW component, per orbit regime. */
export function ModelExplorer() {
  const [info, setInfo] = useState<UncertaintyModelInfo | null>(null);
  const [regime, setRegime] = useState(0);

  useEffect(() => {
    api.uncertaintyModel().then(setInfo);
  }, []);

  if (!info) return <Loader label="loading model curves" />;
  const curve = info.curves[regime];

  const series: Series[] = [
    { name: "radial (R)", color: "var(--series-1)",
      points: curve.points.map((p) => ({ x: p.age_days, y: p.sigma_r_km })) },
    { name: "along-track (S)", color: "var(--series-2)",
      points: curve.points.map((p) => ({ x: p.age_days, y: p.sigma_s_km })) },
    { name: "cross-track (W)", color: "var(--series-3)",
      points: curve.points.map((p) => ({ x: p.age_days, y: p.sigma_w_km })) },
  ];

  const prov = info.provenance;
  const isPrior = prov.data_source === "prior";

  return (
    <div className="grid" style={{ gap: 16 }}>
      <div className="card">
        <h2>TLE uncertainty growth model</h2>
        <p className="sub" style={{ maxWidth: 720, lineHeight: 1.5 }}>
          Public TLEs ship no covariance, so this system <b>learns</b> how SGP4
          position error grows with TLE age by comparing each historical TLE's
          propagation against the next TLE issued for the same object. The
          resulting sigmas feed the collision-probability integral directly.
        </p>
        <table className="data" style={{ maxWidth: 560 }}>
          <tbody>
            <tr>
              <td>Artifact</td>
              <td className="mono">{prov.artifact}</td>
            </tr>
            <tr>
              <td>Source</td>
              <td>
                {isPrior ? (
                  <span className="risk-warning">⚠ physics prior — not yet trained.</span>
                ) : (
                  <span className="risk-good">● trained on TLE history</span>
                )}
              </td>
            </tr>
            <tr><td>Trained</td><td>{prov.trained_at ? fmt.date(prov.trained_at) : "—"}</td></tr>
            <tr><td>Samples</td><td>{prov.n_samples || "—"}</td></tr>
          </tbody>
        </table>
        {isPrior && (
          <p className="sub" style={{ marginTop: 8 }}>
            Accumulate TLE history (daily pipeline runs, or
            <span className="mono"> training/collect_history.py</span> with a free
            Space-Track account), then run
            <span className="mono"> training/train_uncertainty.py</span>. The live
            pipeline picks up the trained artifact automatically.
          </p>
        )}
      </div>

      <div className="card">
        <h2>Modeled 1σ position error vs TLE age</h2>
        <div style={{ display: "flex", gap: 6, marginBottom: 12, flexWrap: "wrap" }}>
          {info.curves.map((c, i) => (
            <button key={c.regime} className="run-btn"
              style={i === regime ? { borderColor: "var(--series-1)" } : undefined}
              onClick={() => setRegime(i)}>
              {c.regime}
            </button>
          ))}
        </div>
        <LineChart
          key={regime} /* remount on regime switch so the draw-in replays */
          series={series}
          yLog
          height={300}
          xLabel="TLE age (days)"
          yLabel="1σ position error (km, log)"
          xFmt={(v) => v.toFixed(1)}
          yFmt={(v) => (v >= 1 ? v.toFixed(1) + " km" : (v * 1000).toFixed(0) + " m")}
        />
        <p className="sub" style={{ marginTop: 8 }}>
          Along-track error dominates growth — drag mis-modeling accumulates in
          the direction of motion. That anisotropy is why the encounter-plane
          ellipse is elongated, and why miss distance alone under-states risk.
        </p>
      </div>
    </div>
  );
}

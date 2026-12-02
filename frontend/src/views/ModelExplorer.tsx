import { useEffect, useState } from "react";
import { api, fmt, type AnomalyModelInfo, type UncertaintyModelInfo } from "../api";
import { LineChart, type Band, type Series } from "../components/LineChart";
import { Loader } from "../components/Loader";
import { PigatSection } from "./PigatExplorer";

const COMPONENTS = [
  { key: "r", label: "radial (R)", color: "var(--series-1)" },
  { key: "s", label: "along-track (S)", color: "var(--series-2)" },
  { key: "w", label: "cross-track (W)", color: "var(--series-3)" },
] as const;

const pct = (v: number) => `${(v * 100).toFixed(1)}%`;

/** Makes the uncertainty model legible *and* checkable: how modeled position
 * error grows with TLE age, and whether the intervals it reports actually
 * contain the error as often as they claim. */
export function ModelExplorer() {
  const [info, setInfo] = useState<UncertaintyModelInfo | null>(null);
  const [anom, setAnom] = useState<AnomalyModelInfo | null>(null);
  const [regime, setRegime] = useState(0);
  const [comp, setComp] = useState<"r" | "s" | "w">("s");

  useEffect(() => {
    api.uncertaintyModel().then(setInfo);
    api.anomalyModel().then(setAnom).catch(() => setAnom(null));
  }, []);

  if (!info) return <Loader label="loading model curves" />;
  const curve = info.curves[regime];
  const prov = info.provenance;
  const isPrior = prov.data_source === "prior";
  const cal = info.calibration;

  const series: Series[] = COMPONENTS.map((c) => ({
    name: c.label,
    color: c.color,
    points: curve.points.map((p) => ({ x: p.age_days, y: p[`sigma_${c.key}_km`] })),
  }));

  // Ribbons for the selected component only: three overlapping bands would be
  // unreadable, and the point is the *shape* of one component's tail.
  const active = COMPONENTS.find((c) => c.key === comp)!;
  const bands: Band[] = cal
    ? [
        { name: "50-95.4%", color: active.color, opacity: 0.1,
          points: curve.points.map((p) => ({
            x: p.age_days, lo: p[`q0.5_${comp}_km`], hi: p[`q0.954_${comp}_km`],
          })) },
        { name: "50-68.3%", color: active.color, opacity: 0.18,
          points: curve.points.map((p) => ({
            x: p.age_days, lo: p[`q0.5_${comp}_km`], hi: p[`q0.683_${comp}_km`],
          })) },
      ]
    : [];

  const bandSeries: Series[] = cal
    ? [
        { name: "median", color: active.color,
          points: curve.points.map((p) => ({ x: p.age_days, y: p[`q0.5_${comp}_km`] })) },
        { name: "99.7%", color: "var(--text-muted)",
          points: curve.points.map((p) => ({ x: p.age_days, y: p[`q0.997_${comp}_km`] })) },
      ]
    : [];

  return (
    <div className="grid" style={{ gap: 16 }}>
      <div className="card">
        <h2>TLE uncertainty model</h2>
        <p className="sub" style={{ maxWidth: 760, lineHeight: 1.5 }}>
          Public TLEs ship no covariance, so this system <b>learns</b> how SGP4
          position error grows with TLE age by comparing each historical TLE's
          propagation against the next TLE issued for the same object. The
          resulting uncertainty feeds the collision-probability integral
          directly — so whether its intervals are honest is not a cosmetic
          question, and the charts below are how it is checked.
        </p>
        <table className="data" style={{ maxWidth: 640 }}>
          <tbody>
            <tr><td>Artifact</td><td className="mono">{prov.artifact}</td></tr>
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
            <tr>
              <td>Calibration</td>
              <td>
                {prov.calibration === "conformal" ? (
                  <span className="risk-good">
                    ● split-conformal, Mondrian by orbit regime
                  </span>
                ) : (
                  <span className="risk-warning">
                    ⚠ none — intervals carry no measured coverage guarantee
                  </span>
                )}
              </td>
            </tr>
            <tr><td>Trained</td><td>{prov.trained_at ? fmt.date(prov.trained_at) : "—"}</td></tr>
            <tr><td>Samples</td><td>{prov.n_samples ? prov.n_samples.toLocaleString() : "—"}</td></tr>
            {prov.maneuver_screening?.applied && (
              <tr>
                <td>Maneuver screening</td>
                <td>
                  {prov.maneuver_screening.n_excluded?.toLocaleString()} pairs dropped
                  {" "}({pct(prov.maneuver_screening.fraction_excluded ?? 0)}) — a pair
                  that brackets a burn measures the burn, not propagation error
                </td>
              </tr>
            )}
          </tbody>
        </table>
        {isPrior && (
          <p className="sub" style={{ marginTop: 8 }}>
            Accumulate TLE history (daily pipeline runs, or
            <span className="mono"> training/collect_history.py</span>), then run
            <span className="mono"> training/train_uncertainty.py</span>. The live
            pipeline picks up the trained artifact automatically.
          </p>
        )}
      </div>

      {/* ---------------- the reliability diagram: the whole argument ------- */}
      {cal && (
        <div className="card">
          <h2>Does a stated interval contain the error that often?</h2>
          <p className="sub" style={{ maxWidth: 760, lineHeight: 1.5 }}>
            A calibrated model sits on the diagonal: an interval claimed to hold
            68% of the time holds 68% of the time. Measured out-of-sample, on
            objects the model never saw during fitting. The previous estimator
            assumed Gaussian errors and sags below the line — its stated
            2σ interval actually contained the error{" "}
            {pct(cal.baseline_metrics[comp.toUpperCase()]["0.954"].coverage)} of the
            time rather than 95.4%.
          </p>
          <div style={{ display: "flex", gap: 6, marginBottom: 12, flexWrap: "wrap" }}>
            {COMPONENTS.map((c) => (
              <button key={c.key} className="run-btn"
                style={c.key === comp ? { borderColor: c.color } : undefined}
                onClick={() => setComp(c.key)}>
                {c.label}
              </button>
            ))}
          </div>
          <LineChart
            key={`rel-${comp}`}
            height={320}
            series={[
              { name: "perfect", color: "var(--grid)",
                points: [{ x: 0, y: 0 }, { x: 1, y: 1 }] },
              { name: "calibrated", color: "var(--series-2)",
                points: cal.reliability[comp.toUpperCase()].map((p) => ({
                  x: p.nominal, y: p.empirical })) },
              { name: "previous (Gaussian)", color: "var(--series-4, var(--text-muted))",
                points: cal.reliability[comp.toUpperCase()].map((p) => ({
                  x: p.nominal, y: p.empirical_v1 })) },
            ]}
            xLabel="stated coverage"
            yLabel="coverage actually observed"
            xFmt={(v) => pct(v)}
            yFmt={(v) => pct(v)}
          />
          <CoverageTable cal={cal} comp={comp} />
        </div>
      )}

      {/* ---------------- growth curves ------------------------------------ */}
      <div className="card">
        <h2>Modeled position error vs TLE age</h2>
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
          key={`grow-${regime}`}
          series={series}
          yLog
          height={300}
          xLabel="TLE age (days)"
          yLabel="1σ-equivalent position error (km, log)"
          xFmt={(v) => v.toFixed(1)}
          yFmt={(v) => (v >= 1 ? v.toFixed(1) + " km" : (v * 1000).toFixed(0) + " m")}
        />
        <p className="sub" style={{ marginTop: 8 }}>
          Along-track error dominates growth — drag mis-modeling accumulates in
          the direction of motion. That anisotropy is why the encounter-plane
          ellipse is elongated, and why miss distance alone under-states risk.
        </p>
      </div>

      {/* ---------------- the calibrated spread, per component -------------- */}
      {cal && (
        <div className="card">
          <h2>The error distribution, not just its width — {active.label}</h2>
          <p className="sub" style={{ maxWidth: 760, lineHeight: 1.5 }}>
            The model predicts quantiles directly rather than a single scale, so
            the spread between them is measured rather than assumed from a
            bell curve. The gap between the median and the 99.7% line is the
            tail a Gaussian would have missed.
          </p>
          <div style={{ display: "flex", gap: 6, marginBottom: 12, flexWrap: "wrap" }}>
            {COMPONENTS.map((c) => (
              <button key={c.key} className="run-btn"
                style={c.key === comp ? { borderColor: c.color } : undefined}
                onClick={() => setComp(c.key)}>
                {c.label}
              </button>
            ))}
          </div>
          <LineChart
            key={`band-${regime}-${comp}`}
            series={bandSeries}
            bands={bands}
            yLog
            height={300}
            xLabel="TLE age (days)"
            yLabel={`|${active.label} error| (km, log)`}
            xFmt={(v) => v.toFixed(1)}
            yFmt={(v) => (v >= 1 ? v.toFixed(1) + " km" : (v * 1000).toFixed(0) + " m")}
          />
        </div>
      )}

      {/* PI-GAT: the opt-in graph model, from its frozen test benchmark */}
      <PigatSection />

      {anom?.operating_point && <AnomalyCard info={anom} />}

      {cal?.rejected_models && Object.keys(cal.rejected_models).length > 0 && (
        <div className="card">
          <h2>Rejected on measurement</h2>
          <p className="sub" style={{ maxWidth: 760 }}>
            Models that were tried and did not survive contact with the data.
            Recorded because "we considered it" is worth less than why it lost.
          </p>
          <table className="data">
            <tbody>
              {Object.entries(cal.rejected_models).map(([k, v]) => (
                <tr key={k}><td className="mono">{k}</td><td>{v}</td></tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}

function CoverageTable({ cal, comp }: {
  cal: NonNullable<UncertaintyModelInfo["calibration"]>;
  comp: string;
}) {
  const key = comp.toUpperCase();
  const levels = Object.keys(cal.metrics[key]).sort((a, b) => +a - +b);
  return (
    <table className="data" style={{ marginTop: 14, maxWidth: 700 }}>
      <thead>
        <tr>
          <th>stated</th><th>calibrated</th><th>previous</th>
          <th>pinball (lower is better)</th>
        </tr>
      </thead>
      <tbody>
        {levels.map((lv) => {
          const m = cal.metrics[key][lv];
          const b = cal.baseline_metrics[key][lv];
          const good = Math.abs(m.coverage - m.target) < 0.02;
          return (
            <tr key={lv}>
              <td className="mono">{pct(+lv)}</td>
              <td className={good ? "risk-good" : undefined}>{pct(m.coverage)}</td>
              <td className="risk-warning">{pct(b.coverage)}</td>
              <td className="mono">
                {m.pinball.toFixed(4)}{" "}
                <span className="sub">vs {b.pinball.toFixed(4)}</span>
              </td>
            </tr>
          );
        })}
      </tbody>
    </table>
  );
}

/** The maneuver detector's operating point, measured against objects that
 * physically cannot maneuver. Interactive because the threshold is a policy
 * choice, and seeing the cost of moving it is the point. */
function AnomalyCard({ info }: { info: AnomalyModelInfo }) {
  const roc = info.roc ?? [];
  const [idx, setIdx] = useState(() => {
    const t = info.provenance.threshold;
    let best = 0;
    roc.forEach((p, i) => {
      if (Math.abs(p.threshold - t) < Math.abs(roc[best].threshold - t)) best = i;
    });
    return best;
  });
  if (!roc.length) return null;
  const at = roc[idx];
  const prevalence = Math.max(at.flag_rate - at.fpr, 0) / Math.max(1 - at.fpr, 1e-9);

  return (
    <div className="card">
      <h2>Maneuver detector — measured, not assumed</h2>
      <p className="sub" style={{ maxWidth: 760, lineHeight: 1.5 }}>
        There is no public maneuver log to score against, but debris and spent
        rocket bodies have no propulsion — so every flag on one is a false
        positive. That gives a real false-positive rate, and the excess flag
        rate on payloads estimates how many of them actually maneuvered.
        {" "}<b>The y axis is a flag rate over an unlabeled population, not a
        recall against known positives.</b>
      </p>
      <LineChart
        height={300}
        series={[
          // ordered by increasing false-positive rate so the curve reads
          // left to right and its end label lands in open space
          { name: "payloads flagged", color: "var(--series-2)",
            points: [...roc].reverse().map((p) => ({ x: p.fpr, y: p.flag_rate })) },
        ]}
        annotations={[{ x: at.fpr, label: "operating point", color: "var(--series-1)" }]}
        xLabel="false positives on objects that cannot maneuver"
        yLabel="payload pairs flagged"
        xFmt={pct}
        yFmt={pct}
      />
      <div style={{ marginTop: 14, maxWidth: 640 }}>
        <input type="range" min={0} max={roc.length - 1} value={idx}
          style={{ width: "100%" }}
          onChange={(e) => setIdx(+e.target.value)} />
        <table className="data" style={{ marginTop: 10 }}>
          <tbody>
            <tr><td>Threshold</td><td className="mono">{at.threshold.toFixed(2)}</td></tr>
            <tr><td>False positives (no propulsion)</td><td className="mono">{pct(at.fpr)}</td></tr>
            <tr><td>Payload pairs flagged</td><td className="mono">{pct(at.flag_rate)}</td></tr>
            <tr>
              <td>Implied maneuver prevalence</td>
              <td className="mono">{pct(prevalence)}</td>
            </tr>
          </tbody>
        </table>
        <p className="sub" style={{ marginTop: 8 }}>
          Shipped operating point:{" "}
          <span className="mono">{info.provenance.threshold}</span>, chosen at a
          target false-positive rate of{" "}
          {pct(info.provenance.target_fpr ?? 0)}. Scoring:{" "}
          <span className="mono">{info.provenance.scoring}</span>.
          {info.regimes_without_measured_fpr.length > 0 && (
            <> No debris exists in{" "}
              {info.regimes_without_measured_fpr.join(", ")}, so the threshold
              there is extrapolated rather than measured.</>
          )}
        </p>
      </div>
    </div>
  );
}

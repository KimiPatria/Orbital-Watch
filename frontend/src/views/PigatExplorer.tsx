import { Component, useEffect, useMemo, useState, type FormEvent, type ReactNode } from "react";
import {
  api, fmt, STATIC,
  type CI, type MeanStd, type PigatArm, type PigatCrossCorr, type PigatDiagnostics,
  type PigatInfo, type PigatReport,
} from "../api";
import { LineChart, type Series } from "../components/LineChart";
import { Loader } from "../components/Loader";
import { RswEllipse } from "../components/RswEllipse";
import { StatTile } from "../components/StatTile";

/** PI-GAT section of the uncertainty-model explorer.
 *
 * Everything numeric here comes from the frozen test-benchmark report
 * (`pigat_report.json`, measured once on the held-out split after every
 * selection was frozen) or, for the live NORAD panel, from the backend's
 * serving forward. Nothing is recomputed, and every derived reading
 * ("sharper", "not distinguishable") is decided from the report's own
 * confidence intervals. The exceptions are written in by hand from the
 * post-review checks (docs/pigat.md 6.0, data/training/pigat_runs/
 * review_checks.json), because the report's intervals are object-clustered
 * only: NOT_ROBUST (ablation readings), and the GEO, interval-width and
 * cross-correlation caveats. pigat_report.json itself is the frozen
 * evaluator output (its sha256 is published), so it is not edited. */

const COMP = ["R", "S", "W"] as const;
type Comp = (typeof COMP)[number];
const COMP_LABEL: Record<Comp, string> = {
  R: "radial (R)", S: "along-track (S)", W: "cross-track (W)",
};
const REGIME_ORDER = ["leo_low", "leo_mid", "leo_high", "meo", "geo"];
const GROUP_LABEL: Record<string, string> = {
  leo_low: "LEO low", leo_mid: "LEO mid", leo_high: "LEO high", meo: "MEO", geo: "GEO",
  PAY: "payload", DEB: "debris",
  empty: "no context (0 objects)", lt1k: "context < 1k objects",
  "1k_10k": "context 1k-10k", ge10k: "context >= 10k",
  _global: "all regimes",
};
const BY_LABEL: Record<string, string> = {
  by_regime: "orbit regime", by_type: "object type", by_bucket: "catalog context size",
};
const DIFF_LABEL: Record<string, string> = {
  "A4-A1": "PI-GAT vs v2 (diagonal)",
  "A4_s1-A1": "production seed vs v2",
  "A4-A2": "graph vs no graph (MLP)",
  "A4-A7": "graph context vs isolated mode",
  "A4-A5": "learned correlation vs diagonal",
  "A4-A6": "without vs with conjunction edges",
  "A4-A3": "physics loss vs none",
};

const NOMINAL = 0.954;
const pct = (v: number, d = 1) => `${(v * 100).toFixed(d)}%`;
const pp = (v: number, d = 2) => `${v >= 0 ? "+" : ""}${(v * 100).toFixed(d)}`;
const num = (v: number, d = 3) => v.toFixed(d);
const signed = (v: number, d = 3) => `${v >= 0 ? "+" : ""}${v.toFixed(d)}`;
const ciTxt = (c: CI, f: (v: number) => string) => `${f(c.point)} [${f(c.lo)}, ${f(c.hi)}]`;

function metric(a: PigatArm, key: string): MeanStd | undefined {
  return a.metrics?.[key];
}
function ms(a: PigatArm, key: string, f: (v: number) => string): string {
  const m = metric(a, key);
  if (!m) return "—";
  return a.n_seeds > 1 ? `${f(m.mean)} ± ${f(m.std)}` : f(m.mean);
}

/** Index of the reliability grid point closest to a stated level. */
function gridIndex(grid: number[], level: number): number {
  let best = 0;
  grid.forEach((g, i) => { if (Math.abs(g - level) < Math.abs(grid[best] - level)) best = i; });
  return best;
}

/** Comparisons whose log-det reading did NOT survive the post-review checks
 * (docs/pigat.md 6.0 / 6.3): with snapshot-day clustering on val the interval
 * includes zero, and for A4-A6 the seed spread is as large as the effect. The
 * report's CIs resample objects only, so for these an "excludes 0" is not a
 * finding. Only the comparisons against v2 survived. */
const NOT_ROBUST: Record<string, string> = {
  "A4-A2": "object-only CI; not robust to day clustering (gain is from 2 snapshot days)",
  "A4-A7": "object-only CI; not robust to day clustering (gain is from 2 snapshot days)",
  "A4-A5": "object-only CI; on val it survives day clustering on a paired statistic only",
  "A4-A6": "not distinguishable once seed variance is counted (A6 seed std ≈ 0.12)",
};

/** Reading of a bootstrap CI of a difference; `lowerIsBetter` for log det. */
function readCI(c: CI, what: "coverage" | "logdet", key?: string): { text: string; cls?: string } {
  if (c.lo <= 0 && c.hi >= 0) return { text: "no detectable difference" };
  if (what === "logdet") {
    const caveat = key ? NOT_ROBUST[key] : undefined;
    if (caveat) {
      return { text: `${c.hi < 0 ? "A4 sharper" : "A4 wider"} on this CI — ${caveat}` };
    }
    return c.hi < 0
      ? { text: "A4 sharper (CI excludes 0)", cls: "risk-good" }
      : { text: "A4 wider (CI excludes 0)", cls: "risk-warning" };
  }
  return c.hi < 0
    ? { text: "A4 covers less (CI excludes 0)", cls: "risk-warning" }
    : { text: "A4 covers more (CI excludes 0)" };
}

/** Where a coverage CI sits relative to the stated level. */
function coverageFlag(c: CI, level = NOMINAL): { text: string; cls?: string } {
  if (c.hi < level) return { text: "undercovers", cls: "risk-warning" };
  if (c.lo > level) return { text: "overcovers (too wide)", cls: "risk-serious" };
  return { text: "consistent" };
}

/** Keeps a failure in this opt-in section (e.g. a report from a newer schema)
 * from unmounting the rest of the explorer: React has no other boundary. */
class PigatBoundary extends Component<{ children: ReactNode }, { error: string | null }> {
  state = { error: null as string | null };
  static getDerivedStateFromError(e: Error) {
    return { error: e.message || String(e) };
  }
  render() {
    if (this.state.error) {
      return (
        <div className="card">
          <h2>PI-GAT graph model</h2>
          <p className="risk-warning">⚠ The PI-GAT section failed to render: {this.state.error}</p>
        </div>
      );
    }
    return this.props.children;
  }
}

export function PigatSection() {
  return (
    <PigatBoundary>
      <PigatSectionBody />
    </PigatBoundary>
  );
}

function PigatSectionBody() {
  const [info, setInfo] = useState<PigatInfo | null>(null);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    api.pigat().then(setInfo).catch((e: Error) => setErr(e.message));
  }, []);

  if (err) {
    return (
      <div className="card">
        <h2>PI-GAT graph model</h2>
        <p className="sub">PI-GAT explorer data unavailable ({err}).</p>
      </div>
    );
  }
  if (!info) return <Loader label="loading PI-GAT report" />;
  const rep = info.report;

  return (
    <>
      <PigatHeader info={info} />
      {rep ? (
        <>
          <AblationCard rep={rep} />
          <ReliabilityCard rep={rep} />
          <CovarianceCard rep={rep} available={info.available} />
          <CorrelationCard rep={rep} />
          <GroupCoverageCard rep={rep} />
          <DownstreamCard rep={rep} />
          <CaveatsCard rep={rep} />
        </>
      ) : (
        <div className="card">
          <h2>PI-GAT test benchmark</h2>
          <p className="sub">
            No benchmark report: {info.report_reason ?? "not available"}. It is
            produced once by <span className="mono">training/eval_pigat.py</span>{" "}
            after training is frozen.
          </p>
        </div>
      )}
    </>
  );
}

/* ------------------------------------------------------------ header -- */

function PigatHeader({ info }: { info: PigatInfo }) {
  const rep = info.report;
  const prov = info.provenance;
  const a4 = rep?.arms.find((a) => a.arm === "A4");
  const a1 = rep?.arms.find((a) => a.arm === "A1");
  const d = rep?.bootstrap.differences["A4-A1"];
  const serving = info.served_model === "pigat";

  return (
    <div className="card" id="pigat">
      <h2>PI-GAT — correlated uncertainty from the catalog graph</h2>
      <p className="sub" style={{ maxWidth: 780, lineHeight: 1.5 }}>
        A second, <b>opt-in</b> uncertainty model. A graph attention network
        reads each TLE together with the objects in its orbital shell seen in
        the 10 days before the snapshot day, and predicts a full 3×3 RSW error
        covariance (with
        correlations) instead of three independent widths; the same Mondrian
        split-conformal recipe as v2 then calibrates it per orbit regime.
        Everything below is the held-out test benchmark, run once after all
        selection was frozen — including where it does worse.
      </p>
      <div className="grid tiles" style={{ margin: "12px 0" }}>
        <div className="card stat-tile">
          <div className="label">Serving now</div>
          <div className="value" style={{ fontSize: 20 }}>
            {serving ? "PI-GAT" : "v2 quantile"}
          </div>
          <div className="hint">
            {serving
              ? "screening uses PI-GAT covariances"
              : <>default; enable with <span className="mono">{info.enable}</span></>}
          </div>
        </div>
        {rep && a4 && a1 && (
          <StatTile
            label="Joint coverage at 95.4% (test)"
            value={pct(metric(a4, "uncorrected.joint_coverage.0.954")?.mean ?? NaN, 2)}
            hint={`± ${((metric(a4, "uncorrected.joint_coverage.0.954")?.std ?? 0) * 100).toFixed(2)} pp over ${a4.n_seeds} seeds · v2-diagonal ${pct(metric(a1, "uncorrected.joint_coverage.0.954")?.mean ?? NaN, 2)}`}
          />
        )}
        {rep && d && (
          <StatTile
            label="Coverage, PI-GAT − v2 (pp)"
            value={pp(d.joint_coverage_0954.point)}
            hint={`95% CI [${pp(d.joint_coverage_0954.lo)}, ${pp(d.joint_coverage_0954.hi)}] · ${readCI(d.joint_coverage_0954, "coverage").text}`}
          />
        )}
        {rep && a4?.volume_ratio_vs_A1 && (
          <StatTile
            label="Ellipsoid volume vs v2"
            value={`${a4.volume_ratio_vs_A1.mean.toFixed(3)}×`}
            hint={`per-row median, ± ${a4.volume_ratio_vs_A1.std.toFixed(3)} over seeds; same coverage target`}
          />
        )}
      </div>
      <table className="data" style={{ maxWidth: 780 }}>
        <tbody>
          <tr>
            <td>Status</td>
            <td>
              {info.available
                ? <span className="risk-good">● artifact present and validated</span>
                : <span className="risk-warning">⚠ {info.reason}</span>}
              {" · "}setting <span className="mono">uncertainty_model={info.active_model}</span>
              {" · "}default <span className="mono">{info.default_model}</span>
              {info.fallback_reason && (
                <div className="risk-warning">requested PI-GAT, serving v2: {info.fallback_reason}</div>
              )}
            </td>
          </tr>
          <tr>
            <td>Enable</td>
            <td>
              opt-in: set <span className="mono">{info.enable}</span> and restart the
              API. Making it the default is a decision this page does not make.
            </td>
          </tr>
          {prov && (
            <>
              <tr>
                <td>Artifact</td>
                <td>
                  <span className="mono">{prov.artifact}</span> · arm{" "}
                  <span className="mono">{prov.arm}</span> seed{" "}
                  <span className="mono">{prov.seed}</span> · trained{" "}
                  {prov.trained_at ? fmt.date(prov.trained_at) : "—"}
                  {prov.n_samples ? ` · ${prov.n_samples.toLocaleString()} samples` : ""}
                </td>
              </tr>
              <tr>
                <td>Calibration</td>
                <td>
                  <span className="mono">{prov.calibration}</span> — Mondrian joint +
                  marginal conformal per regime; set{" "}
                  <span className="mono">{prov.conformal_set}</span>
                  {prov.mean_correction ? " (mean correction on)" : " (no mean correction)"};
                  context {prov.context?.enabled ? "catalog graph" : "disabled (isolated)"}
                </td>
              </tr>
              {prov.selected_by && (
                <tr><td>Selected by</td><td className="sub">{prov.selected_by}</td></tr>
              )}
            </>
          )}
          {rep && (
            <tr>
              <td>Benchmark</td>
              <td>
                split <span className="mono">{rep.provenance.split}</span>,{" "}
                {rep.provenance.rows.toLocaleString()} rows /{" "}
                {rep.provenance.objects.toLocaleString()} objects, run{" "}
                {fmt.date(rep.provenance.eval_date)} by{" "}
                <span className="mono">{rep.provenance.script}</span> ·{" "}
                {info.report_matches_artifact === true && (
                  <span className="risk-good">● describes this exact artifact (sha256)</span>
                )}
                {info.report_matches_artifact === false && (
                  <span className="risk-warning">
                    ⚠ artifact changed since the benchmark — these numbers describe a different file
                  </span>
                )}
                {info.report_matches_artifact == null && <span className="sub">artifact hash not checked</span>}
              </td>
            </tr>
          )}
        </tbody>
      </table>
    </div>
  );
}

/* ---------------------------------------------------------- ablation -- */

function AblationCard({ rep }: { rep: PigatReport }) {
  const a0 = rep.arms.find((a) => a.arm === "A0");
  const diffs = Object.keys(DIFF_LABEL).filter((k) => rep.bootstrap.differences[k]);
  return (
    <div className="card">
      <h2>Ablations — what each part buys (test split)</h2>
      <p className="sub" style={{ maxWidth: 780, lineHeight: 1.5 }}>
        Every arm is scored on the identical test rows with conformal tables
        fitted on the calibration split. Neural arms are mean ± std over three
        seeds. Coverage should sit at the stated 95.4%; at equal coverage a
        smaller log det of the calibrated 95.4% covariance (natural log of km⁶;
        the ellipsoid's volume goes as its square root) is a sharper — more
        useful — model.
      </p>
      <div style={{ overflowX: "auto" }}>
        <table className="data nowrap-mono" style={{ minWidth: 980 }}>
          <thead>
            <tr>
              <th>arm</th>
              <th>joint cov. @95.4%</th>
              <th>marginal R / S / W</th>
              <th>median log det</th>
              <th>volume vs v2</th>
              <th>median 95.4% half-width R / S / W, km</th>
              <th>NLL median</th>
              <th>RMSE S, km</th>
            </tr>
          </thead>
          <tbody>
            {rep.arms.map((a) => {
              const prod = a.arm === rep.provenance.arm;
              const marg = COMP.map((c) =>
                metric(a, `uncorrected.marginal_coverage.0.954.${c}`)?.mean);
              const hw = COMP.map((c) =>
                metric(a, `uncorrected.median_halfwidth_km.0.954.${c}`)?.mean);
              const rmseS = a.arm === "A0"
                ? a.rmse_km?.[1]
                : metric(a, "mean_correction.rmse_corrected_km.S")?.mean;
              return (
                <tr key={a.arm} style={prod ? { background: "var(--surface-2)" } : undefined}>
                  <td className="name" title={a.note ?? undefined}>
                    <b className="mono">{a.arm}</b>
                    {prod && <span className="badge" style={{ marginLeft: 6 }}>production</span>}
                    <div className="sub">{a.desc}</div>
                  </td>
                  <td className="mono">
                    {ms(a, "uncorrected.joint_coverage.0.954", (v) => pct(v, 2))}
                  </td>
                  <td className="mono">
                    {marg.every((v) => v != null) ? marg.map((v) => pct(v!, 1)).join(" / ") : "—"}
                  </td>
                  <td className="mono">{ms(a, "uncorrected.median_logdet.0.954", (v) => num(v, 2))}</td>
                  <td className="mono">
                    {a.volume_ratio_vs_A1
                      ? a.n_seeds > 1
                        ? `${a.volume_ratio_vs_A1.mean.toFixed(3)} ± ${a.volume_ratio_vs_A1.std.toFixed(3)}`
                        : a.volume_ratio_vs_A1.mean.toFixed(3)
                      : "—"}
                  </td>
                  <td className="mono">
                    {hw.every((v) => v != null)
                      ? hw.map((v) => (v! >= 10 ? v!.toFixed(1) : v!.toFixed(2))).join(" / ")
                      : "—"}
                  </td>
                  <td className="mono">{ms(a, "uncorrected.nll_anchor.median", (v) => v.toFixed(2))}</td>
                  <td className="mono">{rmseS != null ? rmseS.toFixed(1) : "—"}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <p className="sub" style={{ marginTop: 6 }}>
        A1 (v2): marginal coverage is v2's own quantiles; its half-widths,
        joint coverage, log det and NLL treat v2's nominal sigmas as a diagonal
        covariance with the same Mondrian conformal as the network arms. v2's
        own 95.4% quantiles are narrower than that diagonal version in R and S
        (W about equal): median half-widths 1.93 / 35.2 / 0.61 km R / S / W
        (eval.txt Table 3, not in this report), still wider than A4 at about
        the same marginal coverage — except on GEO, where A4 is wider
        (docs/pigat.md Table 6b).
        RMSE S is the along-track
        error after PI-GAT's learned mean correction
        {a0?.rmse_km ? <> (A0 = raw SGP4: {a0.rmse_km.map((v) => v.toFixed(1)).join(" / ")} km R / S / W)</> : null};
        the correction is off in serving by default.
      </p>

      <h2 style={{ marginTop: 18 }}>Paired differences — object-clustered bootstrap</h2>
      <p className="sub" style={{ maxWidth: 780, lineHeight: 1.5 }}>
        {rep.bootstrap.reps.toLocaleString()} resamples of whole test objects
        ({rep.bootstrap.cluster}); 95% percentile intervals. Coverage in
        percentage points, log det in natural-log units; negative = A4 sharper. The
        reading column is decided by whether the interval contains zero. These
        intervals resample objects only. Errors of different objects on the same
        snapshot day are correlated, and about 70% of test rows sit on three days,
        so the intervals are too narrow. A post-review check on the validation
        split with day clustering (docs/pigat.md 6.0) kept the gap against v2 and
        lost every ablation gap except learned correlation, and that one only on
        a paired statistic. The readings below say so.
      </p>
      <div style={{ overflowX: "auto" }}>
        <table className="data" style={{ minWidth: 820 }}>
          <thead>
            <tr>
              <th>comparison</th><th>Δ joint coverage (pp)</th><th>reading</th>
              <th>Δ median log det</th><th>reading</th>
            </tr>
          </thead>
          <tbody>
            {diffs.map((k) => {
              const d = rep.bootstrap.differences[k];
              const rc = readCI(d.joint_coverage_0954, "coverage");
              const rl = readCI(d.median_logdet_0954, "logdet", k);
              return (
                <tr key={k}>
                  <td className="name">
                    <span className="mono">{k}</span>
                    <div className="sub">{DIFF_LABEL[k]}</div>
                  </td>
                  <td className="mono">{ciTxt(d.joint_coverage_0954, (v) => pp(v))}</td>
                  <td className={rc.cls}>{rc.text}</td>
                  <td className="mono">{ciTxt(d.median_logdet_0954, (v) => signed(v, 3))}</td>
                  <td className={rl.cls}>{rl.text}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
}

/* ------------------------------------------------------- reliability -- */

function ReliabilityCard({ rep }: { rep: PigatReport }) {
  const [view, setView] = useState<"joint" | Comp>("joint");
  const [gap, setGap] = useState(true);
  const rel = rep.reliability;
  const grid = rel.grid;

  const raw: { name: string; color: string; ys: number[] }[] = view === "joint"
    ? [
        { name: "PI-GAT (conformal)", color: "var(--series-1)", ys: rel.pigat.joint },
        { name: "PI-GAT isolated", color: "var(--series-3)", ys: rel.pigat.joint_isolated },
        { name: "PI-GAT raw Gaussian", color: "var(--series-4)", ys: rel.pigat.joint_raw },
        { name: "v2 as diagonal", color: "var(--series-2)", ys: rel.v2.joint_diag },
      ]
    : [
        { name: "PI-GAT", color: "var(--series-1)", ys: rel.pigat.marginal[view] },
        { name: "v2 quantiles", color: "var(--series-2)", ys: rel.v2.marginal[view] },
      ];

  const series: Series[] = raw.map((s) => ({
    name: s.name,
    color: s.color,
    points: grid.map((g, i) => ({ x: g, y: gap ? s.ys[i] - g : s.ys[i] })),
  }));
  if (!gap) {
    series.unshift({ name: "perfect", color: "var(--grid)", points: [{ x: 0, y: 0 }, { x: 1, y: 1 }] });
  }
  const at = gridIndex(grid, NOMINAL);

  return (
    <div className="card">
      <h2>Reliability — v2 vs PI-GAT on the test split</h2>
      <p className="sub" style={{ maxWidth: 780, lineHeight: 1.5 }}>
        Stated coverage against coverage measured on{" "}
        {rep.provenance.rows.toLocaleString()} held-out rows (production seed{" "}
        <span className="mono">{rel.pigat.seed}</span>). <b>Joint</b> asks whether
        the whole 3-D error vector lands inside the stated ellipsoid — the
        quantity a covariance is for; v2 only has per-component widths, so it
        enters as a diagonal covariance with its own joint calibration. Every
        model is near the diagonal, so the default view plots the
        <i> miss</i> (observed − stated) where the differences are visible.
      </p>
      <div style={{ display: "flex", gap: 6, marginBottom: 12, flexWrap: "wrap" }}>
        {(["joint", ...COMP] as const).map((v) => (
          <button key={v} className="run-btn"
            style={v === view ? { borderColor: "var(--series-1)" } : undefined}
            onClick={() => setView(v)}>
            {v === "joint" ? "joint (3-D)" : COMP_LABEL[v]}
          </button>
        ))}
        <span style={{ width: 12 }} />
        <button className="run-btn" style={gap ? { borderColor: "var(--series-1)" } : undefined}
          onClick={() => setGap(true)}>observed − stated</button>
        <button className="run-btn" style={!gap ? { borderColor: "var(--series-1)" } : undefined}
          onClick={() => setGap(false)}>reliability curve</button>
      </div>
      <LineChart
        key={`pg-rel-${view}-${gap}`}
        height={320}
        series={series}
        refLines={gap ? [{ y: 0, label: "perfect calibration" }] : undefined}
        annotations={[{ x: grid[at], label: "95.4%" }]}
        xLabel="stated coverage"
        yLabel={gap ? "observed − stated (pp)" : "observed coverage"}
        xFmt={(v) => pct(v, 0)}
        yFmt={(v) => (gap ? pp(v, 1) : pct(v, 0))}
      />
      <p className="sub" style={{ marginTop: 8 }}>
        At stated {pct(grid[at], 2)}:{" "}
        {raw.map((s, i) => (
          <span key={s.name}>
            {i > 0 && " · "}
            <span style={{ color: s.color }}>●</span> {s.name}{" "}
            <span className="mono">{pct(s.ys[at], 2)}</span>
          </span>
        ))}
        {view === "joint" && (
          <>. The raw network Gaussian, before the conformal layer, is the
            reason that layer exists.</>
        )}
      </p>
    </div>
  );
}

/* ------------------------------------------------- covariance ellipses -- */

function CovarianceCard({ rep, available }: { rep: PigatReport; available: boolean }) {
  const [sel, setSel] = useState<number | "live">(0);
  const [norad, setNorad] = useState("");
  const [age, setAge] = useState<number | null>(null); // null = now
  const [busy, setBusy] = useState(false);
  const [live, setLive] = useState<PigatDiagnostics | null>(null);
  const [liveErr, setLiveErr] = useState<string | null>(null);

  const run = async (id: number, ageDays: number | null) => {
    if (!Number.isFinite(id) || id <= 0) {
      setLiveErr("enter a NORAD catalog number");
      return;
    }
    setSel("live");
    setBusy(true);
    setLiveErr(null);
    try {
      setLive(await api.pigatDiagnostics(id, ageDays));
    } catch (ex) {
      setLive(null);
      setLiveErr((ex as Error).message);
    } finally {
      setBusy(false);
    }
  };
  const query = (e: FormEvent) => {
    e.preventDefault();
    run(parseInt(norad, 10), age);
  };

  // Deep link: /model?norad=<id>[&age=<days>] opens straight on the live panel.
  useEffect(() => {
    const q = new URLSearchParams(window.location.search);
    const id = parseInt(q.get("norad") ?? "", 10);
    if (!available || !Number.isFinite(id)) return;
    const a = q.get("age");
    const ageDays = a != null && a !== "" && Number.isFinite(+a) ? +a : null;
    setNorad(String(id));
    setAge(ageDays);
    run(id, ageDays);
  }, [available]); // once the artifact is known to be available

  const shown = useMemo(() => {
    if (sel === "live") {
      if (!live) return null;
      const v = live.v2.nominal;
      const when = live.evaluated_at === "now"
        ? "now"
        : `at TLE epoch + ${live.diagnostics.tau_days.toFixed(2)} d`;
      return {
        title: `${live.name ?? "NORAD " + live.norad_id} (${live.norad_id}) ${when}`,
        cov: live.diagnostics.band.cov_nominal,
        v2cov: [[v[0] ** 2, 0, 0], [0, v[1] ** 2, 0], [0, 0, v[2] ** 2]],
        note: null as string | null,
      };
    }
    const ex = rep.examples[sel];
    if (!ex) return null;
    return { title: ex.label, cov: ex.pigat_cov, v2cov: ex.v2_cov_diag, note: ex.source ?? ex.rule ?? null };
  }, [sel, live, rep.examples]);

  return (
    <div className="card">
      <h2>The covariance itself — correlated vs axis-aligned</h2>
      <p className="sub" style={{ maxWidth: 780, lineHeight: 1.5 }}>
        What the collision-probability integral receives at the nominal end of
        the band. <span style={{ color: "var(--series-1)" }}>PI-GAT</span>: the
        calibrated nominal covariance (joint conformal at 68.3%), with its
        learned off-diagonal terms.{" "}
        <span style={{ color: "var(--series-2)" }}>v2</span>: its nominal 68.3%
        widths as a diagonal — no correlation by construction. Projected onto
        the along-track/radial and along-track/cross-track planes, RSW frame, km.
      </p>
      <div style={{ display: "flex", gap: 6, marginBottom: 12, flexWrap: "wrap", alignItems: "center" }}>
        {rep.examples.map((ex, i) => (
          <button key={ex.label} className="run-btn"
            style={sel === i ? { borderColor: "var(--series-1)" } : undefined}
            onClick={() => setSel(i)}>
            {ex.label}
          </button>
        ))}
        {!STATIC && <form onSubmit={query} style={{ display: "flex", gap: 6, alignItems: "center" }}>
          <input className="text-input" inputMode="numeric" placeholder="NORAD id"
            aria-label="NORAD catalog number" value={norad}
            onChange={(e) => setNorad(e.target.value.replace(/[^0-9]/g, ""))}
            style={{ width: 110 }} />
          <select className="text-input" aria-label="evaluation time" value={age ?? "now"}
            onChange={(e) => setAge(e.target.value === "now" ? null : +e.target.value)}>
            <option value="now">at now</option>
            <option value="1">TLE epoch + 1 d</option>
            <option value="3">TLE epoch + 3 d</option>
            <option value="7">TLE epoch + 7 d</option>
          </select>
          <button className="run-btn" type="submit" disabled={busy || !available}
            style={sel === "live" ? { borderColor: "var(--series-1)" } : undefined}
            title={available ? "live PI-GAT diagnostics for this object's current TLE"
              : "PI-GAT artifact not available"}>
            {busy ? "querying…" : "live query"}
          </button>
        </form>}
      </div>

      {sel === "live" && busy && (
        <p className="sub">
          Querying… the first query on a snapshot day builds that day's catalog
          graph from the database (10-30 s on a full ~18k-object catalog;
          cached afterwards, so later queries that day take milliseconds).
        </p>
      )}
      {sel === "live" && liveErr && <p className="risk-warning">⚠ {liveErr}</p>}
      {sel === "live" && live?.out_of_trained_range && (
        <p className="risk-warning" style={{ maxWidth: 780, lineHeight: 1.5 }}>
          ⚠ This TLE is {live.diagnostics.tau_days.toFixed(1)} d old at the
          evaluation time; the model was trained on ages{" "}
          {live.trained_age_days[0]}–{live.trained_age_days[1]} d, so this
          covariance is an extrapolation (and clipped at the sigma cap), not a
          calibrated estimate. Pick "TLE epoch + N d" to see the model inside
          its range.
        </p>
      )}

      {shown && (
        <>
          <div className="sub" style={{ marginBottom: 6 }}>
            <b style={{ color: "var(--text-primary)" }}>{shown.title}</b>
            {shown.note && <> — {shown.note}</>}
          </div>
          <div className="grid two-col">
            <div>
              <div className="sub" style={{ marginBottom: 4 }}>along-track × radial</div>
              <RswEllipse cov={shown.cov} v2cov={shown.v2cov} x="S" y="R" />
            </div>
            <div>
              <div className="sub" style={{ marginBottom: 4 }}>along-track × cross-track</div>
              <RswEllipse cov={shown.cov} v2cov={shown.v2cov} x="S" y="W" />
            </div>
          </div>
          <p className="sub" style={{ marginTop: 8, maxWidth: 780, lineHeight: 1.5 }}>
            Solid: 1σ-equivalent nominal ellipse; dotted: twice that. The
            vertical axis is stretched (by the factor printed on each plot) so
            the sub-km radial and cross-track widths are visible next to tens
            of km along-track. Stretching an axis preserves the correlation, so
            the tilt shows its sign and strength; the true-scale angle is in
            the caption.
          </p>
        </>
      )}
      {sel === "live" && live && <LiveDiagnostics d={live} />}
    </div>
  );
}

function LiveDiagnostics({ d }: { d: PigatDiagnostics }) {
  const g = d.diagnostics;
  const isGraph = g.mode === "catalog_graph";
  const vec = (v: number[], digits = 3) => v.map((x) => x.toFixed(digits)).join(" / ");
  return (
    <div style={{ overflowX: "auto", marginTop: 10 }}>
      <table className="data" style={{ maxWidth: 820 }}>
        <tbody>
          <tr>
            <td>Context</td>
            <td>
              <span className={isGraph ? "risk-good" : "risk-warning"}>
                {isGraph ? "●" : "⚠"} {g.mode}
              </span>{" "}
              · tables <span className="mono">{g.calibration_table}</span> /{" "}
              <span className="mono">{g.conformal_set}</span> · regime{" "}
              <span className="mono">{g.regime}</span>
              {g.isolated_reason && <div className="sub">{g.isolated_reason}</div>}
            </td>
          </tr>
          <tr>
            <td>Graph</td>
            <td>
              snapshot <span className="mono">{g.snapshot_day}</span> ·{" "}
              {g.n_neighbours} shell neighbour{g.n_neighbours === 1 ? "" : "s"} of{" "}
              {g.n_context.toLocaleString()} context objects
              {g.neighbours.length > 0 && (
                <span className="sub"> ({g.neighbours.slice(0, 10).join(", ")}
                  {g.neighbours.length > 10 ? ", …" : ""})</span>
              )}
            </td>
          </tr>
          <tr>
            <td>TLE</td>
            <td>
              epoch {fmt.date(g.tle_epoch)} · age τ{" "}
              <span className="mono">{g.tau_days.toFixed(2)}</span> d at {fmt.date(g.at)}
              {d.evaluated_at === "now" ? " (now)" : " (epoch + chosen age)"}
              {d.out_of_trained_range && (
                <span className="risk-warning">
                  {" "}· outside the trained {d.trained_age_days[0]}–{d.trained_age_days[1]} d
                </span>
              )}
            </td>
          </tr>
          <tr>
            <td>Space weather</td>
            <td>
              day <span className="mono">{g.weather.day}</span>, F10.7{" "}
              {g.weather.f107?.toFixed(1) ?? "—"}, Ap {g.weather.ap?.toFixed(0) ?? "—"}
              {g.weather.carried_days > 0 && (
                <span className="risk-warning"> · carried {g.weather.carried_days} d</span>
              )}
              {g.weather.defaulted && <span className="risk-warning"> · defaulted (no data)</span>}
            </td>
          </tr>
          <tr>
            <td>Network mean μ (km)</td>
            <td className="mono">{vec(g.mu_km)} <span className="sub">R / S / W, not applied in serving unless the mean correction is on</span></td>
          </tr>
          <tr>
            <td>Network σ (km)</td>
            <td className="mono">{vec(g.sigma_km)}</td>
          </tr>
          <tr>
            <td>Network correlation</td>
            <td className="mono">
              ρ<sub>RS</sub> {signed(g.corr[0][1], 2)} · ρ<sub>RW</sub> {signed(g.corr[0][2], 2)} ·
              ρ<sub>SW</sub> {signed(g.corr[1][2], 2)}
            </td>
          </tr>
          <tr>
            <td>Calibrated nominal σ (km)</td>
            <td className="mono">
              PI-GAT {vec(g.band.nominal)} · v2 {vec(d.v2.nominal)}
            </td>
          </tr>
          <tr>
            <td>Calibrated band σ (km)</td>
            <td className="mono">
              PI-GAT lo {vec(g.band.lo)} · hi {vec(g.band.hi)}
              <div className="sub">
                v2 lo {vec(d.v2.lo)} · hi {vec(d.v2.hi)}. "lo" is the 50% end and
                is not always narrower than nominal (docs/pigat-design.md 7.1).
              </div>
            </td>
          </tr>
          {g.dT_K != null && (
            <tr>
              <td>Drag latent ΔT</td>
              <td className="mono">{g.dT_K.toFixed(1)} K</td>
            </tr>
          )}
        </tbody>
      </table>
    </div>
  );
}

/* -------------------------------------------------------- correlation -- */

function CorrBar({ v }: { v: number }) {
  const w = Math.min(Math.abs(v), 1) * 50;
  return (
    <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
      <div style={{ position: "relative", width: 110, height: 10, background: "var(--surface-2)", borderRadius: 2 }}>
        <div style={{ position: "absolute", left: "50%", top: -2, bottom: -2, width: 1, background: "var(--baseline)" }} />
        <div style={{
          position: "absolute", top: 1, bottom: 1, borderRadius: 2,
          left: v >= 0 ? "50%" : `${50 - w}%`, width: `${w}%`,
          background: v >= 0 ? "var(--series-1)" : "var(--series-3)",
        }} />
      </div>
      <span className="mono">{signed(v, 2)}</span>
    </div>
  );
}

function CorrelationCard({ rep }: { rep: PigatReport }) {
  const regs = [...REGIME_ORDER.filter((r) => rep.correlation_by_regime[r]), "_global"]
    .filter((r) => rep.correlation_by_regime[r]);
  const cc = rep.cross_correlation;
  const kinds = [
    { key: "co_shell", label: "co-shell neighbours" },
    { key: "random_same_snapshot_regime", label: "random, same day + regime" },
    { key: "conjunction", label: "conjunction-edge pairs" },
  ];
  return (
    <div className="card">
      <h2>Learned correlation, and whether neighbours' errors move together</h2>
      <p className="sub" style={{ maxWidth: 780, lineHeight: 1.5 }}>
        <b>Within one object:</b> median correlation of the production
        network's covariance over test rows, by regime (bar scale ±1;
        <span style={{ color: "var(--series-1)" }}> blue</span> positive,
        <span style={{ color: "var(--series-3)" }}> magenta</span> negative).
        This is what the model learned, not a measured residual correlation.
      </p>
      <div style={{ overflowX: "auto" }}>
        <table className="data" style={{ maxWidth: 720 }}>
          <thead>
            <tr><th>regime</th><th>ρ RS</th><th>ρ RW</th><th>ρ SW</th><th>test rows</th></tr>
          </thead>
          <tbody>
            {regs.map((r) => {
              const c = rep.correlation_by_regime[r];
              return (
                <tr key={r}>
                  <td className="name">{GROUP_LABEL[r] ?? r}</td>
                  <td><CorrBar v={c.RS} /></td>
                  <td><CorrBar v={c.RW} /></td>
                  <td><CorrBar v={c.SW} /></td>
                  <td className="mono">
                    {c.n.toLocaleString()}
                    {c.n < 100 && <span className="risk-warning"> · few rows</span>}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      <p className="sub" style={{ maxWidth: 780, lineHeight: 1.5, marginTop: 16 }}>
        <b>Across objects</b> (the premise of a graph model): rank correlation of
        the normalised residuals of two different objects on the same snapshot
        day ({cc.normalisation}); intervals from a snapshot-day bootstrap. The
        excess column is co-shell minus random same-day, same-regime pairs.
        One day holds about a third of the co-shell pairs and half of the
        conjunction pairs, so these intervals are unreliable as well as wide.
      </p>
      <div style={{ overflowX: "auto" }}>
        <table className="data" style={{ minWidth: 820 }}>
          <thead>
            <tr>
              <th>component</th>
              {kinds.map((k) => <th key={k.key}>{k.label}</th>)}
              <th>co-shell excess</th>
            </tr>
          </thead>
          <tbody>
            {COMP.map((c) => {
              const comp = cc.components[c];
              const ex = comp["co_shell_minus_random_same_snapshot_regime_rank"] as CI | undefined;
              return (
                <tr key={c}>
                  <td className="name">{COMP_LABEL[c]}</td>
                  {kinds.map((k) => {
                    const v = comp[k.key] as PigatCrossCorr | undefined;
                    return (
                      <td key={k.key} className="mono">
                        {v ? ciTxt(v.rank, (x) => signed(x, 2)) : "—"}
                        {v && <div className="sub">n {v.n.toLocaleString()} pairs</div>}
                      </td>
                    );
                  })}
                  <td className="mono">
                    {ex ? ciTxt(ex, (x) => signed(x, 2)) : "—"}
                    {ex && (
                      <div className={ex.lo > 0 ? "risk-good" : "sub"}>
                        {ex.lo > 0 ? "excess > 0" : "not distinguishable from 0"}
                      </div>
                    )}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <p className="sub" style={{ marginTop: 6 }}>
        Pearson correlations are much smaller than the rank ones (e.g. co-shell S{" "}
        {(() => {
          const v = cc.components.S.co_shell as PigatCrossCorr | undefined;
          return v ? signed(v.pearson.point, 2) : "—";
        })()}
        ): the shared error lives in the bulk of the distribution, not in the tail.
        Pairing rows from the same day does not by itself show that the errors
        happen together. A post-review control swaps the partner's error for
        that object's own error from a day at least 3 days away. The radial and
        cross-track correlations barely change, so they reflect similar orbits
        behaving alike. Only along-track has a same-time component, and most of
        it is shared by all objects of a regime that day (docs/pigat.md 6.9,
        Table 11b).
      </p>
    </div>
  );
}

/* --------------------------------------------- coverage by subgroup -- */

function GroupCoverageCard({ rep }: { rep: PigatReport }) {
  const keys = Object.keys(rep.coverage_by_group);
  const [by, setBy] = useState(keys.includes("by_bucket") ? "by_bucket" : keys[0]);
  const groups = rep.coverage_by_group[by] ?? {};
  const order = by === "by_regime"
    ? REGIME_ORDER.filter((r) => groups[r])
    : Object.keys(groups);
  return (
    <div className="card">
      <h2>Where coverage holds and where it does not</h2>
      <p className="sub" style={{ maxWidth: 780, lineHeight: 1.5 }}>
        Joint coverage at the stated 95.4% per subgroup, production seed, with
        object-bootstrap intervals. A row is flagged when its interval excludes
        95.4%. Marginal columns are R / S / W.
      </p>
      <div style={{ display: "flex", gap: 6, marginBottom: 12, flexWrap: "wrap" }}>
        {keys.map((k) => (
          <button key={k} className="run-btn"
            style={k === by ? { borderColor: "var(--series-1)" } : undefined}
            onClick={() => setBy(k)}>
            {BY_LABEL[k] ?? k}
          </button>
        ))}
      </div>
      <div style={{ overflowX: "auto" }}>
        <table className="data" style={{ minWidth: 900 }}>
          <thead>
            <tr>
              <th>group</th><th>rows (objects)</th>
              <th>PI-GAT joint</th><th>PI-GAT isolated</th><th>v2 diagonal joint</th>
              <th>PI-GAT marginal</th><th>v2 marginal</th>
            </tr>
          </thead>
          <tbody>
            {order.map((k) => {
              const g = groups[k];
              const fp = coverageFlag(g.pigat_joint_0954);
              const fv = coverageFlag(g.v2_diag_joint_0954);
              return (
                <tr key={k}>
                  <td className="name">{GROUP_LABEL[k] ?? k}</td>
                  <td className="mono">
                    {g.n.toLocaleString()} ({g.n_objects.toLocaleString()})
                    {g.n < 100 && <div className="risk-warning">few rows</div>}
                  </td>
                  <td className="mono">
                    {ciTxt(g.pigat_joint_0954, (v) => pct(v, 1))}
                    <div className={fp.cls ?? "sub"}>{fp.text}</div>
                  </td>
                  <td className="mono">
                    {ciTxt(g.pigat_isolated_joint_0954, (v) => pct(v, 1))}
                  </td>
                  <td className="mono">
                    {ciTxt(g.v2_diag_joint_0954, (v) => pct(v, 1))}
                    <div className={fv.cls ?? "sub"}>{fv.text}</div>
                  </td>
                  <td className="mono">{g.pigat_marginal_0954.map((v) => pct(v, 1)).join(" / ")}</td>
                  <td className="mono">{g.v2_marginal_0954.map((v) => pct(v, 1)).join(" / ")}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
}

/* --------------------------------------------------------- downstream -- */

const RUN_LABEL: Record<string, string> = {
  empty_db_quantile: "v2, empty DB (backend test conditions)",
  empty_db_pigat: "PI-GAT, empty DB",
  db_copy_quantile: "v2, DB copy",
  db_copy_pigat: "PI-GAT, DB copy (catalog context)",
  db_copy_pigat_isolated: "PI-GAT, DB copy, context off",
};

function DownstreamCard({ rep }: { rep: PigatReport }) {
  const f = rep.flock;
  const rp = rep.replay;
  const ratio = rp.paired?.pc_ratio_pigat_over_v2;
  return (
    <div className="card">
      <h2>Downstream — the planner and a historical replay</h2>
      <p className="sub" style={{ maxWidth: 780, lineHeight: 1.5 }}>
        FLOCK 4G-15 ({f.event.asset}) vs {f.event.secondary}, TCA{" "}
        {fmt.date(f.event.tca)}, planned at {fmt.date(f.event.plan_now)}. The
        campaign planner certifies a drag schedule only if its displacement
        exceeds the pair's combined along-track uncertainty. This table is the
        frozen benchmark record, made when the planner still saw PI-GAT's
        marginal sigmas only (diagonal); it now scores Pc with the full
        covariance, and case (b) still certifies (docs/pigat.md 6.10).
      </p>
      <div style={{ overflowX: "auto" }}>
        <table className="data" style={{ minWidth: 860 }}>
          <thead>
            <tr>
              <th>run</th><th>context</th><th>planner σ along-track</th>
              <th>displacement</th><th>projected σ (full cov)</th><th>nominal Pc (screening band)</th><th>planner</th>
            </tr>
          </thead>
          <tbody>
            {Object.entries(f.runs).map(([k, r]) => (
              <tr key={k}>
                <td className="name">{RUN_LABEL[k] ?? k}</td>
                <td className="mono">{r.context_mode ?? "—"}</td>
                <td className="mono">{r.planner_sigma_alongtrack_combined_km.toFixed(1)} km</td>
                <td className="mono">{r.planner_displacement_km.toFixed(1)} km</td>
                <td className="mono">{r.combined_projected_km.toFixed(1)} km</td>
                <td className="mono">{fmt.pc(r.pc)}</td>
                <td className={r.planner_status === "certified" ? "risk-good" : "risk-warning"}>
                  {r.planner_status}
                  {r.failing_test && <div className="sub">{r.failing_test.replace(/_/g, " ")}</div>}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="sub" style={{ marginTop: 6, maxWidth: 780, lineHeight: 1.5 }}>
        Certified in:{" "}
        {(() => {
          const ok = Object.entries(f.runs).filter(([, r]) => r.planner_status === "certified");
          return ok.length ? ok.map(([k]) => RUN_LABEL[k] ?? k).join("; ") : "none of the runs";
        })()}
        . A narrower model certifying more is only good news if its coverage
        holds for this kind of object — see the subgroup table above. Both
        objects are in-sample for both models: FLOCK 4G-15 is a fit object
        (the demo TLE is one of its training labels) and the STARLINK is a
        validation object, so this decision is not out-of-sample. The Pc
        column is the nominal end of the screening band (PI-GAT: full
        correlated covariance); the planner's own baseline Pc uses diagonal
        sigmas and differs.
      </p>

      <h2 style={{ marginTop: 18 }}>Replay: {rp.scenario}</h2>
      <table className="data" style={{ maxWidth: 780 }}>
        <thead>
          <tr><th>model</th><th>points</th><th>peak Pc</th><th>at</th><th>context</th></tr>
        </thead>
        <tbody>
          {(["quantile", "pigat"] as const).map((k) => {
            const r = rp[k];
            return (
              <tr key={k}>
                <td className="name">{k === "quantile" ? "v2" : "PI-GAT"}</td>
                <td className="mono">{r.n_points}</td>
                <td className="mono">{fmt.pc(r.peak_pc)}</td>
                <td className="mono">{fmt.date(r.peak_at)}</td>
                <td>
                  {r.context_modes.length ? r.context_modes.join(", ") : "—"}
                  {r.weather_defaulted_all && <span className="risk-warning"> · weather defaulted</span>}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
      {ratio && (
        <p className="sub" style={{ marginTop: 6, maxWidth: 780, lineHeight: 1.5 }}>
          Per-point Pc ratio PI-GAT / v2: median{" "}
          <span className="mono">{ratio.p50.toFixed(3)}</span> (IQR{" "}
          <span className="mono">{ratio.p25.toFixed(3)}–{ratio.p75.toFixed(3)}</span>).
          2009 is far outside the training window: PI-GAT runs isolated, with
          default space weather and no previous-TLE rates, so this is an
          out-of-distribution exercise, not evidence for either model.
        </p>
      )}
    </div>
  );
}

/* ------------------------------------------------------------ caveats -- */

function CaveatsCard({ rep }: { rep: PigatReport }) {
  const items: { text: string; cls?: string }[] = [];

  // derived from the report's own intervals
  for (const [by, groups] of Object.entries(rep.coverage_by_group)) {
    for (const [k, g] of Object.entries(groups)) {
      const c = g.pigat_joint_0954;
      if (c.hi < NOMINAL) {
        items.push({
          cls: "risk-warning",
          text: `Undercovers for ${GROUP_LABEL[k] ?? k} (${BY_LABEL[by] ?? by}): joint coverage ${pct(c.point, 1)} [${pct(c.lo, 1)}, ${pct(c.hi, 1)}] at a stated 95.4%, on ${g.n.toLocaleString()} rows / ${g.n_objects} objects (v2 diagonal: ${pct(g.v2_diag_joint_0954.point, 1)}).`,
        });
      }
    }
  }
  const a4 = rep.arms.find((a) => a.arm === "A4");
  const jc = a4 && metric(a4, "uncorrected.joint_coverage.0.954");
  const vsV2 = rep.bootstrap.differences["A4-A1"];
  if (jc) {
    const where = jc.mean < NOMINAL ? "below" : "above";
    items.push({
      text: `Overall joint coverage at 95.4% is ${pct(jc.mean, 2)} ± ${(jc.std * 100).toFixed(2)} pp (A4, ${a4!.n_seeds} seeds), ${where} the stated level` +
        (vsV2 ? `; the difference from v2 is ${pp(vsV2.joint_coverage_0954.point)} pp [${pp(vsV2.joint_coverage_0954.lo)}, ${pp(vsV2.joint_coverage_0954.hi)}] — ${readCI(vsV2.joint_coverage_0954, "coverage").text}.` : "."),
    });
  }
  const phys = rep.bootstrap.differences["A4-A3"];
  if (phys) {
    const r = readCI(phys.median_logdet_0954, "logdet");
    items.push({
      cls: r.cls === "risk-good" ? undefined : "risk-warning",
      text: `Physics loss: A4 − A3 median log det ${ciTxt(phys.median_logdet_0954, (v) => signed(v, 3))} — ${r.text}.` +
        (r.cls === "risk-good" ? "" : " On this benchmark the physics term does not make the model sharper (a negative / neutral result)."),
    });
  }
  const a1 = rep.arms.find((a) => a.arm === "A1");
  const a2 = rep.arms.find((a) => a.arm === "A2");
  const ld = (a?: PigatArm) => (a ? metric(a, "uncorrected.median_logdet.0.954")?.mean : undefined);
  const [l1, l2, l4] = [ld(a1), ld(a2), ld(a4)];
  if (l1 != null && l2 != null && l4 != null && l1 !== l4) {
    items.push({
      text: `Most of the sharpening over v2 is there without any graph: the MLP arm (A2) achieves ${pct((l1 - l2) / (l1 - l4), 0)} of A4's reduction in median log det (${l1.toFixed(2)} → ${l2.toFixed(2)}, vs ${l4.toFixed(2)} for A4). Whether the graph adds the rest is not established: its gain comes from two snapshot days, on full-catalog days the edge-free mode is slightly sharper, and with day clustering the interval includes zero (docs/pigat.md 6.0, 6.3).`,
    });
  }
  items.push({
    cls: "risk-warning",
    text: "GEO: PI-GAT is less sharp than v2 there (about 2.4× the 95.4% ellipsoid volume, 40% wider along-track) and overcovers more (joint 0.984 vs 0.975). The sharpness gain is a LEO result; overall about 8% of test rows get a larger ellipsoid than v2's (docs/pigat.md Table 6b).",
  });
  items.push({
    text: "Every interval in this report resamples test objects only. Same-day errors are correlated, so they are too narrow; the coverage flags above ('undercovers', 'CI excludes 0') are object-clustered. Day-clustered test intervals were not computed, because that would need a second pass over the test split (docs/pigat.md 6.0).",
  });
  items.push({
    text: "Cross-object correlation: co-shell neighbours' errors are correlated in R and W, but the correlation persists when one object's error is taken from a day at least 3 days away — similar orbits behaving alike, not errors happening together. Only along-track shows a same-time part, and it is mostly shared by all objects of a regime that day (docs/pigat.md 6.9).",
  });
  const at = gridIndex(rep.reliability.grid, NOMINAL);
  items.push({
    text: `The raw network Gaussian, without the conformal layer, covers ${pct(rep.reliability.pigat.joint_raw[at], 1)} at a stated ${pct(rep.reliability.grid[at], 1)}: the conformal calibration is required, not cosmetic.`,
  });
  for (const lim of rep.provenance.limitations) items.push({ text: `Benchmark limitation: ${lim}.` });
  // documented integration findings (docs/pigat-design.md 7 / 7.1)
  items.push({
    cls: "risk-warning",
    text: "PI-GAT exposed a Pc bug, now fixed: pc_2d's near-deterministic shortcut returned the mass of a half-plane instead of the disk, so thin, tilted encounter ellipses got Pc ≈ 0.15 at a 20 km miss. On a full frozen-clock screening it caused every alert (123 under PI-GAT, 64 under v2); with the disk integrated directly there are none. Pc numbers in this report's downstream section predate the fix (docs/pigat.md 6.12).",
  });
  items.push({
    text: "The campaign planner now scores Pc with PI-GAT's full covariance, identical to screening's; its 'larger than the position uncertainty' test still uses the marginal along-track sigmas, which is conservative (docs/pigat.md 6.10).",
  });
  items.push({
    text: "All training and test data come from one TLE archive spanning 2026-04-17 to 2026-07-28; nothing here was measured on a different period.",
  });

  return (
    <div className="card">
      <h2>Caveats — read before enabling</h2>
      <ul style={{ margin: 0, paddingLeft: 20, maxWidth: 860, lineHeight: 1.55, fontSize: 12.5 }}>
        {items.map((it, i) => (
          <li key={i} className={it.cls} style={{ margin: "4px 0", color: it.cls ? undefined : "var(--text-secondary)" }}>
            {it.text}
          </li>
        ))}
      </ul>
    </div>
  );
}

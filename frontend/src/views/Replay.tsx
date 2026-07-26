import { useCallback, useEffect, useState } from "react";
import { api, fmt, type ReplayDetail, type ReplayScenario } from "../api";
import { EncounterPlane } from "../components/EncounterPlane";
import { LineChart } from "../components/LineChart";
import { Loader } from "../components/Loader";
import { StatTile } from "../components/StatTile";
import { usePipelineStatus } from "../ws";

/** Historical replay / backtest: archival TLEs re-run through the unchanged
 * live screening chain. Deliberately styled as an *archive* view (amber
 * accents, REPLAY chip on every panel) so it can never be mistaken for the
 * live monitoring surfaces. */
export function ReplayView() {
  const [scenarios, setScenarios] = useState<ReplayScenario[] | null>(null);
  const [selected, setSelected] = useState<string | null>(null);
  const [detail, setDetail] = useState<ReplayDetail | null>(null);
  const [starting, setStarting] = useState(false);
  const live = usePipelineStatus();

  useEffect(() => {
    api.replayScenarios().then((s) => {
      setScenarios(s);
      if (s.length && !selected) setSelected(s[0].id);
    });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const loadDetail = useCallback(() => {
    if (selected) api.replayDetail(selected).then(setDetail);
  }, [selected]);
  useEffect(loadDetail, [loadDetail]);

  // the replay worker publishes on the same bus as the pipeline; when it
  // goes idle, pick up the freshly stored results
  const replaying = live?.stage === "replay" || detail?.running || starting;
  useEffect(() => {
    if (live?.stage === "idle") {
      setStarting(false);
      loadDetail();
    }
  }, [live?.at, live?.stage, loadDetail]);

  const run = async () => {
    if (!selected) return;
    setStarting(true);
    const res = await api.runReplay(selected);
    if (!res.ok) setStarting(false);
  };

  if (!scenarios) return <Loader label="loading replay scenarios" />;

  const sc = detail?.scenario ?? scenarios.find((s) => s.id === selected) ?? null;
  const points = detail?.points ?? [];
  const final = detail?.final ?? null;
  const hasResults = points.length > 0;

  // x axis: days before the real event (negative → 0 at impact)
  const days = (leadHours: number) => -leadHours / 24;
  const xFmt = (v: number) => (v > -0.05 ? "impact" : `T−${Math.abs(v).toFixed(0)}d`);
  const collisionMark = [{
    x: 0,
    label: `actual ${sc?.outcome ?? "event"}`,
    color: "var(--status-critical)",
  }];

  const tcaErrorS = final && sc
    ? Math.abs((Date.parse(final.tca) - Date.parse(sc.outcome_utc)) / 1000)
    : null;
  const flagged = detail?.first_flagged ?? null;

  return (
    <div className="grid replay-scope" style={{ gap: 16 }}>
      {/* ---- archive banner: what this is, and what it is not ---- */}
      <div className="card replay-banner">
        <div className="replay-banner-head">
          <span className="replay-chip beacon">◉ HISTORICAL REPLAY</span>
          <span className="replay-chip dim">data_source: historical_replay</span>
          <div className="spacer" />
          <button className="run-btn" onClick={run} disabled={!selected || !!replaying}>
            {replaying ? "Replaying…" : hasResults ? "Re-run replay" : "Run replay"}
          </button>
        </div>
        <h1>Backtest against a known event</h1>
        <p className="sub" style={{ maxWidth: 760, lineHeight: 1.5 }}>
          Archival Space-Track TLEs are fed through the <b>unchanged</b> live
          screening chain — same propagation, same frozen uncertainty model,
          same Pc integral — at every point a new TLE became available in the
          lead-up window. Nothing here is live data, and nothing was retrained
          on the historical archive.
        </p>
        {replaying && (
          <div className="replay-progress mono">
            ▸ {live?.stage === "replay" ? live.message : "starting replay worker…"}
          </div>
        )}
      </div>

      {/* ---- scenario picker (one preset today, built to hold more) ---- */}
      <div className="grid tiles">
        {scenarios.map((s) => (
          <button key={s.id}
            className={`card replay-scenario${s.id === selected ? " selected" : ""}`}
            onClick={() => setSelected(s.id)}>
            <div className="replay-scenario-title">{s.title}</div>
            <div className="sub">
              {s.primary.name} ({s.primary.norad_id}) vs {s.secondary.name} ({s.secondary.norad_id})
            </div>
            <div className="sub mono">{fmt.date(s.outcome_utc)}</div>
            <span className={`badge replay-outcome ${s.outcome === "collision" ? "risk-critical" : ""}`}>
              ▲ {s.outcome.toUpperCase()}
            </span>
          </button>
        ))}
      </div>

      {sc && !hasResults && (
        <div className="card">
          <h2>No replay results yet</h2>
          <p className="sub" style={{ maxWidth: 720, lineHeight: 1.5 }}>
            Run the replay to pull the archival TLE set ({sc.window_days} days of
            Space-Track GP history for both objects — served from the local cache
            in <span className="mono">data/replay/</span> when present, so no
            account or network is needed after the first fetch) and screen every
            TLE update through the live pipeline code.
          </p>
          {replaying ? <Loader label="replaying archival window" /> : null}
        </div>
      )}

      {sc && hasResults && (
        <>
          {/* ---- verdict tiles ---- */}
          <div className="grid tiles">
            <StatTile label="Would it have flagged?"
              value={flagged ? `T−${(flagged.lead_hours / 24).toFixed(1)} d` : "no"}
              hint={flagged
                ? `first alert-gate crossing (Pc ≥ ${detail!.thresholds.pc_alert.toExponential(0)} or miss ≤ ${detail!.thresholds.miss_alert_km} km)`
                : "alert gate never crossed in the window"} />
            <StatTile label="Final Pc estimate" value={fmt.pc(final?.pc)}
              hint={final ? `at last TLE update, T−${final.lead_hours.toFixed(0)} h` : undefined} />
            <StatTile label="Final miss estimate"
              value={final ? `${final.miss_km.toFixed(2)} km` : "—"}
              hint={`actual outcome: ${sc.outcome}`} />
            <StatTile label="Predicted TCA error"
              value={tcaErrorS != null ? `${tcaErrorS.toFixed(0)} s` : "—"}
              hint={`vs actual ${fmt.date(sc.outcome_utc)}`} />
            <StatTile label="TLE updates replayed" value={String(points.length)}
              hint={`${sc.cached_tles.primary}+${sc.cached_tles.secondary} archival TLEs · ${sc.window_days}-day window`} />
          </div>

          {/* ---- the two lead-up charts ---- */}
          <div className="grid two-col">
            <div className="card">
              <h2>Collision probability over the lead-up</h2>
              <LineChart
                yLog
                height={280}
                series={[{
                  name: "predicted Pc",
                  color: "var(--series-1)",
                  points: points
                    .filter((p) => (p.pc ?? 0) > 0)
                    .map((p) => ({ x: days(p.lead_hours), y: p.pc as number })),
                }]}
                annotations={collisionMark}
                refLines={[{
                  y: detail!.thresholds.pc_alert,
                  label: `alert gate Pc ${detail!.thresholds.pc_alert.toExponential(0)}`,
                  color: "var(--status-warning)",
                }]}
                xLabel="days to impact"
                yLabel="Pc (log)"
                xFmt={xFmt}
                yFmt={(v) => v.toExponential(1)}
              />
              <p className="sub" style={{ marginTop: 8 }}>
                Each point is the Pc the pipeline would have reported the moment
                a new TLE arrived. Pc sharpens as TLEs freshen and the modeled
                uncertainty shrinks around a sub-kilometre miss.
              </p>
            </div>
            <div className="card">
              <h2>Predicted miss distance over the lead-up</h2>
              <LineChart
                yLog
                height={280}
                series={[{
                  name: "predicted miss",
                  color: "var(--series-1)",
                  points: points.map((p) => ({ x: days(p.lead_hours), y: p.miss_km })),
                }]}
                annotations={collisionMark}
                refLines={[{
                  y: detail!.thresholds.miss_alert_km,
                  label: `alert gate ${detail!.thresholds.miss_alert_km} km`,
                  color: "var(--status-warning)",
                }]}
                xLabel="days to impact"
                yLabel="miss distance (km, log)"
                xFmt={xFmt}
                yFmt={(v) => (v >= 1 ? `${v.toFixed(v < 10 ? 1 : 0)} km` : `${(v * 1000).toFixed(0)} m`)}
              />
              <p className="sub" style={{ marginTop: 8 }}>
                The actual outcome — collision, i.e. a miss smaller than the
                combined body size — sits below anything a TLE-grade estimate
                can resolve; the alert gate exists precisely for that gap.
              </p>
            </div>
          </div>

          {/* ---- final geometry + maneuver check ---- */}
          <div className="grid two-col">
            <div className="card">
              <h2>Encounter plane at the final pre-event estimate</h2>
              {final?.geometry ? (
                <>
                  <EncounterPlane
                    cov={final.geometry.plane_cov_km2}
                    mu={final.geometry.plane_mu_km}
                    hbrKm={final.geometry.hbr_km}
                  />
                  <p className="sub" style={{ marginTop: 10 }}>
                    Geometry from the last TLE pair before the event
                    (asset TLE {final.geometry.asset_tle_age_days.toFixed(1)} d /
                    secondary {final.geometry.object_tle_age_days.toFixed(1)} d old at TCA).
                    The real pass ended inside the hard-body circle.
                  </p>
                </>
              ) : (
                <div className="empty">No final geometry stored.</div>
              )}
            </div>

            <div className="grid" style={{ alignContent: "start" }}>
              <div className="card">
                <h2>Maneuver check (frozen detector)</h2>
                <table className="data"><tbody>
                  {detail!.anomaly_scan.map((a) => (
                    <tr key={a.norad_id}>
                      <td className="name">{a.name}</td>
                      <td>{a.pairs_scored} TLE pairs</td>
                      <td>
                        {a.flags.length === 0 ? (
                          <span className="risk-good">● no maneuver flagged</span>
                        ) : (
                          <span className="risk-serious">◆ {a.flags.length} flagged</span>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody></table>
                <p className="sub" style={{ marginTop: 8 }}>
                  The maneuver detector saw no orbit changes in either object's
                  lead-up TLEs — the collision geometry was set weeks in advance,
                  and neither object evaded.
                </p>
              </div>

              <div className="card">
                <h2>What happened</h2>
                <p className="sub" style={{ lineHeight: 1.55 }}>{sc.outcome_note}</p>
                <table className="data"><tbody>
                  <tr><td>Event (UTC)</td><td>{fmt.date(sc.outcome_utc)}</td></tr>
                  <tr><td>Relative speed</td><td>{final ? `${final.rel_speed_kms.toFixed(2)} km/s` : "—"}</td></tr>
                  <tr><td>Archive source</td><td className="mono">Space-Track GP history</td></tr>
                  <tr><td>Data tag</td><td className="mono">{detail!.data_source}</td></tr>
                </tbody></table>
              </div>
            </div>
          </div>

          {/* ---- honest scope note ---- */}
          <div className="card replay-note">
            <h2>What this backtest does — and doesn't — show</h2>
            <p className="sub" style={{ maxWidth: 820, lineHeight: 1.6 }}>
              This view demonstrates the pipeline's <b>methodology</b> on a known
              historical case: fed only the public TLEs available at the time,
              the same code that screens the live catalog converges on the real
              encounter and crosses its alert gate before the event. It is{" "}
              <b>not</b> a claim that this system existed in 2009, nor that
              TLE-grade screening alone would have been operationally decisive —
              conjunction assessment then and now relies on higher-precision
              special-perturbation ephemerides and object-specific covariances
              that public TLEs don't carry. Miss estimates here are
              TLE-grade (~1 km scale) and the uncertainty is modeled, not tracked.
            </p>
          </div>
        </>
      )}
    </div>
  );
}

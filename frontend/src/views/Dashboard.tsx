import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { api, fmt, riskBand, type Conjunction, type Status, type WatchlistAsset } from "../api";
import { Sparkline } from "../components/Sparkline";
import { StatTile } from "../components/StatTile";
import { usePipelineStatus } from "../ws";

export function Dashboard() {
  const [status, setStatus] = useState<Status | null>(null);
  const [assets, setAssets] = useState<WatchlistAsset[]>([]);
  const [events, setEvents] = useState<Conjunction[]>([]);
  const [error, setError] = useState<string | null>(null);
  const live = usePipelineStatus();

  const load = () => {
    api.status().then(setStatus).catch((e) => setError(String(e)));
    api.watchlist().then(setAssets).catch(() => {});
    api.conjunctions("upcoming=true&limit=40").then(setEvents).catch(() => {});
  };
  useEffect(load, []);
  // refresh when the pipeline goes idle
  useEffect(() => {
    if (live?.stage === "idle") load();
  }, [live?.at]);

  if (error) {
    return (
      <div className="empty">
        Backend unreachable ({error}).<br />
        Start it with <code className="mono">uvicorn app.main:app --port 8010</code> in backend/.
      </div>
    );
  }

  const alerts = events.filter((e) => riskBand(e.pc, e.miss_km).label === "ALERT");

  return (
    <div className="grid" style={{ gap: 16 }}>
      <div className="grid tiles">
        <StatTile label="Catalog objects" value={status ? String(status.catalog_size) : "…"}
          hint={status?.last_ingest ? `ingested ${fmt.date(status.last_ingest)}` : undefined} />
        <StatTile label="Watchlist assets" value={status ? String(status.watchlist_size) : "…"} />
        <StatTile label="Upcoming events" value={String(events.length)}
          hint={`within ${status?.thresholds.screen_km ?? "—"} km, next ${status?.thresholds.horizon_days ?? "—"} d`} />
        <StatTile label="Active alerts" value={String(alerts.length)}
          hint={`Pc ≥ ${status ? status.thresholds.pc_alert.toExponential(0) : "—"} or miss ≤ ${status?.thresholds.miss_alert_km ?? "—"} km`} />
        <StatTile label="LLM briefings today"
          value={status ? `${status.llm.calls_today} / ${status.llm.daily_cap}` : "…"}
          hint={status ? `${status.llm.model}${status.llm.enabled ? "" : " (disabled)"}` : undefined} />
        <StatTile label="Uncertainty model"
          value={status ? status.models.uncertainty.data_source : "…"}
          hint={status?.models.uncertainty.trained_at
            ? `trained ${fmt.date(status.models.uncertainty.trained_at)} · ${status.models.uncertainty.n_samples} samples`
            : "physics prior — train to replace"} />
      </div>

      <div className="card">
        <h2>Watchlist</h2>
        {assets.length === 0 ? (
          <div className="empty">No assets yet — run the pipeline to seed and screen.</div>
        ) : (
          <div style={{ overflowX: "auto" }}>
            <table className="data">
              <thead>
                <tr>
                  <th>Asset</th><th>NORAD</th><th>Orbit</th><th>TLE age</th>
                  <th>Events</th><th>Max Pc</th><th>Min miss</th>
                  <th>14-day Pc trend</th>
                </tr>
              </thead>
              <tbody>
                {assets.map((a) => {
                  const band = riskBand(a.upcoming_max_pc, a.upcoming_min_miss_km ?? 1e9);
                  const ageDays = a.tle_epoch
                    ? (Date.now() - Date.parse(a.tle_epoch)) / 86400000
                    : null;
                  return (
                    <tr key={a.norad_id}>
                      <td className="name">
                        <span className={band.cls} title={band.label}>{band.icon}</span>{" "}
                        {a.name || a.label || a.norad_id}
                      </td>
                      <td>{a.norad_id}</td>
                      <td>
                        {a.perigee_km != null
                          ? `${Math.round(a.perigee_km)}×${Math.round(a.apogee_km ?? 0)} km · ${a.inclination?.toFixed(1)}°`
                          : "—"}
                      </td>
                      <td>{ageDays != null ? `${ageDays.toFixed(1)} d` : "—"}</td>
                      <td>{a.upcoming_events}</td>
                      <td>{fmt.pc(a.upcoming_max_pc)}</td>
                      <td>{a.upcoming_min_miss_km != null ? `${fmt.km(a.upcoming_min_miss_km)} km` : "—"}</td>
                      <td>
                        <Sparkline
                          log
                          values={a.pc_trend.map((p) => p.max_pc)}
                          title={`daily max Pc, last 14 days (${a.pc_trend.length} days with events)`}
                        />
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>

      <div className="card">
        <h2>Upcoming conjunctions (ranked by Pc)</h2>
        {events.length === 0 ? (
          <div className="empty">No upcoming events — run the pipeline.</div>
        ) : (
          <div style={{ overflowX: "auto" }}>
            <table className="data">
              <thead>
                <tr>
                  <th>Risk</th><th>TCA (UTC)</th><th>Asset</th><th>Secondary</th>
                  <th>Type</th><th>Miss</th><th>Rel speed</th><th>Pc</th><th></th>
                </tr>
              </thead>
              <tbody>
                {events.map((e) => {
                  const band = riskBand(e.pc, e.miss_km);
                  return (
                    <tr key={e.id}>
                      <td><span className={band.cls}>{band.icon} {band.label}</span></td>
                      <td>{fmt.date(e.tca)}</td>
                      <td className="name">{e.asset_name || e.asset_norad}</td>
                      <td className="name">{e.object_name || e.object_norad}</td>
                      <td>{e.object_type || "?"}</td>
                      <td>{fmt.km(e.miss_km)} km</td>
                      <td>{fmt.km(e.rel_speed_kms, 1)} km/s</td>
                      <td>{fmt.pc(e.pc)}</td>
                      <td><Link to={`/conjunctions/${e.id}`}>geometry →</Link></td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}

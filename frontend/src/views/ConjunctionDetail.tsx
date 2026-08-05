import { useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { api, fmt, riskBand, type ConjunctionDetail } from "../api";
import { EncounterPlane } from "../components/EncounterPlane";
import { Loader } from "../components/Loader";
import { Markdown } from "../components/Markdown";

export function ConjunctionDetailView() {
  const { id } = useParams();
  const [ev, setEv] = useState<ConjunctionDetail | null>(null);
  const [briefingMd, setBriefingMd] = useState<string | null>(null);
  const [generating, setGenerating] = useState(false);

  useEffect(() => {
    if (!id) return;
    api.conjunction(Number(id)).then((d) => {
      setEv(d);
      if (d.briefing) {
        api.briefing(d.briefing.id).then((b) => setBriefingMd(b.content_md)).catch(() => {});
      }
    });
  }, [id]);

  if (!ev) return <Loader label="loading event geometry" />;
  const band = riskBand(ev.pc, ev.miss_km);
  const g = ev.geometry;

  const makeBriefing = async () => {
    setGenerating(true);
    try {
      const b = await api.forceBriefing(ev.id);
      setBriefingMd(b.content_md);
    } finally {
      setGenerating(false);
    }
  };

  return (
    <div className="grid" style={{ gap: 16 }}>
      <div>
        <Link to="/">← dashboard</Link>
        <h1 style={{ margin: "8px 0 2px", fontSize: 20 }}>
          <span className={band.cls}>{band.icon} {band.label}</span>{" "}
          {ev.asset_name || ev.asset_norad} vs {ev.object_name || ev.object_norad}
        </h1>
        <div className="muted">TCA {fmt.date(ev.tca)} · event #{ev.id}</div>
      </div>

      <div className="grid two-col">
        <div className="card">
          <h2>Encounter plane</h2>
          {g ? (
            <>
              <EncounterPlane cov={g.plane_cov_km2} mu={g.plane_mu_km} hbrKm={g.hbr_km}
                covBand={g.plane_cov_lo_km2 && g.plane_cov_hi_km2
                  ? { lo: g.plane_cov_lo_km2, hi: g.plane_cov_hi_km2 } : null} />
              <p className="sub" style={{ marginTop: 10 }}>
                The uncertainty ellipse is <b>modeled from TLE age</b> (source:{" "}
                {g.uncertainty_provenance?.data_source}) — public TLEs carry no
                covariance, so the rings are honest estimates, not tracked truth.
                {g.uncertainty_provenance?.calibration === "conformal" && (
                  <> Their width is <b>calibrated</b>: on held-out objects the
                  stated levels contained the true error as often as they claim.</>
                )}
              </p>
            </>
          ) : (
            <div className="empty">No geometry stored.</div>
          )}
        </div>

        <div className="grid" style={{ alignContent: "start" }}>
          <div className="card">
            <h2>Event</h2>
            <table className="data"><tbody>
              <tr><td>Miss distance</td><td>{fmt.km(ev.miss_km, 3)} km</td></tr>
              <tr><td>Relative speed</td><td>{fmt.km(ev.rel_speed_kms, 2)} km/s</td></tr>
              <tr>
                <td>Collision probability</td>
                <td>
                  {fmt.pc(ev.pc)}
                  {ev.pc_lo != null && ev.pc_hi != null && ev.pc_hi > ev.pc_lo && (
                    <span className="muted">
                      {" "}({fmt.pc(ev.pc_lo)} – {fmt.pc(ev.pc_hi)})
                    </span>
                  )}
                </td>
              </tr>
              <tr><td>Combined HBR</td><td>{ev.hbr_m.toFixed(0)} m</td></tr>
              {g && (
                <tr>
                  <td>Relative position (RSW)</td>
                  <td className="mono">
                    [{g.rel_r_rsw_km.map((v) => v.toFixed(2)).join(", ")}] km
                  </td>
                </tr>
              )}
            </tbody></table>
          </div>

          <div className="card">
            <h2>Uncertainty inputs</h2>
            <table className="data"><tbody>
              <tr>
                <td>Asset 1σ RSW</td>
                <td className="mono">
                  {ev.sigma_asset ? ev.sigma_asset.map((v) => v.toFixed(2)).join(" / ") : "—"} km
                  {g && <span className="muted"> · TLE age {g.asset_tle_age_days.toFixed(1)} d</span>}
                </td>
              </tr>
              <tr>
                <td>Secondary 1σ RSW</td>
                <td className="mono">
                  {ev.sigma_object ? ev.sigma_object.map((v) => v.toFixed(2)).join(" / ") : "—"} km
                  {g && <span className="muted"> · TLE age {g.object_tle_age_days.toFixed(1)} d</span>}
                </td>
              </tr>
            </tbody></table>
            <p className="sub">R / S / W = radial / along-track / cross-track.</p>
          </div>

          <div className="card">
            <h2>Secondary object</h2>
            <table className="data"><tbody>
              <tr><td>Name</td><td className="name">{String(ev.object.name ?? ev.object_norad)}</td></tr>
              <tr><td>Type</td><td>{String(ev.object.object_type ?? "?")}</td></tr>
              <tr><td>Country</td><td>{String(ev.object.country ?? "—")}</td></tr>
              <tr><td>Launched</td><td>{String(ev.object.launch_date ?? "—")}</td></tr>
              <tr><td>RCS class</td><td>{String(ev.object.rcs_size || "unknown")}</td></tr>
            </tbody></table>
          </div>
        </div>
      </div>

      <div className="card">
        <h2>Briefing</h2>
        {briefingMd ? (
          <div className="expand-in">
            {ev.briefing && (
              <div className="sub" style={{ marginBottom: 8 }}>
                mode: {ev.briefing.mode}
                {ev.briefing.model ? ` · ${ev.briefing.model}` : " (deterministic, no LLM)"}
              </div>
            )}
            <Markdown text={briefingMd} />
          </div>
        ) : generating ? (
          <Loader label="writing briefing" />
        ) : (
          <div>
            <span className="muted">
              No briefing yet — only threshold-crossing events get one automatically.{" "}
            </span>
            <button className="run-btn" onClick={makeBriefing}>
              Generate now
            </button>
          </div>
        )}
      </div>
    </div>
  );
}

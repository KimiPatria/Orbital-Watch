import { useCallback, useEffect, useState } from "react";
import {
  api, fmt,
  type CampaignDetail, type CampaignSummary, type CampaignUplink,
  type SpaceWeather, type SteerableAsset,
} from "../api";
import { EncounterPlane } from "../components/EncounterPlane";
import { LineChart } from "../components/LineChart";
import { Loader } from "../components/Loader";
import { StatTile } from "../components/StatTile";
import { usePipelineStatus } from "../ws";

/** Differential-drag avoidance planning.
 *
 * Deliberately styled as a *planning* surface, not a monitoring one: inside
 * .campaign-scope everything is dashed and carries the magenta campaign
 * accent, the same way the replay view is styled as an amber archive. Nothing
 * here has happened — these are counterfactual trajectories.
 *
 * The flight software that would execute them now exists in `fsw/`, and the
 * Flight Software view replays it flying a plan this surface emitted. That
 * does not make these trajectories any less counterfactual: the uplink is a
 * committed golden vector, not a live link to a spacecraft, so the dashed
 * treatment stays. */
export function CampaignView() {
  const [list, setList] = useState<CampaignSummary[] | null>(null);
  const [selected, setSelected] = useState<number | null>(null);
  const [detail, setDetail] = useState<CampaignDetail | null>(null);
  const [uplink, setUplink] = useState<CampaignUplink | null>(null);
  const [assets, setAssets] = useState<SteerableAsset[] | null>(null);
  const [weather, setWeather] = useState<SpaceWeather | null>(null);
  const [planning, setPlanning] = useState(false);
  const live = usePipelineStatus();

  const reload = useCallback(() => {
    api.campaigns().then((rows) => {
      setList(rows);
      setSelected((cur) => cur ?? rows[0]?.conjunction_id ?? null);
    });
  }, []);

  useEffect(() => {
    reload();
    api.vehicles().then((v) => setAssets(v.assets));
    api.spaceWeather().then(setWeather);
  }, [reload]);

  useEffect(() => {
    if (selected == null) return;
    setUplink(null);
    api.campaignFor(selected).then((r) => {
      setDetail(r.campaign);
      if (r.campaign?.status === "certified") {
        api.campaignUplink(r.campaign.id).then(setUplink).catch(() => setUplink(null));
      }
    });
  }, [selected]);

  useEffect(() => {
    if (live?.stage === "idle") {
      setPlanning(false);
      reload();
      if (selected != null) api.campaignFor(selected).then((r) => setDetail(r.campaign));
    }
  }, [live?.at, live?.stage, reload, selected]);

  const replan = async () => {
    if (selected == null) return;
    setPlanning(true);
    const res = await api.planCampaign(selected);
    if (!res.ok) setPlanning(false);
  };

  if (!list) return <Loader label="loading campaigns" />;

  const busy = planning || live?.stage === "campaign";
  const steerable = assets?.filter((a) => a.steerable) ?? [];
  const d = detail?.detail ?? null;
  const certified = detail?.status === "certified";

  return (
    <div className="grid campaign-scope" style={{ gap: 16 }}>
      {/* ---- banner: what this is, and emphatically what it is not ---- */}
      <div className="card campaign-banner">
        <div className="campaign-banner-head">
          <span className="campaign-chip beacon">◈ PLANNED · COUNTERFACTUAL</span>
          <span className="campaign-chip dim">data_source: campaign_plan</span>
          <div className="spacer" />
          <button className="run-btn" onClick={replan} disabled={selected == null || busy}>
            {busy ? "Planning…" : "Re-plan this event"}
          </button>
        </div>
        <h1>Differential-drag avoidance planning</h1>
        <p className="sub" style={{ maxWidth: 820, lineHeight: 1.55 }}>
          A propulsion-less CubeSat can still move: changing its frontal area
          changes its drag, which changes its along-track position by kilometres
          over days. Each plan below is scored by feeding the shifted trajectory
          through the <b>unchanged</b> screening chain — same propagation, same
          frozen uncertainty model, same Pc integral. Nothing here has been
          flown, or can be: the flight software that would execute a schedule
          lives in another repository and does not exist yet.
        </p>
        {busy && (
          <div className="campaign-progress mono">
            ▸ {live?.stage === "campaign" ? live.message : "starting planner…"}
          </div>
        )}
      </div>

      {/* ---- which assets can be steered at all ---- */}
      <div className="card">
        <h2>Steerable assets</h2>
        <p className="sub" style={{ marginBottom: 10 }}>
          Only assets with vehicle properties in{" "}
          <span className="mono">vehicles.json</span> are candidates.
          Differential drag is irrelevant for the rest of the watchlist — too
          massive to steer this way, or equipped with thrusters that make it
          moot. The orbits are real catalogue objects; the vehicle properties
          are documented assumptions.
        </p>
        <table className="data"><tbody>
          {(assets ?? []).map((a) => (
            <tr key={a.norad_id}>
              <td className="name">{a.label ?? a.norad_id}</td>
              <td className="mono">{a.norad_id}</td>
              <td>
                {a.steerable ? (
                  <span className="risk-good">● steerable · {a.vehicle!.vehicle_class}</span>
                ) : (
                  <span className="sub">not a candidate</span>
                )}
              </td>
              <td className="sub">
                {a.steerable
                  ? `${a.vehicle!.mass_kg} kg · area ${a.vehicle!.area_min_m2}–${a.vehicle!.area_max_m2} m² (×${a.vehicle!.area_ratio_max.toFixed(1)} authority)`
                  : "no vehicle properties"}
              </td>
            </tr>
          ))}
        </tbody></table>
        {steerable.length > 0 && (
          <p className="sub campaign-assumption">
            ⚠ {steerable[0].vehicle!.assumption_note}
          </p>
        )}
      </div>

      {/* ---- plan picker ---- */}
      <div className="grid tiles">
        {list.map((c) => (
          <button key={c.id}
            className={`card campaign-pick${c.conjunction_id === selected ? " selected" : ""}`}
            onClick={() => setSelected(c.conjunction_id)}>
            <div className="campaign-pick-title">
              {c.asset_name ?? c.asset_norad} vs {c.object_name ?? c.object_norad}
            </div>
            <div className="sub mono">TCA {fmt.date(c.tca)}</div>
            <span className={`badge ${c.status === "certified" ? "risk-good" : "risk-serious"}`}>
              {c.status === "certified" ? "◈ CERTIFIED PLAN" : `◇ ${c.status.toUpperCase()}`}
            </span>
          </button>
        ))}
        {list.length === 0 && (
          <div className="card empty">
            No campaigns planned yet. The <span className="mono">campaigns</span>{" "}
            pipeline stage plans for every alert-crossing event on a steerable asset.
          </div>
        )}
      </div>

      {detail && (
        <>
          {/* ---- verdict ---- */}
          <div className={`card campaign-verdict ${certified ? "ok" : "no"}`}>
            <div className="campaign-banner-head">
              <span className={`campaign-chip ${certified ? "ok" : "no"}`}>
                {certified ? "◈ CERTIFIED" : "◇ NO FEASIBLE PLAN"}
              </span>
              <span className="campaign-chip dim">
                plan #{detail.plan_id} · {fmt.date(detail.planned_at)}
              </span>
            </div>
            <p className="sub" style={{ maxWidth: 900, lineHeight: 1.6, marginTop: 10 }}>
              {detail.reason}
            </p>
          </div>

          {certified && (
            <div className="grid tiles">
              <StatTile label="Along-track displacement"
                value={`${detail.displacement_km!.toFixed(1)} km`}
                hint={`±${detail.displacement_sigma_km!.toFixed(1)} km (1σ) · must also beat the ${d?.baseline?.sigma_alongtrack_combined_km?.toFixed(1) ?? "—"} km position uncertainty`} />
              <StatTile label="Collision probability"
                value={`${fmt.pc(detail.pc_before)} → ${fmt.pc(detail.pc_after)}`}
                hint={`worst case over ±${d?.thresholds?.margin_sigma ?? 2}σ: ${fmt.pc(detail.pc_after_pessimistic)}`} />
              <StatTile label="Miss distance"
                value={`${detail.miss_before_km!.toFixed(2)} → ${detail.miss_after_km!.toFixed(1)} km`}
                hint="both recomputed from current TLEs through the same chain" />
              <StatTile label="Decision deadline"
                value={fmt.date(detail.decision_by)}
                hint="latest start that still certifies — after this, displacement can no longer beat its own error bars" />
              <StatTile label="Lead time"
                value={`${detail.lead_hours!.toFixed(0)} h`}
                hint="displacement grows as t², so lead time is the dominant lever" />
            </div>
          )}

          {/* ---- the two charts that make the argument ---- */}
          {certified && d?.timeline && (
            <div className="grid two-col">
              <div className="card">
                <h2>Displacement accumulating over the campaign</h2>
                <LineChart height={280}
                  series={[
                    {
                      name: "displacement so far",
                      color: "var(--series-3)",
                      points: d.timeline.map((p) => ({ x: p.hours, y: p.displacement_km })),
                    },
                    {
                      name: "final, if stopped here",
                      color: "var(--series-4)",
                      points: d.timeline.map((p) => ({ x: p.hours, y: p.final_displacement_km })),
                    },
                  ]}
                  xLabel="hours into the campaign" yLabel="along-track shift (km)"
                  xFmt={(v) => `+${v.toFixed(0)}h`}
                  yFmt={(v) => `${v.toFixed(0)} km`} />
                <p className="sub" style={{ marginTop: 8 }}>
                  The lower curve is the t² accumulation. The upper one is what
                  the campaign still delivers at TCA if it were aborted at that
                  moment — higher, because the drift rate already banked keeps
                  running after the vehicle stops holding attitude.
                </p>
              </div>
              <div className="card">
                <h2>Collision probability as the schedule executes</h2>
                <LineChart yLog height={280}
                  series={[{
                    name: "Pc if stopped here",
                    color: "var(--series-3)",
                    points: d.timeline
                      .filter((p) => (p.pc_if_stopped_here ?? 0) > 0)
                      .map((p) => ({ x: p.hours, y: p.pc_if_stopped_here as number })),
                  }]}
                  refLines={[{
                    y: d.thresholds?.pc_alert ?? 1e-4,
                    label: `alert gate ${(d.thresholds?.pc_alert ?? 1e-4).toExponential(0)}`,
                    color: "var(--status-warning)",
                  }]}
                  xLabel="hours into the campaign" yLabel="Pc (log)"
                  xFmt={(v) => `+${v.toFixed(0)}h`}
                  yFmt={(v) => v.toExponential(1)} />
                <p className="sub" style={{ marginTop: 8 }}>
                  Every point re-runs the truncated schedule through the full
                  refine → uncertainty → Pc chain, so this is the real number,
                  not an interpolation.
                </p>
              </div>
            </div>
          )}

          {/* ---- encounter plane + decision curve ---- */}
          <div className="grid two-col">
            <div className="card">
              <h2>Encounter plane: planned against unmitigated</h2>
              {d?.geometry_after && d?.geometry_before ? (
                <>
                  {/* Each outcome drawn with its OWN covariance: the planned
                      ellipse is wider because it carries the campaign's
                      displacement uncertainty on top of the TLE uncertainty. */}
                  <EncounterPlane
                    cov={d.geometry_before.plane_cov_km2}
                    mu={d.geometry_before.plane_mu_km}
                    hbrKm={d.geometry_before.hbr_km}
                    planned={{
                      cov: d.geometry_after.plane_cov_km2,
                      mu: d.geometry_after.plane_mu_km,
                      displacementKm: detail.displacement_km ?? 0,
                      displacementSigmaKm: detail.displacement_sigma_km ?? 0,
                    }} />
                  <p className="sub" style={{ marginTop: 10 }}>
                    Solid: the encounter as screened, doing nothing. Dashed: where
                    the secondary would cross after the schedule, with the wider
                    band that the campaign's own prediction error buys. The plan
                    is certified only if the dashed hard-body circle stays clear
                    even at ±{d.thresholds?.margin_sigma ?? 2}σ of that band.
                  </p>
                </>
              ) : (
                <div className="empty">No planned geometry — this event has no certified plan.</div>
              )}
            </div>

            <div className="grid" style={{ alignContent: "start" }}>
              {d?.decision_curve && (
                <div className="card">
                  <h2>How late can the decision be made?</h2>
                  <table className="data"><tbody>
                    {d.decision_curve.map((r) => (
                      <tr key={r.start_utc}>
                        <td className="mono">T−{r.lead_hours.toFixed(0)} h</td>
                        <td>
                          {r.certified
                            ? <span className="risk-good">● still achievable</span>
                            : <span className="risk-serious">◆ too late</span>}
                        </td>
                        <td className="mono sub">
                          {r.displacement_km != null ? `${r.displacement_km.toFixed(1)} km` : "—"}
                        </td>
                        <td className="mono sub">{fmt.pc(r.pc)}</td>
                      </tr>
                    ))}
                  </tbody></table>
                  <p className="sub" style={{ marginTop: 8 }}>
                    Because displacement grows as t², the window closes sharply
                    rather than gradually — this is the operationally useful number.
                  </p>
                </div>
              )}

              {d?.drag_authority && (
                <div className="card">
                  <h2>Drag authority and its error budget</h2>
                  <table className="data"><tbody>
                    <tr><td>Nominal drag acceleration</td>
                      <td className="mono">{d.drag_authority.accel_nominal_m_s2.toExponential(2)} m/s²</td></tr>
                    <tr><td>Measured from</td><td className="mono">{d.drag_authority.source}</td></tr>
                    <tr><td>SGP4 B* finite difference</td>
                      <td className="mono">{d.drag_authority.sgp4_accel_m_s2?.toExponential(2) ?? "—"}</td></tr>
                    <tr><td>Density-model cross-check</td>
                      <td className="mono">{d.drag_authority.physical_accel_m_s2?.toExponential(2) ?? "—"}</td></tr>
                    <tr><td>Disagreement between them</td>
                      <td className="mono">{((d.drag_authority.model_disagreement ?? 0) * 100).toFixed(1)}%</td></tr>
                  </tbody></table>
                  {d.uncertainty_budget && (
                    <table className="data" style={{ marginTop: 10 }}><tbody>
                      {Object.entries(d.uncertainty_budget).map(([k, v]) => (
                        <tr key={k}>
                          <td className={k === "total_fractional" ? "name" : ""}>
                            {k.replace(/_/g, " ")}
                          </td>
                          <td className="mono">{(v * 100).toFixed(1)}%</td>
                        </tr>
                      ))}
                    </tbody></table>
                  )}
                </div>
              )}
            </div>
          </div>

          {/* ---- the schedule and the bytes that would carry it ---- */}
          {certified && detail.schedule && (
            <div className="grid two-col">
              <div className="card">
                <h2>Commanded drag schedule</h2>
                <table className="data"><tbody>
                  {detail.schedule.segments.map((s, i) => (
                    <tr key={i}>
                      <td className="mono">{fmt.date(s.start_utc)}</td>
                      <td className="mono">{s.duration_h.toFixed(1)} h</td>
                      <td className="mono">{s.area_m2.toFixed(3)} m²</td>
                      <td>
                        <span className={s.area_ratio > 1 ? "risk-serious" : "risk-good"}>
                          {s.area_ratio > 1 ? "▲ high drag" : "▼ low drag"} ×{s.area_ratio.toFixed(2)}
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody></table>
                <p className="sub" style={{ marginTop: 8 }}>
                  Higher drag lowers the orbit, which raises mean motion — so a
                  high-drag attitude moves the vehicle <b>ahead</b> of where it
                  would otherwise be, not behind.
                </p>
              </div>

              {uplink && (
                <div className="card">
                  <h2>Uplink command ({uplink.format.magic} v{uplink.format.version})</h2>
                  <table className="data"><tbody>
                    <tr><td>Message size</td><td className="mono">{uplink.format.bytes} bytes</td></tr>
                    <tr><td>Layout</td>
                      <td className="mono">{uplink.format.header_bytes} B header + {uplink.decoded.segments.length}×{uplink.format.segment_bytes} B + CRC32</td></tr>
                    <tr><td>Plan id / supersedes</td>
                      <td className="mono">{uplink.decoded.plan_id} / {uplink.decoded.supersedes}</td></tr>
                    <tr><td>Commandable bounds</td>
                      <td className="mono">{uplink.decoded.area_min_m2}–{uplink.decoded.area_max_m2} m²</td></tr>
                    <tr><td>Deadman expiry</td>
                      <td className="mono">+{(uplink.decoded.valid_until_s / 3600).toFixed(1)} h → revert to {uplink.decoded.safe_area_m2} m²</td></tr>
                    <tr><td>Planned area-time</td>
                      <td className="mono">{uplink.decoded.planned_area_time_m2_s.toFixed(0)} m²·s</td></tr>
                  </tbody></table>
                  <div className="campaign-hex mono">{uplink.hex}</div>
                  <p className="sub" style={{ marginTop: 8 }}>
                    Fixed-size little-endian records with a CRC32, sized so a{" "}
                    <span className="mono">no_std</span> parser can hold the
                    schedule in a static array. The bytes above were produced by
                    encoding this plan and verified by decoding them back.
                  </p>
                </div>
              )}
            </div>
          )}

          {/* ---- honesty panel ---- */}
          <div className="card campaign-note">
            <h2>What this does — and does not — claim</h2>
            <div className="grid two-col" style={{ gap: 20 }}>
              <p className="sub" style={{ lineHeight: 1.6 }}>
                The orbit, the TLE history and the screened encounter are real.
                The <b>vehicle properties are assumed</b> — no operator publishes
                mass and frontal-area ranges — and the density model is
                approximate, driven by a solar-flux <i>forecast</i> that cannot
                anticipate a geomagnetic storm. Drag authority also collapses
                near solar minimum, when the same attitude buys perhaps a tenth
                of the displacement.
              </p>
              <p className="sub" style={{ lineHeight: 1.6 }}>
                Note the uncomfortable symmetry: along-track is the axis the
                trained uncertainty model predicts <i>worst</i> (2σ coverage
                0.77 against a 0.95 target), and it is exactly the axis this
                feature controls. A plan is certified only when its displacement
                beats both its own error bars and the pair's combined
                along-track position uncertainty
                {d?.baseline ? ` (${d.baseline.sigma_alongtrack_combined_km.toFixed(1)} km here)` : ""}
                . Most events do not clear that bar, and refusing is the correct
                answer when they do not.
              </p>
            </div>
          </div>
        </>
      )}

      {/* ---- space weather context ---- */}
      {weather && weather.points.length > 0 && (
        <div className="card">
          <h2>Space weather driving the drag model</h2>
          <LineChart height={220}
            series={[
              {
                name: "F10.7 observed",
                color: "var(--series-1)",
                points: weather.points.filter((p) => p.observed && p.f107 != null)
                  .map((p, i) => ({ x: i, y: p.f107 as number })),
              },
            ]}
            xLabel="days" yLabel="solar flux (sfu)"
            xFmt={(v) => `${v.toFixed(0)}`} yFmt={(v) => v.toFixed(0)} />
          <p className="sub" style={{ marginTop: 8 }}>
            {weather.coverage.days} days cached from CelesTrak, observed through{" "}
            <span className="mono">{weather.coverage.last_observed}</span>, then
            their 45-day forecast. Forecast days carry more displacement
            uncertainty than observed ones, and the planner charges for the
            difference.
          </p>
        </div>
      )}
    </div>
  );
}

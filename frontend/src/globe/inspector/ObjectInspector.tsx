/** Everything known about one catalogue object. Ages, positions and sigmas are
 * taken at the scene clock; the server's own "now" may be months past an archive. */
import { useEffect, useMemo, useRef, useState } from "react";
import { Button, SegmentedControl, Spinner, Switch, Tag } from "@blueprintjs/core";
import { api, isNotExported, STATIC, type ManeuverHistory, type ObjectDetail, type PigatDiagnostics } from "../../api";
import { LineChart } from "../../components/LineChart";
import { RswEllipse } from "../../components/RswEllipse";
import { Sparkline } from "../../components/Sparkline";
import { clock, useClock } from "../clock";
import { DAY_MS, stateAt, subPoint, type Sat } from "../orbit";
import { clickRow, LOOKAHEAD_H, outlooks } from "../panels/AssetsPanel";
import {
  MAX_LIVE_AGE_D, nameOf, satOf, select, setFilters, setState, useGlobe, useNow, type EventRow,
} from "../store";
import { Block, f, Figures, KV, Note, RISK_COLOR, RISK_ICON } from "../ui";

const COMPONENTS = ["Radial", "Along-track", "Cross-track"];
const TYPES: Record<string, string> = { PAY: "Payload", "R/B": "Rocket body", DEB: "Debris", UNK: "Unknown" };
/** Lets a table inside a padded block run edge to edge. */
const bleed = { margin: "4px -12px", width: "calc(100% + 24px)" };
const fromEpoch = (ageD: number) => `${Math.abs(ageD).toFixed(1)} d ${ageD < 0 ? "before" : "after"} the TLE epoch`;
const signed = (v: number) => `${v < 0 ? "−" : "+"}${Math.abs(v).toFixed(2)}`;

export function ObjectInspector() {
  const norad = useGlobe((s) => (s.selection?.kind === "object" ? s.selection.norad : null));
  return norad === null ? null : <ObjectBody key={norad} norad={norad} />;
}

function ObjectBody({ norad }: { norad: number }) {
  const catalog = useGlobe((s) => s.catalog); // a reload brings new TLEs
  const [detail, setDetail] = useState<ObjectDetail | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    let live = true;
    setError(null);
    api.objectDetail(norad)
      .then((d) => live && setDetail(d))
      .catch((e) => live && setError(e instanceof Error ? e.message : String(e)));
    return () => { live = false; };
  }, [norad, catalog]);
  const sat = satOf(norad);

  return (
    <>
      {sat && <Position sat={sat} />}
      {sat && !STATIC && <Pigat norad={norad} sat={sat} />}
      <Events norad={norad} />
      <Burns norad={norad} inert={["DEB", "R/B"].includes(String(detail?.satcat?.object_type))} />
      {detail ? (
        <>
          {sat && <Growth detail={detail} sat={sat} />}
          <Flags detail={detail} />
          <Facts detail={detail} />
        </>
      ) : (
        <Block title="Orbit and catalogue">
          {isNotExported(error)
            ? <Note>The full record for this object is not in the published snapshot, which carries it for watched satellites and the objects in their watch-level events.</Note>
            : error ? <Note warn>Object record not loaded: {error}</Note> : <Spinner size={16} />}
        </Block>
      )}
      <Vehicle norad={norad} />
    </>
  );
}

/* --------------------------------------------------------- at scene time -- */

function Position({ sat }: { sat: Sat }) {
  const t = useClock(1000);
  const s = stateAt(sat, t);
  const p = s && subPoint(s.r, t);
  const age = (t - sat.epochMs) / DAY_MS;
  const stale = Math.abs(age) > MAX_LIVE_AGE_D;
  return (
    <Block title="At scene time">
      <Figures items={[
        { label: "Altitude", value: p ? f.dist(p.altKm) : "—" },
        { label: "Speed", value: s ? `${Math.hypot(...s.v).toFixed(2)} km/s` : "—" },
        { label: "TLE age", value: `${Math.abs(age).toFixed(1)} d`,
          hint: age < 0 && "before its epoch", tone: stale ? "warning" : undefined },
      ]} />
      <KV rows={[[
        "Over", p ? `${Math.abs(p.lat).toFixed(1)}° ${p.lat < 0 ? "S" : "N"}, ${Math.abs(p.lon).toFixed(1)}° ${p.lon < 0 ? "W" : "E"}` : "—",
        "Sub-satellite point from SGP4 and the current TLE.",
      ]]} />
      {!s && <Note warn>This TLE does not propagate to the scene time.</Note>}
      {s && stale && <Note warn>The TLE is more than {MAX_LIVE_AGE_D} d from the scene time. Read the position as approximate.</Note>}
    </Block>
  );
}

/* ---------------------------------------------------------------- events -- */

const TOP = 12;

function Events({ norad }: { norad: number }) {
  const events = useGlobe((s) => s.events);
  const asset = useGlobe((s) => s.watchlist.find((w) => w.norad_id === norad));
  const mine = useMemo(() => events
    .filter((e) => !e.retired && (e.asset === norad || e.object === norad))
    .sort((a, b) => (b.pc ?? -1) - (a.pc ?? -1)), [events, norad]);

  return (
    <Block title="Events" flush
      right={asset && mine.length > 0 && (
        <Button size="small" variant="minimal" icon="filter" text="List all"
          onClick={() => { setFilters({ assets: norad, risk: "ALL", windowH: null, text: "" }); setState({ panel: "events" }); }} />
      )}>
      {asset && <div style={{ padding: "0 12px 6px" }}><Watched norad={norad} events={mine} hbrM={asset.hbr_m} /></div>}
      {mine.length === 0 ? (
        <div style={{ padding: "0 12px 6px" }}>
          <Note>{asset ? "No screened event." : "No screened event with a watchlist asset."}</Note>
        </div>
      ) : (
        <table className="oc-table" style={{ whiteSpace: "nowrap" }}>
          <thead>
            <tr>
              <th>{mine.length > TOP ? `Top ${TOP} of ${f.num(mine.length)} by Pc` : "With"}</th>
              <th>TCA (UTC)</th><th className="r">Miss</th><th className="r">Pc</th>
            </tr>
          </thead>
          <tbody>
            {mine.slice(0, TOP).map((e) => (
              <tr key={e.id} {...clickRow(() => select({ kind: "event", id: e.id }))}>
                <td className="oc-clip">
                  <span style={{ color: RISK_COLOR[e.risk] }} role="img" aria-label={e.risk} title={e.risk}>{RISK_ICON[e.risk]}</span>{" "}
                  {e.asset === norad ? e.objectName : e.assetName}
                </td>
                <td>{f.short(e.tca)}</td>
                <td className="r">{f.dist(e.missKm)}</td>
                <td className="r">{f.pc(e.pc)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </Block>
  );
}

function Watched(props: { norad: number; events: EventRow[]; hbrM: number | null }) {
  const now = useNow(60_000);
  const ahead = useMemo(
    () => outlooks(props.events, now).get(props.norad), [props.events, props.norad, now]);
  const vehicle = useGlobe((s) => s.vehicles.find((v) => v.norad_id === props.norad));
  return (
    <>
      <Figures items={[
        { label: `Next ${LOOKAHEAD_H} h`, value: f.num(ahead?.events ?? 0) },
        { label: "Max Pc", value: f.pc(ahead?.maxPc) },
        { label: "Min miss", value: f.dist(ahead?.minMissKm) },
      ]} />
      <KV rows={[
        ["Pc trend", <Sparkline log values={ahead?.trend ?? []} title="Highest Pc per day" />,
          "Highest Pc per day: 14 days up to the scene time, then the look-ahead. Log scale."],
        ["Hard-body radius", props.hbrM === null ? "default for its type" : `${props.hbrM} m`,
          "Added to the other object's radius when Pc is computed."],
        vehicle && !vehicle.steerable && ["Drag steering", "not available", vehicle.reason ?? undefined],
      ]} />
    </>
  );
}

/* ---------------------------------------------------------------- PI-GAT -- */

/** TLE ages PI-GAT was trained on, days. Only used to ask a sensible first
 * question: the reply reports its own range, and that is what is shown. */
const ASK_AGE_D = [0.05, MAX_LIVE_AGE_D];

function Pigat({ norad, sat }: { norad: number; sat: Sat }) {
  const drawn = useGlobe((s) => s.neighbours?.norad === norad);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  /** The reply, and the TLE age the scene clock asked for. */
  const [result, setResult] = useState<{ d: PigatDiagnostics; sceneAge: number } | null>(null);
  const alive = useRef(false);
  useEffect(() => {
    alive.current = true;
    return () => { alive.current = false; setState({ neighbours: null }); };
  }, []);

  const draw = (d: PigatDiagnostics, on: boolean) =>
    setState({ neighbours: on ? { norad, ids: d.diagnostics.neighbours } : null });

  const run = async () => {
    const sceneAge = (clock.t - sat.epochMs) / DAY_MS;
    setBusy(true);
    setError(null);
    try {
      const d = await api.pigatDiagnostics(norad, Math.min(Math.max(sceneAge, ASK_AGE_D[0]), ASK_AGE_D[1]));
      if (!alive.current) return;
      setResult({ d, sceneAge });
      draw(d, d.diagnostics.neighbours.length > 0);
    } catch (e) {
      if (!alive.current) return;
      setResult(null);
      setState({ neighbours: null });
      setError(e instanceof Error ? e.message : String(e));
    }
    setBusy(false);
  };

  const d = result?.d;
  return (
    <>
      <Block title="PI-GAT uncertainty" icon="graph">
        <div className="oc-row">
          <Button size="small" intent={d ? "none" : "primary"} loading={busy} onClick={run}
            text={d ? "Evaluate again at scene time" : "Evaluate PI-GAT"} />
          {busy && <span className="oc-note" style={{ margin: 0 }}>First query of a day takes about 10 s.</span>}
        </div>
        {error && <Note warn>No PI-GAT answer: {error}</Note>}
        {!d && !busy && !error && <Note>Position covariance from this object's graph neighbours, next to the v2 model.</Note>}
        {result && d && (
          <>
            <PigatAnswer {...result} />
            <Switch checked={drawn} disabled={d.diagnostics.neighbours.length === 0}
              label="Draw graph neighbours on the globe" style={{ margin: "8px 0 4px" }}
              onChange={(e) => draw(d, e.currentTarget.checked)} />
            <div className="oc-row">
              {d.diagnostics.neighbours.slice(0, 8).map((n) => (
                <Tag key={n} minimal interactive onClick={() => select({ kind: "object", norad: n })}>{nameOf(n)}</Tag>
              ))}
              {d.diagnostics.neighbours.length > 8 && <span>+{d.diagnostics.neighbours.length - 8} more</span>}
            </div>
          </>
        )}
      </Block>
      {d && <PigatRun d={d} />}
    </>
  );
}

function PigatAnswer({ d, sceneAge }: { d: PigatDiagnostics; sceneAge: number }) {
  const [axis, setAxis] = useState<"R" | "W">("R");
  const g = d.diagnostics, w = g.weather;
  const [lo, hi] = d.trained_age_days;
  const cov = g.band.cov_nominal;
  const v2cov = useMemo(
    () => d.v2.nominal.map((s, i) => d.v2.nominal.map((_, j) => (i === j ? s * s : 0))), [d]);
  const rho = (i: number, j: number) => signed(cov[i][j] / Math.sqrt(cov[i][i] * cov[j][j]));
  const graph = g.mode === "catalog_graph";
  return (
    <>
      {d.out_of_trained_range ? (
        <Note warn>Extrapolated: PI-GAT was trained on TLE ages of {lo} to {hi} d, this is {g.tau_days.toFixed(2)} d.</Note>
      ) : Math.abs(sceneAge - g.tau_days) > 0.01 && (
        <Note warn>
          Scene time is {fromEpoch(sceneAge)}. PI-GAT was trained on TLE ages of {lo} to {hi} d,
          so this is the answer at {g.tau_days.toFixed(2)} d.
        </Note>
      )}
      <table className="oc-table" style={bleed}>
        <thead><tr><th>Modelled σ</th><th className="r">PI-GAT</th><th className="r">v2</th></tr></thead>
        <tbody>
          {COMPONENTS.map((name, i) => (
            <tr key={name}>
              <td>{name}</td>
              {[g.band, d.v2].map((m, k) => (
                <td key={k} className="r">{f.dist(m.nominal[i])}<small>{f.dist(m.lo[i])} · {f.dist(m.hi[i])}</small></td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
      <Note>Small print: σ matched to the 50% and to the 99.7% error level. Either can be the larger.</Note>
      <div className="oc-row">
        <SegmentedControl size="small" value={axis} onValueChange={(v) => setAxis(v as "R" | "W")}
          options={[{ label: "Along-track × radial", value: "R" }, { label: "Along-track × cross-track", value: "W" }]} />
      </div>
      <RswEllipse cov={cov} v2cov={v2cov} x="S" y={axis} width={364} height={200} />
      <Note>The ellipse is the joint covariance Pc uses. The table widths are calibrated one axis at a time, so they differ.</Note>
      <KV rows={[
        ["Correlation RS, RW, SW", `${rho(0, 1)}, ${rho(0, 2)}, ${rho(1, 2)}`,
          "R radial, S along-track, W cross-track, from the calibrated covariance. v2 has no correlation by construction."],
        ["Context", <Tag minimal intent={graph ? "success" : "warning"}>{graph ? "catalogue graph" : g.mode}</Tag>,
          "Whether the answer used neighbouring orbits or this object alone."],
        ["Neighbours", `${g.n_neighbours} of ${f.num(g.n_context)} objects`],
        ["Orbit regime", g.regime.replace(/_/g, " ")],
        g.dT_K !== null && ["Drag latent ΔT", `${g.dT_K.toFixed(1)} K`,
          "Upper-atmosphere temperature offset the network inferred. Not a measurement."],
        g.g_free_kmday2 !== null && ["Drag latent g", `${g.g_free_kmday2.toExponential(1)} km/day²`,
          "Along-track forcing the network adds beside drag. Not a measurement."],
        ["Space weather", `F10.7 ${f.num(w.f107)}, Ap ${f.num(w.ap)} (${w.day})`],
        ["Evaluated at", f.utc(g.at)],
        ["Screening uses", d.active_model === "pigat" ? "PI-GAT" : "v2", "The model behind the stored Pc values."],
      ]} />
      {g.isolated_reason && <Note warn>No graph context: {g.isolated_reason}</Note>}
      {w.defaulted ? <Note warn>No space weather for that day. Default values were used.</Note>
        : w.carried_days > 0 && <Note warn>Space weather carried forward {w.carried_days} d.</Note>}
    </>
  );
}

function PigatRun({ d }: { d: PigatDiagnostics }) {
  const g = d.diagnostics;
  const km = (v: number[]) => v.map((x) => x.toFixed(2)).join(", ");
  return (
    <Block title="PI-GAT raw output" closed>
      <KV rows={[
        ["Mean error R, S, W", `${km(g.mu_km)} km`, "Not applied in serving unless the mean correction is on."],
        ["σ R, S, W", `${km(g.sigma_km)} km`, "Straight from the network, before conformal calibration."],
        ["Correlation RS, RW, SW", [g.corr[0][1], g.corr[0][2], g.corr[1][2]].map(signed).join(", "), "Before calibration."],
        ["Graph snapshot", g.snapshot_day],
        ["Graph edges", f.num(g.n_context_edges)],
        ["Calibration", `${g.calibration_table}, ${g.conformal_set}`],
        ["TLE epoch", f.utc(g.tle_epoch)],
      ]} />
    </Block>
  );
}

/* -------------------------------------------------------- v2 sigma growth -- */

type Curve = NonNullable<ObjectDetail["uncertainty_curve"]>;

/** Sigma R, S, W at a TLE age, or null off the ends of the curve. */
function sigmaAt(curve: Curve, age: number): number[] | null {
  const i = curve.findIndex((p) => p.age_days >= age);
  if (i < 0 || age < curve[0].age_days) return null;
  const b = curve[i], a = curve[Math.max(i - 1, 0)];
  const u = b === a ? 0 : (age - a.age_days) / (b.age_days - a.age_days);
  return (["sigma_r_km", "sigma_s_km", "sigma_w_km"] as const).map((k) => a[k] + u * (b[k] - a[k]));
}

function Growth({ detail, sat }: { detail: ObjectDetail; sat: Sat }) {
  const age = (useClock(60_000) - sat.epochMs) / DAY_MS;
  const curve = detail.uncertainty_curve;
  const series = useMemo(() => (["sigma_r_km", "sigma_s_km", "sigma_w_km"] as const).map((k, i) => ({
    name: COMPONENTS[i], color: `var(--series-${i + 1})`,
    points: (curve ?? []).map((p) => ({ x: p.age_days, y: p[k] })),
  })), [curve]);
  if (!curve?.length) return null;

  const now = sigmaAt(curve, age);
  const p = detail.uncertainty_provenance;
  const s = p?.maneuver_screening;
  return (
    <Block title="Uncertainty growth, v2 model">
      {now
        ? <Figures items={COMPONENTS.map((label, i) => ({ label, value: f.dist(now[i]), hint: "σ at scene time" }))} />
        : <Note warn>No σ here: scene time is {fromEpoch(age)}, the curve covers 0 to {curve[curve.length - 1].age_days} d after it.</Note>}
      <LineChart compact yLog height={170} series={series} xLabel="TLE age, days" yFmt={f.dist}
        annotations={now ? [{ x: age, label: "scene" }] : undefined} />
      <Note>Modelled from TLE age and orbit. Not a measured covariance.</Note>
      {p && (
        <KV rows={[
          ["Calibration", p.calibration ?? "none measured", p.notes],
          ["Trained on", `${f.num(p.n_samples)} samples, ${p.data_source.replace(/_/g, " ")}`],
          ["Trained", p.trained_at ? f.utc(p.trained_at) : "—"],
          s?.applied && ["Maneuvers excluded", `${((s.fraction_excluded ?? 0) * 100).toFixed(0)}% of samples`,
            "The σ holds only while the object does not maneuver."],
        ]} />
      )}
    </Block>
  );
}

/* ------------------------------------------------------------------ facts -- */

function Burns({ norad, inert }: { norad: number; inert: boolean }) {
  const catalog = useGlobe((s) => s.catalog);
  const [h, setH] = useState<ManeuverHistory | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    let live = true;
    setError(null);
    api.maneuvers(norad).then((d) => live && setH(d))
      .catch((e) => live && setError(e instanceof Error ? e.message : String(e)));
    return () => { live = false; };
  }, [norad, catalog]);
  const series = useMemo(() => [{
    name: "Burn score", color: "var(--series-1)",
    points: (h?.t ?? []).flatMap((t, i) => {
      const y = h!.margin![i];
      return y === null ? [] : [{ x: Date.parse(t), y }];
    }),
  }], [h]);

  if (!h) return <Block title="Detected burns">{error ? <Note warn>Not loaded: {error}</Note> : <Spinner size={16} />}</Block>;
  if (h.status !== "ok") {
    return (
      <Block title="Detected burns">
        <Note>{h.status === "no_model" ? "The burn detector has not been trained here." : "Too few stored TLEs to look for burns. It needs about nine days of them."}</Note>
      </Block>
    );
  }
  const burns = [...h.burns!].reverse();
  return (
    <Block title={`Detected burns (${burns.length})`}>
      <LineChart compact height={130} series={series} xFmt={(v) => f.short(v).slice(0, 5)} yFmt={(v) => v.toFixed(0)}
        refLines={[{ y: 0, label: "alarm" }]} />
      {burns.length > 0 && (
        <table className="oc-table" style={bleed}>
          <thead><tr><th>Burned before (UTC)</th><th className="r">Orbit raised</th><th className="r">Real burns</th></tr></thead>
          <tbody>
            {burns.map((b) => (
              <tr key={b.by} {...clickRow(() => clock.set(Date.parse(b.by)))} title="Move the clock here">
                <td>{f.short(b.by)}{!b.confirmed && " (new)"}</td>
                <td className="r">{b.da_km < 0 ? "−" : ""}{f.dist(Math.abs(b.da_km))}</td>
                <td className="r">{Math.round(b.real_share * 100)}%</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      {inert
        ? burns.length > 0 && <Note warn>This object cannot maneuver, so these are false alarms.</Note>
        : <Note>"Real burns" is how often an alarm this strong matched an operator's burn log, on 15 other satellites. "New" burns have few later TLEs to confirm them.</Note>}
    </Block>
  );
}

function Flags({ detail }: { detail: ObjectDetail }) {
  const { anomalies } = detail;
  const inert = ["DEB", "R/B"].includes(String(detail.satcat?.object_type));
  return (
    <Block title={`Older detector's flags (${anomalies.length})`} flush={anomalies.length > 0} closed>
      {anomalies.length === 0 ? <Note>None recorded.</Note> : (
        <>
          <table className="oc-table">
            <thead><tr><th>Epoch (UTC)</th><th>Kind</th><th className="r">Score</th></tr></thead>
            <tbody>
              {anomalies.map((a) => (
                <tr key={a.epoch} {...clickRow(() => clock.set(Date.parse(a.epoch)))} title="Move the clock here">
                  <td>{f.short(a.epoch)}</td><td>{a.kind ?? "unclassified"}</td><td className="r">{f.num(a.score, 1)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          {inert && <div style={{ padding: "0 12px 6px" }}><Note warn>This object cannot maneuver, so these flags are false.</Note></div>}
        </>
      )}
    </Block>
  );
}

function Facts({ detail }: { detail: ObjectDetail }) {
  const { tle, tle_history: h } = detail;
  const cat = (key: string) => {
    const v = detail.satcat?.[key];
    return v == null || v === "" ? null : String(v);
  };
  const row = (label: string, value: string | null): [string, string] | null => value === null ? null : [label, value];
  const type = cat("object_type");
  const period = detail.satcat?.period_min;
  return (
    <Block title="Orbit and catalogue">
      <KV rows={[
        tle && ["Perigee × apogee", `${f.num(tle.perigee_alt_km)} × ${f.num(tle.apogee_alt_km)} km`],
        tle && ["Inclination", `${tle.incl_deg.toFixed(2)}°`],
        tle && ["Eccentricity", tle.ecc.toFixed(5)],
        tle ? ["Period", `${(1440 / tle.mean_motion_rev_day).toFixed(1)} min`, `${tle.mean_motion_rev_day.toFixed(4)} revolutions per day`]
          : typeof period === "number" && ["Period", `${period.toFixed(1)} min`],
        tle && ["B*", `${tle.bstar.toExponential(2)}`, "Drag term of the TLE, in inverse Earth radii."],
        ["TLE epoch", tle ? f.utc(tle.epoch) : "no current TLE"],
        ["TLE history", h.count && h.first && h.last
          ? `${f.num(h.count)} TLEs, ${h.first.slice(0, 10)} to ${h.last.slice(0, 10)}` : "none"],
        row("Type", type && (TYPES[type] ?? type)),
        row("Country", cat("country")),
        row("Designator", cat("intl_des")),
        row("Launched", cat("launch_date")),
        row("Decayed", cat("decay_date")),
        row("Radar size", cat("rcs_size")?.toLowerCase() ?? null),
      ]} />
      {!detail.satcat && <Note>No SATCAT record.</Note>}
    </Block>
  );
}

function Vehicle({ norad }: { norad: number }) {
  const v = useGlobe((s) => s.vehicles.find((x) => x.norad_id === norad)?.vehicle);
  if (!v) return null;
  return (
    <Block title="Drag steering vehicle">
      <KV rows={[
        ["Class", v.vehicle_class],
        ["Mass", `${v.mass_kg} kg`],
        ["Frontal area", `${v.area_min_m2} to ${v.area_max_m2} m²`,
          `${v.area_ratio_min.toFixed(2)} to ${v.area_ratio_max.toFixed(2)} times the nominal area.`],
        ["Nominal, safe area", `${v.area_nominal_m2}, ${v.safe_area_m2} m²`],
        ["Drag coefficient", v.drag_coefficient],
        ["Cd·A/m, nominal", `${v.cd_area_over_mass_nominal.toFixed(4)} m²/kg`],
        ["Attitude change", `${v.slew_time_s} s`],
        ["Values are", v.source, v.assumption_note],
      ]} />
    </Block>
  );
}

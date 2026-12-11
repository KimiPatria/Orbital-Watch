/** Watchlist: each protected asset and what the next 48 h of scene time hold. */
import { useMemo, useState, type FormEvent, type KeyboardEvent } from "react";
import { Button, Classes, InputGroup, PopoverNext } from "@blueprintjs/core";
import { api, riskBand, STATIC, type WatchlistAsset } from "../../api";
import { Sparkline } from "../../components/Sparkline";
import { DAY_MS } from "../orbit";
import {
  getState, nameOf, select, setFilters, setState, unscreened, useGlobe, useNow, type EventRow, type RiskLevel,
} from "../store";
import { f, Note, RISK_COLOR, RISK_ICON } from "../ui";

export interface Outlook {
  events: number;
  maxPc: number | null;
  minMissKm: number | null;
  /** Highest Pc per UTC day: the 14 days up to the scene clock, then the look-ahead. */
  trend: (number | null)[];
}
export const LOOKAHEAD_H = 48;
const TREND_DAYS = 14;

/** The server's `upcoming_*` fields are relative to the real "now", which an
 * archive never reaches, so the same figures are taken from the scene clock. */
export function outlooks(events: EventRow[], now: number): Map<number, Outlook> {
  const day0 = Math.floor(now / DAY_MS) - TREND_DAYS + 1;
  const end = now + LOOKAHEAD_H * 3_600_000;
  const days = Math.floor(end / DAY_MS) - day0 + 1;
  const out = new Map<number, Outlook>();
  for (const e of events) {
    const day = Math.floor(e.tca / DAY_MS) - day0;
    if (e.retired || day < 0 || e.tca > end) continue;
    let o = out.get(e.asset);
    if (!o) out.set(e.asset, o = { events: 0, maxPc: null, minMissKm: null, trend: Array(days).fill(null) });
    if (e.pc !== null) o.trend[day] = Math.max(o.trend[day] ?? 0, e.pc);
    if (e.tca < now) continue;
    o.events++;
    o.minMissKm = Math.min(o.minMissKm ?? Infinity, e.missKm);
    if (e.pc !== null) o.maxPc = Math.max(o.maxPc ?? 0, e.pc);
  }
  return out;
}

/** Props of a table row that acts as a button, by mouse and keyboard. */
export const clickRow = (go: () => void, selected = false) => ({
  className: selected ? "click sel" : "click",
  tabIndex: 0,
  onClick: go,
  onKeyDown: (e: KeyboardEvent) => {
    if (e.key === "Enter" && e.target === e.currentTarget) go();
  },
});

async function editWatchlist(method: "POST" | "DELETE", norad: number) {
  const res = await fetch(method === "POST" ? "/api/watchlist" : `/api/watchlist/${norad}`, {
    method,
    ...(method === "POST" && {
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ norad_id: norad }),
    }),
  });
  if (!res.ok) throw new Error(`watchlist not changed (HTTP ${res.status})`);
  setState({ watchlist: await api.watchlist() });
}

export function AssetsPanel() {
  const watchlist = useGlobe((s) => s.watchlist);
  const events = useGlobe((s) => s.events);
  const loaded = useGlobe((s) => s.status !== null);
  const selected = useGlobe((s) => (s.selection?.kind === "object" ? s.selection.norad : null));
  const now = useNow(60_000);
  const coverage = useGlobe((s) => s.coverage);
  const gap = coverage.length > 0 && unscreened(coverage, now, now + LOOKAHEAD_H * 3_600_000).length > 0;
  const ahead = useMemo(() => outlooks(events, now), [events, now]);
  const [error, setError] = useState<string | null>(null);

  const edit = (method: "POST" | "DELETE", norad: number) => {
    setError(null);
    return editWatchlist(method, norad)
      .catch((e) => setError(e instanceof Error ? e.message : String(e)));
  };

  return (
    <>
      <header>
        <h2>Watchlist <small>{watchlist.length} assets, next {LOOKAHEAD_H} h of scene time</small></h2>
      </header>
      {!STATIC && <AddAsset watchlist={watchlist} selected={selected} add={(n) => edit("POST", n)} />}
      {gap && <div className="oc-tools"><Note warn>Part of the next {LOOKAHEAD_H} h was never screened, so counts can be too low.</Note></div>}
      <div className="oc-scroll">
        {error && <div className="oc-tools"><Note warn>{error}</Note></div>}
        {watchlist.length === 0 ? (
          <div className="oc-tools"><Note>{loaded ? "No assets yet. Add one by NORAD number." : "Loading…"}</Note></div>
        ) : (
          <table className="oc-table" style={{ whiteSpace: "nowrap" }}>
            <thead>
              <tr>
                <th>Asset</th>
                <th className="r" title="Highest Pc, and below it the smallest miss distance">Max Pc</th>
                <th className="r" title="Events ahead, and below it the highest Pc per day over 14 days plus the look-ahead">Events</th>
                <th />
              </tr>
            </thead>
            <tbody>
              {watchlist.map((a) => (
                <AssetRow key={a.norad_id} asset={a} ahead={ahead.get(a.norad_id)} now={now}
                  selected={a.norad_id === selected} remove={() => edit("DELETE", a.norad_id)} />
              ))}
            </tbody>
          </table>
        )}
      </div>
    </>
  );
}

function AssetRow(props: {
  asset: WatchlistAsset; ahead: Outlook | undefined; now: number; selected: boolean; remove: () => void;
}) {
  const { asset: a, ahead, now } = props;
  const name = a.name ?? a.label ?? `#${a.norad_id}`;
  const age = a.tle_epoch ? (now - Date.parse(a.tle_epoch)) / DAY_MS : null;
  const risk = ahead?.minMissKm != null
    ? riskBand(ahead.maxPc, ahead.minMissKm).label as RiskLevel : null;
  return (
    <tr {...clickRow(() => select({ kind: "object", norad: a.norad_id }), props.selected)}>
      <td className="oc-clip" title={`${a.label ?? name}, NORAD ${a.norad_id}`}>
        {risk && <span style={{ color: RISK_COLOR[risk] }} role="img" aria-label={risk} title={`Highest risk: ${risk}`}>{RISK_ICON[risk]} </span>}
        {name}
        <small>{f.num(a.perigee_km)} × {f.num(a.apogee_km)} km, {f.num(a.inclination, 1)}°</small>
        <small>{age === null ? "no TLE" : `TLE ${Math.abs(age).toFixed(1)} d ${age < 0 ? "ahead" : "old"}`}</small>
      </td>
      <td className="r">{f.pc(ahead?.maxPc)}<small>{f.dist(ahead?.minMissKm)}</small></td>
      <td className="r">
        {f.num(ahead?.events ?? 0)}
        <small><Sparkline log width={56} height={20} values={ahead?.trend ?? []} title="Highest Pc per day" /></small>
      </td>
      <td style={{ whiteSpace: "normal" }} onClick={(e) => e.stopPropagation()}>
        <Button size="small" variant="minimal" icon="filter" title={`List events of ${name}`} aria-label={`List events of ${name}`}
          onClick={() => { setFilters({ assets: a.norad_id }); setState({ panel: "events" }); }} />
        {!STATIC && <PopoverNext placement="right" popoverClassName={Classes.POPOVER_CONTENT_SIZING} content={
          <div>
            <p>Remove {name} from the watchlist? It will no longer be screened.</p>
            <Button size="small" intent="danger" className={Classes.POPOVER_DISMISS} text="Remove" onClick={props.remove} />{" "}
            <Button size="small" variant="minimal" className={Classes.POPOVER_DISMISS} text="Cancel" />
          </div>
        }>
          <Button size="small" variant="minimal" icon="cross" title={`Remove ${name}`} aria-label={`Remove ${name}`} />
        </PopoverNext>}
      </td>
    </tr>
  );
}

/** Adds the typed NORAD number, or the selected object when nothing is typed. */
function AddAsset(props: {
  watchlist: WatchlistAsset[]; selected: number | null; add: (norad: number) => Promise<void>;
}) {
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);
  const watched = (n: number) => props.watchlist.some((w) => w.norad_id === n);
  const offered = props.selected !== null && !watched(props.selected) ? props.selected : null;
  const norad = text ? Number(text) : offered;
  const problem = !text || norad === null ? null
    : watched(norad) ? "already on the watchlist"
    : !getState().catalog?.index.has(norad) ? "not in the catalogue" : null;

  const submit = (e: FormEvent) => {
    e.preventDefault();
    if (norad === null || problem) return;
    setBusy(true);
    void props.add(norad).finally(() => { setBusy(false); setText(""); });
  };
  return (
    <form className="oc-tools" onSubmit={submit}>
      <InputGroup size="small" value={text} inputMode="numeric" aria-label="NORAD number to add"
        placeholder={offered !== null ? `${nameOf(offered)} (selected)` : "NORAD number"}
        onValueChange={(v) => setText(v.replace(/\D/g, ""))} />
      <Button size="small" type="submit" icon="plus" text="Add" loading={busy}
        disabled={norad === null || problem !== null}
        title="Its events appear after the next screening run" />
      {text && norad !== null && <Note warn={problem !== null}>{problem ?? nameOf(norad)}</Note>}
    </form>
  );
}

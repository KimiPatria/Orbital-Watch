import { HTMLSelect, InputGroup, SegmentedControl } from "@blueprintjs/core";
import { useEffect, useRef, useState } from "react";
import { select, setFilters, unscreened, useGlobe, useNow, type EventRow, type Filters } from "../store";
import { Note, RISK_COLOR, RISK_ICON, f } from "../ui";

const ROW = 38;
type Sort = "pc" | "tca" | "miss";
const BY: Record<Sort, (a: EventRow, b: EventRow) => number> = {
  pc: (a, b) => (b.pc ?? 0) - (a.pc ?? 0) || a.missKm - b.missKm,
  tca: (a, b) => a.tca - b.tca,
  miss: (a, b) => a.missKm - b.missKm,
};

/** Conjunctions ahead of the scene clock. The same filters drive the marks on
 * the globe and the timeline. */
export function EventsPanel(props: { events: EventRow[] }) {
  const filters = useGlobe((s) => s.filters);
  const watchlist = useGlobe((s) => s.watchlist);
  const selected = useGlobe((s) => (s.selection?.kind === "event" ? s.selection.id : null));
  const now = useNow(60_000);
  const coverage = useGlobe((s) => s.coverage);
  const gaps = filters.windowH === null ? [] : unscreened(coverage, now, now + filters.windowH * 3_600_000);
  const [sort, setSort] = useState<Sort>("pc");
  const rows = [...props.events].sort(BY[sort]);

  return (
    <>
      <header>
        <h2>Conjunctions <small>{f.num(rows.length)}</small></h2>
        <HTMLSelect minimal value={sort} aria-label="sort by" onChange={(e) => setSort(e.currentTarget.value as Sort)}
          options={[{ value: "pc", label: "by Pc" }, { value: "tca", label: "by time" }, { value: "miss", label: "by miss" }]} />
      </header>
      <div className="oc-tools">
        <InputGroup size="small" leftIcon="search" placeholder="Name, NORAD or event id" fill
          value={filters.text} onValueChange={(text) => setFilters({ text })} />
        <SegmentedControl size="small" value={filters.risk}
          onValueChange={(v) => setFilters({ risk: v as Filters["risk"] })}
          options={[{ value: "ALERT", label: "Alert" }, { value: "WATCH", label: "Watch +" }, { value: "ALL", label: "All" }]} />
        <SegmentedControl size="small" value={String(filters.windowH)}
          onValueChange={(v) => setFilters({ windowH: v === "null" ? null : Number(v) })}
          options={[{ value: "24", label: "24 h" }, { value: "72", label: "72 h" }, { value: "null", label: "Any" }]} />
        <HTMLSelect fill value={filters.assets ?? ""} aria-label="asset"
          onChange={(e) => setFilters({ assets: e.currentTarget.value ? Number(e.currentTarget.value) : null })}
          options={[{ value: "", label: "All watched assets" },
            ...watchlist.map((w) => ({ value: w.norad_id, label: w.name ?? w.label ?? String(w.norad_id) }))]} />
      </div>
      {gaps.length > 0 && (
        <div className="oc-tools"><Note warn>
          Not screened: {gaps.map(([a, b]) => `${f.short(a)} to ${f.short(b)}`).join(", ")}. Passes there are unknown.
        </Note></div>
      )}
      <VirtualList rows={rows} selected={selected} now={now} />
    </>
  );
}

function VirtualList(props: { rows: EventRow[]; selected: number | null; now: number }) {
  const box = useRef<HTMLDivElement>(null);
  const [view, setView] = useState({ top: 0, height: 600 });
  useEffect(() => {
    const el = box.current!;
    const ro = new ResizeObserver(() => setView((v) => ({ ...v, height: el.clientHeight })));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  // a selection made on the globe or the timeline scrolls its row into view
  const index = props.rows.findIndex((r) => r.id === props.selected);
  useEffect(() => {
    const el = box.current;
    if (!el || index < 0) return;
    const y = index * ROW;
    if (y < el.scrollTop || y + ROW > el.scrollTop + el.clientHeight) el.scrollTop = y - el.clientHeight / 2;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [props.selected]);

  const first = Math.max(0, Math.floor(view.top / ROW) - 4);
  const last = Math.min(props.rows.length, Math.ceil((view.top + view.height) / ROW) + 4);
  return (
    <div className="oc-scroll" ref={box}
      onScroll={(e) => { const top = e.currentTarget.scrollTop; setView((v) => ({ ...v, top })); }}>
      {props.rows.length === 0 && (
        <p className="oc-note" style={{ padding: "8px 12px" }}>
          No listed passes in this window. Widen the time range or lower the risk filter.
        </p>
      )}
      <div className="oc-list" style={{ height: props.rows.length * ROW }}>
        {props.rows.slice(first, last).map((e, i) => (
          <button key={e.id} type="button" className={`oc-ev${e.id === props.selected ? " sel" : ""}`}
            style={{ top: (first + i) * ROW, borderLeftColor: e.risk === "LOW" ? undefined : RISK_COLOR[e.risk] }}
            title={`${e.risk} · event ${e.id}${e.screenings > 1 ? ` · screened ${e.screenings} times` : ""}`}
            onClick={() => select({ kind: "event", id: e.id })}>
            <b>{RISK_ICON[e.risk]} {e.assetName} / {e.objectName}</b>
            <span className="r">{f.pc(e.pc)}</span>
            <span>{f.short(e.tca)} · {f.rel(e.tca, props.now)} · {e.objectType}</span>
            <span className="r">{f.dist(e.missKm)}</span>
          </button>
        ))}
      </div>
    </div>
  );
}

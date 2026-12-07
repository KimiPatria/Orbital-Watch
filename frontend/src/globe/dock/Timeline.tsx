import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useClock } from "../clock";
import { DAY_MS } from "../orbit";
import { goTo, select, unscreened, useGlobe, useNow, type EventRow } from "../store";
import { PLAN_COLOR, RISK_COLOR, RISK_ICON, f } from "../ui";

const GUTTER = 74, AXIS = 18, LANE = 15, LANES = 3;
const PC_LO = -12, PC_HI = -3; // log10 range of the Pc axis
const HOUR = 3_600_000;
const C = { dim: "#abb3bf", faint: "rgba(255,255,255,0.08)", line: "rgba(255,255,255,0.16)", play: "#ffffff" };

/** Every screened conjunction on one time axis, with what else happened when:
 * drag plans, detected manoeuvres, geomagnetic activity. The playhead is the
 * globe's clock. Click an event to select it, click elsewhere to go to that
 * moment; drag pans, wheel zooms. */
export function Timeline(props: { events: EventRow[] }) {
  const all = useGlobe((s) => s.events);
  const coverage = useGlobe((s) => s.coverage);
  const campaigns = useGlobe((s) => s.campaigns);
  const anomalies = useGlobe((s) => s.anomalies);
  const weather = useGlobe((s) => s.weather);
  const filters = useGlobe((s) => s.filters);
  const selected = useGlobe((s) => (s.selection?.kind === "event" ? s.selection.id : null));
  const now = useClock(1000);
  const from = useNow(60_000);
  const canvas = useRef<HTMLCanvasElement>(null);
  const [size, setSize] = useState({ w: 800, h: 178 });
  const [hover, setHover] = useState<{ e: EventRow; x: number; y: number } | null>(null);
  const drag = useRef<{ x: number; d: [number, number]; moved: boolean } | null>(null);

  const full = useMemo<[number, number]>(() => {
    const live = all.filter((e) => !e.retired);
    if (!live.length) return [now - 3 * DAY_MS, now + 7 * DAY_MS];
    return [live[0].tca - 6 * HOUR, live[live.length - 1].tca + 6 * HOUR];
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [all]);
  const [domain, setDomain] = useState(full);
  // only when the archive's range changes, not on every refresh of its data
  useEffect(() => setDomain(full), [full[0], full[1]]);

  useEffect(() => {
    const el = canvas.current!.parentElement!;
    const ro = new ResizeObserver(() => setSize({ w: el.clientWidth, h: el.clientHeight }));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const plotH = size.h - AXIS - LANE * LANES - 4;
  const x = useCallback((t: number) =>
    GUTTER + ((t - domain[0]) / (domain[1] - domain[0])) * (size.w - GUTTER - 8), [domain, size.w]);
  const tAt = (px: number) => domain[0] + ((px - GUTTER) / (size.w - GUTTER - 8)) * (domain[1] - domain[0]);
  const y = useCallback((pc: number | null) => {
    const v = Math.min(PC_HI, Math.max(PC_LO, Math.log10(Math.max(pc ?? 0, 1e-30))));
    return 6 + ((PC_HI - v) / (PC_HI - PC_LO)) * (plotH - 10);
  }, [plotH]);

  // Canvas, not SVG: twelve thousand marks. The static layer redraws only when
  // its data or the window changes; the playhead is a separate DOM line.
  useEffect(() => {
    const el = canvas.current!;
    const dpr = window.devicePixelRatio || 1;
    el.width = size.w * dpr; el.height = size.h * dpr;
    const g = el.getContext("2d")!;
    g.scale(dpr, dpr);
    g.clearRect(0, 0, size.w, size.h);
    g.font = "10.5px system-ui, sans-serif";
    g.textBaseline = "middle";
    const right = size.w - 8;

    g.fillStyle = C.dim;
    g.textAlign = "right";
    for (const p of [-4, -6, -8, -10, PC_LO]) {
      const yy = y(10 ** p);
      g.strokeStyle = p === -4 ? "rgba(231,106,110,0.5)" : p === -6 ? "rgba(236,154,60,0.4)" : C.faint;
      g.beginPath(); g.moveTo(GUTTER, yy); g.lineTo(right, yy); g.stroke();
      g.fillText(p === -4 ? "alert 1e-4" : p === -6 ? "watch 1e-6" : p === PC_LO ? `≤1e${p}` : `1e${p}`, GUTTER - 6, yy);
    }
    ["drag plans", "manoeuvres", "Ap index"].forEach((name, i) =>
      g.fillText(name, GUTTER - 6, plotH + LANE * (i + 0.5) + 2));

    g.save();
    g.beginPath(); g.rect(GUTTER, 0, right - GUTTER, size.h); g.clip();

    // time nobody screened: hatched and named, so it cannot pass for quiet
    g.lineWidth = 1;
    for (const [a, b] of coverage.length ? unscreened(coverage, domain[0], domain[1]) : []) {
      const l = x(a), w = x(b) - l;
      g.save();
      g.beginPath(); g.rect(l, 0, w, plotH); g.clip();
      g.strokeStyle = "rgba(255,255,255,0.07)";
      g.beginPath();
      for (let i = l - plotH; i < l + w; i += 9) { g.moveTo(i, plotH); g.lineTo(i + plotH, 0); }
      g.stroke();
      if (w > 76) { g.fillStyle = C.dim; g.textAlign = "center"; g.fillText("not screened", l + w / 2, plotH / 2); }
      g.restore();
    }

    // time grid
    const span = domain[1] - domain[0];
    const step = [HOUR, 3 * HOUR, 6 * HOUR, 12 * HOUR, DAY_MS, 2 * DAY_MS, 7 * DAY_MS, 30 * DAY_MS]
      .find((s) => (s / span) * (right - GUTTER) > 62) ?? 90 * DAY_MS;
    g.textAlign = "left";
    for (let t = Math.ceil(domain[0] / step) * step; t < domain[1]; t += step) {
      g.strokeStyle = C.faint;
      g.beginPath(); g.moveTo(x(t), 0); g.lineTo(x(t), size.h - AXIS); g.stroke();
      const iso = new Date(t).toISOString();
      g.fillStyle = C.dim;
      g.fillText(t % DAY_MS === 0 ? iso.slice(5, 10) : iso.slice(11, 16), x(t) + 3, size.h - AXIS / 2);
    }
    for (let i = 0; i <= LANES; i++) {
      g.strokeStyle = C.line;
      g.beginPath(); g.moveTo(GUTTER, plotH + i * LANE + 2); g.lineTo(right, plotH + i * LANE + 2); g.stroke();
    }

    // events: everything faint, what the filters pass on top in its risk colour
    g.fillStyle = "rgba(143,153,168,0.22)";
    for (const e of all) if (!e.retired) g.fillRect(x(e.tca) - 0.75, y(e.pc) - 0.75, 1.5, 1.5);
    for (const e of [...props.events].sort((a, b) => (a.pc ?? 0) - (b.pc ?? 0))) {
      g.fillStyle = RISK_COLOR[e.risk];
      g.beginPath(); g.arc(x(e.tca), y(e.pc), e.risk === "ALERT" ? 4 : e.risk === "WATCH" ? 3 : 2, 0, 7); g.fill();
    }
    const sel = all.find((e) => e.id === selected);
    if (sel) {
      g.strokeStyle = "#fff"; g.lineWidth = 1.5;
      g.beginPath(); g.arc(x(sel.tca), y(sel.pc), 7, 0, 7); g.stroke();
      g.lineWidth = 1;
    }

    // lanes
    const lane = (i: number) => plotH + i * LANE + 2;
    g.strokeStyle = PLAN_COLOR; g.setLineDash([4, 3]); g.lineWidth = 3;
    for (const c of campaigns) {
      g.globalAlpha = c.status === "certified" ? 1 : 0.4;
      g.beginPath(); g.moveTo(x(Date.parse(c.planned_at)), lane(0) + LANE / 2);
      g.lineTo(x(Date.parse(c.tca)), lane(0) + LANE / 2); g.stroke();
    }
    g.setLineDash([]); g.lineWidth = 1; g.globalAlpha = 0.8;
    g.fillStyle = "#7ae1d8";
    for (const a of anomalies) g.fillRect(x(Date.parse(a.epoch)) - 1, lane(1) + 3, 2, LANE - 6);
    for (const p of weather?.points ?? []) {
      if (p.ap == null) continue;
      const t = Date.parse(p.day), h = Math.min(1, p.ap / 50) * (LANE - 3);
      g.globalAlpha = p.observed ? 0.8 : 0.35;
      g.fillStyle = "#8abbff";
      g.fillRect(x(t) + 0.5, lane(2) + LANE - 1 - h, Math.max(1, x(t + DAY_MS) - x(t) - 1), h);
    }
    g.restore();
    g.globalAlpha = 1;
  }, [all, props.events, coverage, campaigns, anomalies, weather, selected, domain, size, x, y, plotH]);

  const near = (px: number, py: number) => {
    let best: EventRow | null = null, d = 64;
    for (const e of props.events) {
      const q = (x(e.tca) - px) ** 2 + (y(e.pc) - py) ** 2;
      if (q < d) { d = q; best = e; }
    }
    return best;
  };
  const local = (e: React.MouseEvent) => {
    const b = canvas.current!.getBoundingClientRect();
    return [e.clientX - b.left, e.clientY - b.top] as const;
  };

  // React attaches wheel listeners passively, so preventDefault needs a real one
  useEffect(() => {
    const el = canvas.current!;
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      const k = Math.exp(e.deltaY * 0.0015);
      setDomain(([a, b]) => {
        const t = a + ((e.offsetX - GUTTER) / (size.w - GUTTER - 8)) * (b - a);
        const span = Math.min(Math.max((b - a) * k, 2 * HOUR), 400 * DAY_MS);
        const u = (t - a) / (b - a);
        return [t - u * span, t + (1 - u) * span];
      });
    };
    el.addEventListener("wheel", onWheel, { passive: false });
    return () => el.removeEventListener("wheel", onWheel);
  }, [size.w]);

  const px = x(now);
  const clamp = (v: number) => Math.min(Math.max(v, GUTTER), size.w - 8);
  const band = filters.windowH === null ? null : [clamp(x(from)), clamp(x(from + filters.windowH * HOUR))];
  return (
    <>
      <canvas ref={canvas} style={{ width: "100%", height: "100%", display: "block", cursor: hover ? "pointer" : "default", touchAction: "none" }}
        aria-label="timeline of screened conjunctions; the conjunction list holds the same events"
        onDoubleClick={() => setDomain(full)}
        onPointerDown={(e) => {
          e.currentTarget.setPointerCapture(e.pointerId);
          drag.current = { x: e.clientX, d: domain, moved: false };
        }}
        onPointerMove={(e) => {
          const s = drag.current;
          if (s) {
            const dx = e.clientX - s.x;
            if (Math.abs(dx) > 3) s.moved = true;
            if (s.moved) {
              const dt = (dx / (size.w - GUTTER - 8)) * (s.d[1] - s.d[0]);
              setDomain([s.d[0] - dt, s.d[1] - dt]);
            }
            return;
          }
          const [mx, my] = local(e);
          const hit = near(mx, my);
          setHover(hit && { e: hit, x: mx, y: my });
        }}
        onPointerLeave={() => setHover(null)}
        onPointerUp={(e) => {
          const s = drag.current;
          drag.current = null;
          if (!s || s.moved) return;
          const [mx, my] = local(e);
          const hit = near(mx, my);
          if (hit) select({ kind: "event", id: hit.id });
          else if (mx > GUTTER) goTo(tAt(mx));
        }} />
      {px >= GUTTER && px <= size.w && (
        <div style={{ position: "absolute", left: px, top: 0, bottom: AXIS, width: 1, background: C.play, pointerEvents: "none" }} />
      )}
      {band && (
        <div style={{ position: "absolute", left: band[0], width: band[1] - band[0], top: 0, height: plotH, background: "rgba(76,144,240,0.09)", pointerEvents: "none" }} />
      )}
      {hover && (
        <div className="oc-tooltip" style={{
          top: Math.min(hover.y, size.h - 50),
          ...(hover.x > size.w - 260 ? { right: size.w - hover.x + 12 } : { left: hover.x + 12 }),
        }}>
          {RISK_ICON[hover.e.risk]} {hover.e.assetName} / {hover.e.objectName}
          <small>{f.utc(hover.e.tca)} · miss {f.dist(hover.e.missKm)} · Pc {f.pc(hover.e.pc)}</small>
        </div>
      )}
    </>
  );
}

import { useMemo, useRef, useState } from "react";

export interface Series {
  name: string;
  color: string; // CSS var reference, e.g. "var(--series-1)"
  points: { x: number; y: number }[];
}

/** Vertical event marker (e.g. "actual collision") — always labeled. */
export interface XAnnotation {
  x: number;
  label: string;
  color?: string;
}

/** Horizontal reference line (e.g. an alert threshold) — always labeled. */
export interface YRefLine {
  y: number;
  label: string;
  color?: string;
}

/** A filled interval between two curves — a calibrated quantile ribbon.
 * Drawn under the lines so a band never hides the estimate it brackets. */
export interface Band {
  name: string;
  color: string;
  opacity?: number;
  points: { x: number; lo: number; hi: number }[];
}

interface Hover {
  xPx: number;
  x: number;
  values: { name: string; color: string; y: number; yPx: number }[];
}

/** Multi-series line chart: 2px lines, hairline grid, crosshair + tooltip,
 * direct labels at line ends plus a legend (identity never color-alone). */
export function LineChart(props: {
  series: Series[];
  height?: number;
  yLog?: boolean;
  xLabel?: string;
  yLabel?: string;
  xFmt?: (v: number) => string;
  yFmt?: (v: number) => string;
  showLegend?: boolean;
  annotations?: XAnnotation[];
  refLines?: YRefLine[];
  bands?: Band[];
  /** Narrow panels: no end labels (the legend names the series), slim margins. */
  compact?: boolean;
}) {
  const {
    series, height = 240, yLog = false, bands = [],
    xFmt = (v) => v.toFixed(1),
    yFmt = (v) => (yLog ? v.toExponential(0) : v.toFixed(2)),
  } = props;
  const [width, setWidth] = useState(640);
  const [hover, setHover] = useState<Hover | null>(null);
  const wrapRef = useRef<HTMLDivElement | null>(null);

  const margin = props.compact
    ? { top: 8, right: 14, bottom: 34, left: 54 }
    : { top: 12, right: 110, bottom: 34, left: 58 };
  const iw = Math.max(width - margin.left - margin.right, 50);
  const ih = height - margin.top - margin.bottom;

  const { xs, ys, xTicks, yTicks, tf, endLabelY } = useMemo(() => {
    // annotations/ref lines participate in the domain so they always land
    // inside the plot (e.g. an event marker just past the last data point)
    const allX = series
      .flatMap((s) => s.points.map((p) => p.x))
      .concat(bands.flatMap((b) => b.points.map((p) => p.x)))
      .concat((props.annotations ?? []).map((a) => a.x));
    const allY = series
      .flatMap((s) => s.points.map((p) => p.y))
      .concat(bands.flatMap((b) => b.points.flatMap((p) => [p.lo, p.hi])))
      .concat((props.refLines ?? []).map((r) => r.y))
      .filter((v) => !yLog || v > 0);
    const tf = (v: number) => (yLog ? Math.log10(Math.max(v, 1e-12)) : v);
    const x0 = Math.min(...allX), x1 = Math.max(...allX);
    let y0 = Math.min(...allY.map(tf)), y1 = Math.max(...allY.map(tf));
    if (y0 === y1) { y0 -= 1; y1 += 1; }
    const padY = (y1 - y0) * 0.06;
    y0 -= padY; y1 += padY;
    const xs = (v: number) => ((v - x0) / (x1 - x0 || 1)) * iw;
    const ys = (v: number) => ih - ((tf(v) - y0) / (y1 - y0)) * ih;
    const nx = iw < 260 ? 2 : 4;
    const xTicks = Array.from({ length: nx + 1 }, (_, i) => x0 + ((x1 - x0) * i) / nx);
    const yTicks = Array.from({ length: 4 }, (_, i) => {
      const t = y0 + ((y1 - y0) * (i + 0.5)) / 4;
      return yLog ? 10 ** t : t;
    });
    // End-label vertical positions, pushed apart so two series finishing at
    // the same height stay readable.
    const raw = series.map((s) => {
      const pts = yLog ? s.points.filter((p) => p.y > 0) : s.points;
      return pts.length ? ys(pts[pts.length - 1].y) : null;
    });
    const order = raw
      .map((y, i) => ({ y, i }))
      .filter((o): o is { y: number; i: number } => o.y !== null)
      .sort((a, b) => a.y - b.y);
    const MIN_GAP = 13;
    for (let k = 1; k < order.length; k++) {
      if (order[k].y - order[k - 1].y < MIN_GAP) order[k].y = order[k - 1].y + MIN_GAP;
    }
    const endLabelY = [...raw];
    for (const o of order) endLabelY[o.i] = o.y;

    return { xs, ys, xTicks, yTicks, tf, endLabelY };
  }, [series, bands, iw, ih, yLog, props.annotations, props.refLines]);

  const onMove = (e: React.MouseEvent<SVGRectElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const mx = ((e.clientX - rect.left) / rect.width) * iw;
    const nearest = series.filter((s) => s.points.length).map((s) => ({
      s, p: s.points.reduce((a, b) => (Math.abs(xs(b.x) - mx) < Math.abs(xs(a.x) - mx) ? b : a)),
    }));
    if (!nearest.length) return;
    const px = xs(nearest.reduce((a, b) =>
      (Math.abs(xs(b.p.x) - mx) < Math.abs(xs(a.p.x) - mx) ? b : a)).p.x);
    // a series that does not reach this x (observed vs forecast) has no value here
    const here = nearest.filter(({ p }) => Math.abs(xs(p.x) - px) < 12);
    setHover({
      xPx: px, x: here[0].p.x,
      values: here.map(({ s, p }) => ({ name: s.name, color: s.color, y: p.y, yPx: ys(p.y) })),
    });
  };

  return (
    <div
      className="chart-wrap"
      ref={(el) => {
        wrapRef.current = el;
        if (el && Math.abs(el.clientWidth - width) > 2) setWidth(el.clientWidth);
      }}
    >
      <svg width="100%" height={height} viewBox={`0 0 ${width} ${height}`}
        onMouseLeave={() => setHover(null)}>
        <g transform={`translate(${margin.left},${margin.top})`}>
          {/* hairline grid + tick labels */}
          {yTicks.map((t, i) => (
            <g key={i} className="fade-in" style={{ animationDelay: `${i * 0.05}s` }}>
              <line x1={0} x2={iw} y1={ys(t)} y2={ys(t)} stroke="var(--grid)" strokeWidth={1} />
              <text x={-8} y={ys(t) + 4} textAnchor="end" fontSize={11}
                fill="var(--text-muted)" style={{ fontVariantNumeric: "tabular-nums" }}>
                {yFmt(t)}
              </text>
            </g>
          ))}
          {xTicks.map((t, i) => (
            <text key={i} x={xs(t)} y={ih + 20} textAnchor="middle" fontSize={11}
              fill="var(--text-muted)" style={{ fontVariantNumeric: "tabular-nums" }}>
              {xFmt(t)}
            </text>
          ))}
          <line x1={0} x2={iw} y1={ih} y2={ih} stroke="var(--baseline)" strokeWidth={1} />

          {/* horizontal reference lines (thresholds) — labeled, recessive */}
          {props.refLines?.map((r) => (
            <g key={`ref-${r.label}`} className="fade-in" style={{ animationDelay: "0.5s" }}>
              <line x1={0} x2={iw} y1={ys(r.y)} y2={ys(r.y)}
                stroke={r.color ?? "var(--text-muted)"} strokeWidth={1}
                strokeDasharray="6 4" opacity={0.75} />
              {/* label on the left — series end labels own the right edge */}
              <text x={4} y={ys(r.y) - 5} fontSize={10.5}
                fill={r.color ?? "var(--text-muted)"}>
                {r.label}
              </text>
            </g>
          ))}

          {/* vertical event markers — labeled, never color alone */}
          {props.annotations?.map((a) => {
            // Label sits left of the marker, unless that would run it off the
            // plot — a marker near the y axis is exactly where an operating
            // point tends to land.
            const flip = xs(a.x) < 70;
            return (
              <g key={`ann-${a.label}`} className="fade-in" style={{ animationDelay: "0.65s" }}>
                <line x1={xs(a.x)} x2={xs(a.x)} y1={0} y2={ih}
                  stroke={a.color ?? "var(--text-muted)"} strokeWidth={1.5}
                  strokeDasharray="2 3" />
                <text x={xs(a.x) + (flip ? 6 : -6)} y={12}
                  textAnchor={flip ? "start" : "end"} fontSize={10.5}
                  fill={a.color ?? "var(--text-muted)"}>
                  {a.label}
                </text>
              </g>
            );
          })}

          {/* calibrated ribbons, under the lines they bracket */}
          {bands.map((b, bi) => {
            const pts = yLog ? b.points.filter((p) => p.lo > 0 && p.hi > 0) : b.points;
            if (pts.length < 2) return null;
            const top = pts.map((p, i) => `${i ? "L" : "M"}${xs(p.x).toFixed(1)},${ys(p.hi).toFixed(1)}`).join("");
            const bottom = [...pts].reverse().map((p) => `L${xs(p.x).toFixed(1)},${ys(p.lo).toFixed(1)}`).join("");
            return (
              <path key={b.name} d={`${top}${bottom}Z`} fill={b.color}
                opacity={b.opacity ?? 0.14} stroke="none" className="fade-in"
                style={{ animationDelay: `${0.2 + bi * 0.1}s` }} />
            );
          })}

          {/* series lines + direct end labels, drawn in with a stagger.
              End labels are nudged apart when two lines finish at nearly the
              same height, which they do whenever one series is a reference
              the others are meant to converge on. */}
          {series.map((s, si) => {
            const pts = yLog ? s.points.filter((p) => p.y > 0) : s.points;
            if (!pts.length) return null;
            const labelY = endLabelY[si];
            const d = pts
              .map((p, i) => `${i ? "L" : "M"}${xs(p.x).toFixed(1)},${ys(p.y).toFixed(1)}`)
              .join("");
            const end = pts[pts.length - 1];
            return (
              <g key={s.name}>
                <path d={d} fill="none" stroke={s.color} strokeWidth={2}
                  strokeLinecap="round" strokeLinejoin="round"
                  pathLength={1} className="draw-in"
                  style={{ animationDelay: `${si * 0.15}s` }} />
                <circle cx={xs(end.x)} cy={ys(end.y)} r={3}
                  fill={s.color} stroke="var(--surface-1)" strokeWidth={2}
                  className="svg-pop" style={{ animationDelay: `${0.9 + si * 0.15}s` }} />
                {!props.compact && (
                  <text x={xs(end.x) + 8} y={(labelY ?? ys(end.y)) + 4} fontSize={11.5}
                    fill="var(--text-secondary)" className="fade-in"
                    style={{ animationDelay: `${0.9 + si * 0.15}s` }}>
                    {s.name}
                  </text>
                )}
              </g>
            );
          })}

          {/* crosshair */}
          {hover && (
            <g pointerEvents="none">
              <line x1={hover.xPx} x2={hover.xPx} y1={0} y2={ih}
                stroke="var(--baseline)" strokeWidth={1} strokeDasharray="3 3" />
              {hover.values.map((v) => (
                <circle key={v.name} cx={hover.xPx} cy={v.yPx} r={4}
                  fill={v.color} stroke="var(--surface-1)" strokeWidth={2} />
              ))}
            </g>
          )}

          {/* hover capture layer (bigger than the marks) */}
          <rect x={0} y={0} width={iw} height={ih} fill="transparent"
            onMouseMove={onMove} />

          {props.yLabel && (
            <text transform={`rotate(-90) translate(${-ih / 2},${-44})`} textAnchor="middle"
              fontSize={11} fill="var(--text-muted)">
              {props.yLabel}
            </text>
          )}
          {props.xLabel && (
            <text x={iw / 2} y={ih + 32} textAnchor="middle" fontSize={11}
              fill="var(--text-muted)">
              {props.xLabel}
            </text>
          )}
        </g>
      </svg>

      {hover && wrapRef.current && (
        <div className="chart-tooltip"
          style={{ left: margin.left + hover.xPx, top: margin.top + 10 }}>
          <div>{props.xLabel ?? "x"}: <b>{xFmt(hover.x)}</b></div>
          {hover.values.map((v) => (
            <div key={v.name} style={{ display: "flex", alignItems: "center", gap: 6 }}>
              <span className="swatch" style={{ background: v.color, width: 8, height: 8, borderRadius: 2 }} />
              {v.name}: <b>{yFmt(v.y)}</b>
            </div>
          ))}
        </div>
      )}

      {props.showLegend !== false && series.length > 1 && (
        <div className="legend">
          {series.map((s) => (
            <div className="item" key={s.name}>
              <span className="swatch" style={{ background: s.color }} />
              {s.name}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

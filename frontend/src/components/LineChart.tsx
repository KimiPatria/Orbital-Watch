import { useMemo, useRef, useState } from "react";

export interface Series {
  name: string;
  color: string; // CSS var reference, e.g. "var(--series-1)"
  points: { x: number; y: number }[];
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
}) {
  const {
    series, height = 240, yLog = false,
    xFmt = (v) => v.toFixed(1),
    yFmt = (v) => (yLog ? v.toExponential(0) : v.toFixed(2)),
  } = props;
  const [width, setWidth] = useState(640);
  const [hover, setHover] = useState<Hover | null>(null);
  const wrapRef = useRef<HTMLDivElement | null>(null);

  const margin = { top: 12, right: 110, bottom: 34, left: 58 };
  const iw = Math.max(width - margin.left - margin.right, 50);
  const ih = height - margin.top - margin.bottom;

  const { xs, ys, xTicks, yTicks, tf } = useMemo(() => {
    const allX = series.flatMap((s) => s.points.map((p) => p.x));
    const allY = series.flatMap((s) => s.points.map((p) => p.y)).filter((v) => !yLog || v > 0);
    const tf = (v: number) => (yLog ? Math.log10(Math.max(v, 1e-12)) : v);
    const x0 = Math.min(...allX), x1 = Math.max(...allX);
    let y0 = Math.min(...allY.map(tf)), y1 = Math.max(...allY.map(tf));
    if (y0 === y1) { y0 -= 1; y1 += 1; }
    const padY = (y1 - y0) * 0.06;
    y0 -= padY; y1 += padY;
    const xs = (v: number) => ((v - x0) / (x1 - x0 || 1)) * iw;
    const ys = (v: number) => ih - ((tf(v) - y0) / (y1 - y0)) * ih;
    const xTicks = Array.from({ length: 5 }, (_, i) => x0 + ((x1 - x0) * i) / 4);
    const yTicks = Array.from({ length: 4 }, (_, i) => {
      const t = y0 + ((y1 - y0) * (i + 0.5)) / 4;
      return yLog ? 10 ** t : t;
    });
    return { xs, ys, xTicks, yTicks, tf };
  }, [series, iw, ih, yLog]);

  const onMove = (e: React.MouseEvent<SVGRectElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const mx = ((e.clientX - rect.left) / rect.width) * iw;
    const values: Hover["values"] = [];
    let bestX = 0;
    for (const s of series) {
      if (!s.points.length) continue;
      let best = s.points[0];
      for (const p of s.points) {
        if (Math.abs(xs(p.x) - mx) < Math.abs(xs(best.x) - mx)) best = p;
      }
      bestX = best.x;
      values.push({ name: s.name, color: s.color, y: best.y, yPx: ys(best.y) });
    }
    if (values.length) setHover({ xPx: xs(bestX), x: bestX, values });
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
            <g key={i}>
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

          {/* series lines + direct end labels */}
          {series.map((s) => {
            const pts = yLog ? s.points.filter((p) => p.y > 0) : s.points;
            if (!pts.length) return null;
            const d = pts
              .map((p, i) => `${i ? "L" : "M"}${xs(p.x).toFixed(1)},${ys(p.y).toFixed(1)}`)
              .join("");
            const end = pts[pts.length - 1];
            return (
              <g key={s.name}>
                <path d={d} fill="none" stroke={s.color} strokeWidth={2}
                  strokeLinecap="round" strokeLinejoin="round" />
                <circle cx={xs(end.x)} cy={ys(end.y)} r={3}
                  fill={s.color} stroke="var(--surface-1)" strokeWidth={2} />
                <text x={xs(end.x) + 8} y={ys(end.y) + 4} fontSize={11.5}
                  fill="var(--text-secondary)">
                  {s.name}
                </text>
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

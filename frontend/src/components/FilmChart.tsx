import { useMemo, useState } from "react";
import type { FilmFrame } from "../fsw";

/* A chart for a film, not for a report.
 *
 * Deliberately not `LineChart`: that component animates its paths in on every
 * data change and searches all points on hover, both of which are right for a
 * static figure and wrong for something redrawn beside a playhead. This one
 * has no entrance animation, one job, and a playhead. */

export interface FilmSeries {
  name: string;
  color: string;
  pick: (f: FilmFrame) => number | null;
  /** Dashed, for a commanded or planned quantity as opposed to an achieved
   * one. The repo's convention: a plan is drawn dashed everywhere. */
  dashed?: boolean;
}

export function FilmChart(props: {
  frames: FilmFrame[];
  series: FilmSeries[];
  idx: number;
  height?: number;
  yFmt?: (v: number) => string;
  yLabel?: string;
  logY?: boolean;
  /** Shade the stretches where the vehicle is in shadow. */
  shadeEclipse?: boolean;
  onSeek?: (i: number) => void;
}) {
  const { frames, series, idx, height = 132, logY = false } = props;
  const yFmt = props.yFmt ?? ((v: number) => v.toFixed(2));
  // Measured, not a fixed viewBox scaled with preserveAspectRatio="none":
  // that would stretch the tick labels horizontally along with the plot.
  const [W, setW] = useState(900);
  const m = { top: 10, right: 8, bottom: 16, left: 52 };
  const iw = W - m.left - m.right;
  const ih = height - m.top - m.bottom;

  const { paths, ys, yTicks, eclipse } = useMemo(() => {
    const tf = (v: number) => (logY ? Math.log10(Math.max(v, 1e-9)) : v);
    const all: number[] = [];
    for (const s of series) {
      for (const f of frames) {
        const v = s.pick(f);
        if (v != null && Number.isFinite(v) && (!logY || v > 0)) all.push(tf(v));
      }
    }
    let y0 = all.length ? Math.min(...all) : 0;
    let y1 = all.length ? Math.max(...all) : 1;
    if (y0 === y1) { y0 -= 1; y1 += 1; }
    const pad = (y1 - y0) * 0.08;
    y0 -= pad; y1 += pad;

    const xs = (i: number) => (i / Math.max(frames.length - 1, 1)) * iw;
    const ys = (v: number) => ih - ((tf(v) - y0) / (y1 - y0)) * ih;

    // Gaps matter: a null is "this quantity does not exist here", and joining
    // across it would invent a line through data that was never recorded.
    const paths = series.map((s) => {
      let d = "";
      let pen = false;
      frames.forEach((f, i) => {
        const v = s.pick(f);
        if (v == null || !Number.isFinite(v) || (logY && v <= 0)) { pen = false; return; }
        d += `${pen ? "L" : "M"}${xs(i).toFixed(1)},${ys(v).toFixed(1)}`;
        pen = true;
      });
      return d;
    });

    const yTicks = Array.from({ length: 3 }, (_, i) => {
      const t = y0 + ((y1 - y0) * (i + 0.5)) / 3;
      return logY ? 10 ** t : t;
    });

    // Eclipse runs, collapsed to spans so the shading is a few rects rather
    // than one per sample.
    const eclipse: { x: number; w: number }[] = [];
    if (props.shadeEclipse) {
      let start: number | null = null;
      frames.forEach((f, i) => {
        if (f.eclipsed && start === null) start = i;
        if (!f.eclipsed && start !== null) {
          eclipse.push({ x: xs(start), w: xs(i) - xs(start) });
          start = null;
        }
      });
      if (start !== null) eclipse.push({ x: xs(start), w: xs(frames.length - 1) - xs(start) });
    }

    return { paths, ys, yTicks, eclipse };
  }, [frames, series, iw, ih, logY, props.shadeEclipse]);

  const xAt = (i: number) => (i / Math.max(frames.length - 1, 1)) * iw;
  const playX = xAt(idx);

  const seek = (e: React.MouseEvent<SVGRectElement>) => {
    if (!props.onSeek) return;
    const r = e.currentTarget.getBoundingClientRect();
    const frac = (e.clientX - r.left) / r.width;
    props.onSeek(Math.round(frac * (frames.length - 1)));
  };

  const cur = frames[Math.min(Math.max(idx, 0), frames.length - 1)];

  return (
    <div className="film-chart"
      ref={(el) => { if (el && Math.abs(el.clientWidth - W) > 2) setW(el.clientWidth); }}>
      <svg viewBox={`0 0 ${W} ${height}`} width="100%" height={height}>
        <g transform={`translate(${m.left},${m.top})`}>
          {eclipse.map((e, i) => (
            <rect key={i} x={e.x} y={0} width={e.w} height={ih}
              fill="#ffffff" opacity={0.045} />
          ))}
          {yTicks.map((t, i) => (
            <g key={i}>
              <line x1={0} x2={iw} y1={ys(t)} y2={ys(t)} stroke="var(--grid)" strokeWidth={1}
                vectorEffect="non-scaling-stroke" />
              <text x={-6} y={ys(t) + 3.5} textAnchor="end" fontSize={10}
                fill="var(--text-muted)"
                style={{ fontVariantNumeric: "tabular-nums" }}>{yFmt(t)}</text>
            </g>
          ))}
          <line x1={0} x2={iw} y1={ih} y2={ih} stroke="var(--baseline)" strokeWidth={1}
            vectorEffect="non-scaling-stroke" />

          {paths.map((d, i) => (
            <path key={i} d={d} fill="none" stroke={series[i].color}
              strokeWidth={series[i].dashed ? 1.4 : 1.8}
              strokeDasharray={series[i].dashed ? "5 4" : undefined}
              strokeLinejoin="round" vectorEffect="non-scaling-stroke" />
          ))}

          <line x1={playX} x2={playX} y1={0} y2={ih} stroke="var(--text-primary)"
            strokeWidth={1} opacity={0.85} vectorEffect="non-scaling-stroke" />
          {series.map((s, i) => {
            const v = cur ? s.pick(cur) : null;
            if (v == null || !Number.isFinite(v) || (logY && v <= 0)) return null;
            return <circle key={i} cx={playX} cy={ys(v)} r={3} fill={s.color}
              stroke="var(--surface-1)" strokeWidth={1.5} />;
          })}

          <rect x={0} y={0} width={iw} height={ih} fill="transparent"
            style={{ cursor: props.onSeek ? "col-resize" : "default" }}
            onMouseDown={seek}
            onMouseMove={(e) => { if (e.buttons === 1) seek(e); }} />
        </g>
      </svg>
      <div className="film-chart-legend">
        {props.yLabel && <span className="unit">{props.yLabel}</span>}
        {series.map((s) => {
          const v = cur ? s.pick(cur) : null;
          return (
            <span className="item" key={s.name}>
              <i style={{ background: s.color, opacity: s.dashed ? 0.6 : 1 }} />
              {s.name}
              <b>{v == null || !Number.isFinite(v) ? "—" : yFmt(v)}</b>
            </span>
          );
        })}
      </div>
    </div>
  );
}

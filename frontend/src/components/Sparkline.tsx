/** Tiny single-series trend line for table rows. Values may contain nulls
 * (days with no events); those break the line rather than plotting zero. */
export function Sparkline(props: {
  values: (number | null)[];
  width?: number;
  height?: number;
  log?: boolean;
  title?: string;
}) {
  const { values, width = 110, height = 26, log = false } = props;
  const nums = values.filter((v): v is number => v != null && isFinite(v));
  if (nums.length === 0) {
    return <span className="muted" title={props.title}>—</span>;
  }
  const tf = (v: number) => (log ? Math.log10(Math.max(v, 1e-12)) : v);
  const lo = Math.min(...nums.map(tf));
  const hi = Math.max(...nums.map(tf));
  const span = hi - lo || 1;
  const pad = 3;
  const n = values.length;
  const px = (i: number) => pad + (i / Math.max(n - 1, 1)) * (width - 2 * pad);
  const py = (v: number) => height - pad - ((tf(v) - lo) / span) * (height - 2 * pad);

  // Build path segments, breaking at nulls
  let d = "";
  let pen = false;
  values.forEach((v, i) => {
    if (v == null || !isFinite(v)) {
      pen = false;
      return;
    }
    d += `${pen ? "L" : "M"}${px(i).toFixed(1)},${py(v).toFixed(1)}`;
    pen = true;
  });
  const last = [...values].reverse().findIndex((v) => v != null && isFinite(v));
  const lastIdx = last === -1 ? -1 : values.length - 1 - last;

  return (
    <svg width={width} height={height} role="img" aria-label={props.title}>
      {props.title && <title>{props.title}</title>}
      <path d={d} fill="none" stroke="var(--series-1)" strokeWidth={1.6}
        strokeLinecap="round" strokeLinejoin="round"
        pathLength={1} className="draw-in" style={{ animationDuration: "0.9s" }} />
      {lastIdx >= 0 && (
        <circle cx={px(lastIdx)} cy={py(values[lastIdx] as number)} r={2.5}
          fill="var(--series-1)" stroke="var(--surface-1)" strokeWidth={1.5}
          className="svg-pop" style={{ animationDelay: "0.6s" }} />
      )}
    </svg>
  );
}

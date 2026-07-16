import { useMemo } from "react";

/** Encounter-plane view: the combined position-uncertainty ellipse (1/2/3
 * sigma) with the hard-body circle at the asset origin and the projected
 * miss vector. Axes: x = miss direction, y = out-of-plane. This is the
 * honest picture behind the Pc number — the ellipse is *modeled* from TLE
 * age, and the caption says so. */
export function EncounterPlane(props: {
  cov: number[][]; // 2x2 covariance, km^2
  mu: number[]; // projected miss vector [d, 0], km
  hbrKm: number;
  size?: number;
}) {
  const { cov, mu, hbrKm, size = 380 } = props;

  const geo = useMemo(() => {
    // Eigen-decomposition of the symmetric 2x2 covariance
    const [a, b] = [cov[0][0], cov[0][1]];
    const d = cov[1][1];
    const tr = a + d;
    const det = a * d - b * b;
    const disc = Math.sqrt(Math.max(tr * tr / 4 - det, 0));
    const l1 = tr / 2 + disc;
    const l2 = tr / 2 - disc;
    const angle = Math.atan2(l1 - a, b || 1e-12); // radians, major axis
    return {
      s1: Math.sqrt(Math.max(l1, 1e-12)),
      s2: Math.sqrt(Math.max(l2, 1e-12)),
      angleDeg: (angle * 180) / Math.PI,
    };
  }, [cov]);

  // Fit 3-sigma ellipse + miss point + HBR into the viewport
  const extent = Math.max(3 * geo.s1, Math.abs(mu[0]) + geo.s1, hbrKm * 2, 0.5) * 1.25;
  const scale = size / 2 / extent;
  const cx = size / 2;
  const cy = size / 2;

  const missX = cx + mu[0] * scale;
  const gridStep = niceStep(extent);

  const gridLines: number[] = [];
  for (let v = gridStep; v < extent; v += gridStep) gridLines.push(v, -v);

  return (
    <div>
      <svg width="100%" viewBox={`0 0 ${size} ${size}`} style={{ maxWidth: 460 }}>
        {/* grid */}
        {gridLines.map((v, i) => (
          <g key={i}>
            <line x1={cx + v * scale} x2={cx + v * scale} y1={0} y2={size}
              stroke="var(--grid)" strokeWidth={1} />
            <line y1={cy + v * scale} y2={cy + v * scale} x1={0} x2={size}
              stroke="var(--grid)" strokeWidth={1} />
          </g>
        ))}
        <line x1={cx} x2={cx} y1={0} y2={size} stroke="var(--baseline)" strokeWidth={1} />
        <line y1={cy} y2={cy} x1={0} x2={size} stroke="var(--baseline)" strokeWidth={1} />

        {/* uncertainty ellipses centered on the miss point (combined cov) */}
        {[3, 2, 1].map((k) => (
          <ellipse key={k}
            cx={missX} cy={cy}
            rx={k * geo.s1 * scale} ry={k * geo.s2 * scale}
            transform={`rotate(${geo.angleDeg} ${missX} ${cy})`}
            fill={k === 1 ? "rgba(57,135,229,0.18)" : "none"}
            stroke="var(--series-1)" strokeWidth={k === 1 ? 2 : 1}
            strokeDasharray={k === 1 ? undefined : "4 4"}
            opacity={k === 1 ? 1 : 0.55}
          />
        ))}

        {/* combined hard-body circle at the asset */}
        <circle cx={cx} cy={cy} r={Math.max(hbrKm * scale, 4)}
          fill="rgba(213,81,129,0.25)" stroke="var(--series-3)" strokeWidth={2} />

        {/* secondary at closest approach */}
        <circle cx={missX} cy={cy} r={4.5} fill="var(--series-1)"
          stroke="var(--surface-1)" strokeWidth={2} />

        {/* labels — ink tokens, marks carry the color */}
        <text x={cx + 6} y={cy - 8} fontSize={11} fill="var(--text-secondary)">asset + HBR</text>
        <text x={missX + 8} y={cy + 16} fontSize={11} fill="var(--text-secondary)">secondary</text>
        <text x={6} y={size - 8} fontSize={10.5} fill="var(--text-muted)">
          grid {gridStep < 1 ? gridStep * 1000 + " m" : gridStep + " km"} · x = miss direction · y = out-of-plane
        </text>
      </svg>
      <div className="legend">
        <div className="item"><span className="swatch" style={{ background: "var(--series-1)" }} />modeled 1–3σ uncertainty (combined)</div>
        <div className="item"><span className="swatch" style={{ background: "var(--series-3)" }} />hard-body radius</div>
      </div>
    </div>
  );
}

function niceStep(extent: number): number {
  const raw = extent / 3;
  const pow = 10 ** Math.floor(Math.log10(raw));
  for (const m of [1, 2, 5, 10]) {
    if (raw <= m * pow) return m * pow;
  }
  return 10 * pow;
}

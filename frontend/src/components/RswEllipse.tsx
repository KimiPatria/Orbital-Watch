import { useMemo } from "react";

/** One 2-D projection of an RSW position covariance: PI-GAT's full
 * (correlated) covariance against v2's axis-aligned one, both at the
 * nominal end of the band.
 *
 * TLE error is a needle: along-track (S) sigma is tens of km, radial and
 * cross-track a fraction of one. At one km-per-pixel scale on both axes the
 * ellipses are lines and the correlation is invisible, so the vertical axis
 * is exaggerated and the plot says by how much. An axis rescale maps an
 * ellipse to an ellipse and leaves the correlation coefficient unchanged, so
 * the tilt seen here is the real sign and strength of the coupling, not its
 * true angle (which the caption gives in km). */

const IDX = { R: 0, S: 1, W: 2 } as const;
type Axis = keyof typeof IDX;

/** 2x2 sub-covariance [[xx, xy], [xy, yy]] of a 3x3 RSW covariance. */
export function project(cov: number[][], x: Axis, y: Axis): number[][] {
  const i = IDX[x], j = IDX[y];
  return [[cov[i][i], cov[i][j]], [cov[j][i], cov[j][j]]];
}

/** Major-axis angle (deg, from +x) and sigmas, as EncounterPlane decomposes
 * a symmetric 2x2 covariance. */
export function eigen2(m: number[][]) {
  const [a, b] = [m[0][0], m[0][1]];
  const d = m[1][1];
  const tr = a + d;
  const disc = Math.sqrt(Math.max((tr * tr) / 4 - (a * d - b * b), 0));
  const l1 = tr / 2 + disc;
  const l2 = tr / 2 - disc;
  return {
    s1: Math.sqrt(Math.max(l1, 0)),
    s2: Math.sqrt(Math.max(l2, 0)),
    angleDeg: (Math.atan2(l1 - a, b || 1e-300) * 180) / Math.PI,
  };
}

function corr(m: number[][]): number {
  const den = Math.sqrt(m[0][0] * m[1][1]);
  return den > 0 ? m[0][1] / den : 0;
}

/** Boundary of the k-sigma ellipse in km, via the Cholesky factor (exact
 * under any later per-axis scaling, unlike a rotated SVG <ellipse>). */
function boundary(m: number[][], k = 1, n = 96): [number, number][] {
  const l11 = Math.sqrt(Math.max(m[0][0], 0));
  const l21 = l11 > 0 ? m[0][1] / l11 : 0;
  const l22 = Math.sqrt(Math.max(m[1][1] - l21 * l21, 0));
  const pts: [number, number][] = [];
  for (let t = 0; t <= n; t++) {
    const a = (2 * Math.PI * t) / n;
    const c = Math.cos(a), s = Math.sin(a);
    pts.push([k * l11 * c, k * (l21 * c + l22 * s)]);
  }
  return pts;
}

function niceStep(extent: number): number {
  const raw = extent / 2.5;
  const pow = 10 ** Math.floor(Math.log10(raw));
  for (const m of [1, 2, 5, 10]) if (raw <= m * pow) return m * pow;
  return 10 * pow;
}

const fmtKm = (v: number) => {
  const a = Math.abs(v);
  if (a === 0) return "0";
  if (a >= 10) return v.toFixed(0);
  if (a >= 1) return v.toFixed(1);
  if (a >= 0.1) return v.toFixed(2);
  return v.toPrecision(1);
};

export function RswEllipse(props: {
  /** 3x3 RSW covariance, km^2 (PI-GAT). */
  cov: number[][];
  /** 3x3 diagonal RSW covariance, km^2 (v2). */
  v2cov: number[][];
  x: Axis;
  y: Axis;
  width?: number;
  height?: number;
}) {
  const { cov, v2cov, x, y, width = 400, height = 250 } = props;

  const g = useMemo(() => {
    const P = project(cov, x, y);
    const V = project(v2cov, x, y);
    const sx = Math.max(Math.sqrt(P[0][0]), Math.sqrt(V[0][0]));
    const sy = Math.max(Math.sqrt(P[1][1]), Math.sqrt(V[1][1]));
    // 2-sigma of the wider model fits with a little air
    const ex = 2.25 * sx || 1;
    const ey = 2.25 * sy || 1;
    return { P, V, ex, ey, eig: eigen2(P), rho: corr(P) };
  }, [cov, v2cov, x, y]);

  const m = { top: 10, right: 12, bottom: 30, left: 46 };
  const iw = width - m.left - m.right;
  const ih = height - m.top - m.bottom;
  const cx = m.left + iw / 2;
  const cy = m.top + ih / 2;
  const px = (vx: number) => cx + (vx / g.ex) * (iw / 2);
  const py = (vy: number) => cy - (vy / g.ey) * (ih / 2);
  const path = (pts: [number, number][]) =>
    pts.map(([a, b], i) => `${i ? "L" : "M"}${px(a).toFixed(1)},${py(b).toFixed(1)}`).join("") + "Z";

  // vertical exaggeration = (px per km on y) / (px per km on x)
  const exaggeration = (ih / 2 / g.ey) / (iw / 2 / g.ex);
  const stepX = niceStep(g.ex);
  const stepY = niceStep(g.ey);
  const ticks = (ext: number, step: number) => {
    const out: number[] = [];
    for (let v = step; v < ext * 0.999; v += step) out.push(v, -v);
    return out;
  };

  const sP = [Math.sqrt(g.P[0][0]), Math.sqrt(g.P[1][1])];
  const sV = [Math.sqrt(g.V[0][0]), Math.sqrt(g.V[1][1])];
  const areaRatio = Math.sqrt(
    Math.max(g.P[0][0] * g.P[1][1] - g.P[0][1] ** 2, 0) /
      Math.max(g.V[0][0] * g.V[1][1] - g.V[0][1] ** 2, 1e-300),
  );

  return (
    <div>
      <svg width="100%" viewBox={`0 0 ${width} ${height}`} style={{ maxWidth: width }}
        role="img"
        aria-label={`${x}-${y} projection: PI-GAT correlation ${g.rho.toFixed(2)}, v2 axis-aligned`}>
        {/* grid */}
        {ticks(g.ex, stepX).map((v) => (
          <g key={`x${v}`}>
            <line x1={px(v)} x2={px(v)} y1={m.top} y2={m.top + ih} stroke="var(--grid)" />
            {v > 0 && (
              <text x={px(v)} y={m.top + ih + 14} fontSize={10} textAnchor="middle"
                fill="var(--text-muted)">{fmtKm(v)}</text>
            )}
          </g>
        ))}
        {ticks(g.ey, stepY).map((v) => (
          <g key={`y${v}`}>
            <line x1={m.left} x2={m.left + iw} y1={py(v)} y2={py(v)} stroke="var(--grid)" />
            <text x={m.left - 6} y={py(v) + 3.5} fontSize={10} textAnchor="end"
              fill="var(--text-muted)">{fmtKm(v)}</text>
          </g>
        ))}
        <line x1={m.left} x2={m.left + iw} y1={cy} y2={cy} stroke="var(--baseline)" />
        <line x1={cx} x2={cx} y1={m.top} y2={m.top + ih} stroke="var(--baseline)" />

        {/* v2: axis-aligned by construction (no off-diagonal terms) */}
        <path d={path(boundary(g.V, 1))} fill="none" stroke="var(--series-2)"
          strokeWidth={2} strokeDasharray="6 4" className="fade-in" />
        {/* PI-GAT: 1 sigma filled, 2 sigma hairline */}
        <path d={path(boundary(g.P, 2))} fill="none" stroke="var(--series-1)"
          strokeWidth={1} strokeDasharray="1 3" opacity={0.7} className="fade-in"
          style={{ animationDelay: "0.15s" }} />
        <path d={path(boundary(g.P, 1))} fill="rgba(57,135,229,0.18)"
          stroke="var(--series-1)" strokeWidth={2} className="fade-in"
          style={{ animationDelay: "0.1s" }} />

        <text x={m.left + iw} y={cy - 6} fontSize={10.5} textAnchor="end"
          fill="var(--text-muted)">{x} km</text>
        <text x={cx + 6} y={m.top + 10} fontSize={10.5} fill="var(--text-muted)">{y} km</text>
        {exaggeration > 1.5 && (
          <text x={m.left + 4} y={m.top + ih - 6} fontSize={10} fill="var(--text-muted)">
            {y} axis stretched ×{exaggeration >= 100 ? exaggeration.toFixed(0) : exaggeration.toFixed(1)}
          </text>
        )}
      </svg>
      <div className="sub" style={{ lineHeight: 1.55, marginTop: 4 }}>
        <span style={{ color: "var(--series-1)" }}>●</span> PI-GAT ρ<sub>{x}{y}</sub>{" "}
        <b className="mono">{g.rho >= 0 ? "+" : ""}{g.rho.toFixed(2)}</b>, σ<sub>{x}</sub>{" "}
        <span className="mono">{fmtKm(sP[0])}</span> / σ<sub>{y}</sub>{" "}
        <span className="mono">{fmtKm(sP[1])}</span> km
        {" · "}
        <span style={{ color: "var(--series-2)" }}>●</span> v2 ρ 0 (diagonal), σ<sub>{x}</sub>{" "}
        <span className="mono">{fmtKm(sV[0])}</span> / σ<sub>{y}</sub>{" "}
        <span className="mono">{fmtKm(sV[1])}</span> km
        <br />
        Ellipse area PI-GAT / v2: <span className="mono">{areaRatio.toFixed(3)}</span>.
        True-scale major-axis tilt from {x}:{" "}
        <span className="mono">{((((g.eig.angleDeg % 180) + 270) % 180) - 90).toFixed(2)}°</span>
      </div>
    </div>
  );
}

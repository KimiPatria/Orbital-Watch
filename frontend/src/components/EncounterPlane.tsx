import { useMemo } from "react";

/** Encounter-plane view: the combined position-uncertainty ellipse (1/2/3
 * sigma) with the hard-body circle at the asset origin and the projected
 * miss vector. Axes: x = miss direction, y = out-of-plane. This is the
 * honest picture behind the Pc number — the ellipse is *modeled* from TLE
 * age, and the caption says so. */
/** A planned (counterfactual) outcome drawn over the unmitigated one. Always
 * dashed, always in the campaign accent — a plan is not a measurement, and
 * the picture has to say so without a caption. */
export interface PlannedOverlay {
  cov: number[][]; // 2x2 covariance including the campaign's own uncertainty
  mu: number[]; // projected miss vector after the campaign, km
  displacementKm: number;
  displacementSigmaKm: number;
}

/** The same encounter under the uncertainty model's calibrated low and high
 * quantiles. Drawn because a Pc quoted as a range with only one ellipse on
 * screen is a picture of one number out of three. */
export interface CovBand {
  lo: number[][];
  hi: number[][];
}

export function EncounterPlane(props: {
  cov: number[][]; // 2x2 covariance, km^2
  mu: number[]; // projected miss vector [d, 0], km
  hbrKm: number;
  size?: number;
  planned?: PlannedOverlay;
  covBand?: CovBand | null;
}) {
  const { cov, mu, hbrKm, size = 380, planned, covBand } = props;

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

  // The band ends, decomposed the same way as the nominal covariance
  const bandGeo = useMemo(() => {
    if (!covBand) return null;
    const decomp = (m: number[][]) => {
      const [a, b] = [m[0][0], m[0][1]];
      const d = m[1][1];
      const tr = a + d;
      const disc = Math.sqrt(Math.max((tr * tr) / 4 - (a * d - b * b), 0));
      const l1 = tr / 2 + disc;
      return {
        s1: Math.sqrt(Math.max(l1, 1e-12)),
        s2: Math.sqrt(Math.max(tr / 2 - disc, 1e-12)),
        angleDeg: (Math.atan2(l1 - a, b || 1e-12) * 180) / Math.PI,
      };
    };
    return { lo: decomp(covBand.lo), hi: decomp(covBand.hi) };
  }, [covBand]);

  // Same eigen-decomposition for the planned outcome, when one is supplied
  const plannedGeo = useMemo(() => {
    if (!planned) return null;
    const [a, b] = [planned.cov[0][0], planned.cov[0][1]];
    const d = planned.cov[1][1];
    const tr = a + d;
    const det = a * d - b * b;
    const disc = Math.sqrt(Math.max((tr * tr) / 4 - det, 0));
    const l1 = tr / 2 + disc;
    const l2 = tr / 2 - disc;
    return {
      s1: Math.sqrt(Math.max(l1, 1e-12)),
      s2: Math.sqrt(Math.max(l2, 1e-12)),
      angleDeg: (Math.atan2(l1 - a, b || 1e-12) * 180) / Math.PI,
    };
  }, [planned]);

  // Fit 3-sigma ellipse + miss point + HBR into the viewport. With a plan
  // overlaid the frame has to hold the shifted position too, which is the
  // whole point of the picture.
  const plannedReach = planned && plannedGeo
    ? Math.abs(planned.mu[0]) + plannedGeo.s1
    : 0;
  const extent = Math.max(3 * geo.s1, Math.abs(mu[0]) + geo.s1, hbrKm * 2, 0.5,
    plannedReach, bandGeo ? bandGeo.hi.s1 : 0) * 1.25;
  const scale = size / 2 / extent;
  const cx = size / 2;
  const cy = size / 2;

  const missX = cx + mu[0] * scale;
  const gridStep = niceStep(extent);

  const gridLines: number[] = [];
  for (let v = gridStep; v < extent; v += gridStep) gridLines.push(v, -v);

  // Annotation geometry: σ labels sit just outside each ring along the
  // ellipse's rotated minor axis; skip inner labels when rings are too tight.
  const theta = (geo.angleDeg * Math.PI) / 180;
  const sigmaLabelPos = (k: number) => {
    const r = k * geo.s2 * scale + 9;
    return { x: missX + r * Math.sin(theta), y: cy - r * Math.cos(theta) };
  };
  const sigmaGapPx = geo.s2 * scale;
  const missKm = Math.abs(mu[0]);
  const fmtDist = (km: number) =>
    km < 1 ? `${Math.round(km * 1000)} m` : `${km.toFixed(2)} km`;

  return (
    <div>
      <svg width="100%" viewBox={`0 0 ${size} ${size}`} style={{ maxWidth: 460 }}>
        {/* grid */}
        <g className="fade-in">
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
        </g>

        {/* axis direction cues: arrowheads + names on the plot itself */}
        <g className="fade-in" style={{ animationDelay: "0.45s" }}>
          <polygon points={`${size - 14},${cy - 4} ${size - 5},${cy} ${size - 14},${cy + 4}`}
            fill="var(--text-muted)" opacity={0.85} />
          <text x={size - 8} y={cy - 8} fontSize={10} fill="var(--text-muted)" textAnchor="end">
            miss direction
          </text>
          <polygon points={`${cx - 4},14 ${cx},5 ${cx + 4},14`}
            fill="var(--text-muted)" opacity={0.85} />
          <text x={cx + 8} y={16} fontSize={10} fill="var(--text-muted)">
            out-of-plane
          </text>
        </g>

        {/* miss vector, drawn from the asset out to the secondary, with
            dimension ticks at both ends so it reads as a measured distance */}
        <line x1={cx} y1={cy} x2={missX} y2={cy}
          stroke="var(--text-muted)" strokeWidth={1} opacity={0.8}
          pathLength={1} className="draw-in" style={{ animationDelay: "0.25s" }} />
        <g className="fade-in" style={{ animationDelay: "0.4s" }}
          stroke="var(--text-muted)" strokeWidth={1} opacity={0.8}>
          <line x1={cx} y1={cy - 4} x2={cx} y2={cy + 4} />
          <line x1={missX} y1={cy - 4} x2={missX} y2={cy + 4} />
        </g>

        {/* the calibrated band: the same encounter if the model's error sits
            at its median (tight) or its 99.7% quantile (wide). Hairlines, so
            the nominal rings stay the primary reading. */}
        {bandGeo && (["hi", "lo"] as const).map((end, i) => (
          <ellipse key={end}
            cx={missX} cy={cy}
            rx={bandGeo[end].s1 * scale} ry={bandGeo[end].s2 * scale}
            transform={`rotate(${bandGeo[end].angleDeg} ${missX} ${cy})`}
            fill="none" stroke="var(--series-1)" strokeWidth={1}
            strokeDasharray="1 3" opacity={0.45}
            className="fade-in" style={{ animationDelay: `${0.7 + i * 0.1}s` }} />
        ))}

        {/* uncertainty ellipses centered on the miss point (combined cov);
            the dashed 2-3 sigma rings march slowly, the 1 sigma pops in at
            true scale — sizes are data, only opacity/phase animate. */}
        {[3, 2, 1].map((k) => (
          <g key={k} className={k === 1 ? undefined : "fade-in"}
            style={k === 1 ? undefined : { animationDelay: `${0.3 + (3 - k) * 0.12}s` }}>
            <ellipse
              cx={missX} cy={cy}
              rx={k * geo.s1 * scale} ry={k * geo.s2 * scale}
              transform={`rotate(${geo.angleDeg} ${missX} ${cy})`}
              fill={k === 1 ? "rgba(57,135,229,0.18)" : "none"}
              stroke="var(--series-1)" strokeWidth={k === 1 ? 2 : 1}
              strokeDasharray={k === 1 ? undefined : "4 4"}
              opacity={k === 1 ? 1 : 0.55}
              className={k === 1 ? "svg-pop" : "ep-march"}
              style={k === 1 ? { animationDelay: "0.15s" } : undefined}
            />
          </g>
        ))}

        {/* σ labels riding each ring (inner ones dropped when rings are tight) */}
        {[1, 2, 3].map((k) => {
          if (k < 3 && sigmaGapPx < 13) return null;
          const p = sigmaLabelPos(k);
          return (
            <text key={k} x={p.x} y={p.y} fontSize={10} fill="var(--text-muted)"
              textAnchor="middle" className="fade-in"
              style={{ animationDelay: `${0.55 + k * 0.1}s` }}>
              {k}σ
            </text>
          );
        })}

        {/* combined hard-body circle at the asset, with a radar ping */}
        <circle cx={cx} cy={cy} r={Math.max(hbrKm * scale, 4)}
          fill="rgba(213,81,129,0.25)" stroke="var(--series-3)" strokeWidth={2}
          className="svg-pop" />
        <circle cx={cx} cy={cy} r={Math.max(hbrKm * scale, 4)}
          fill="none" stroke="var(--series-3)" strokeWidth={1.5}
          className="svg-ping" />

        {/* secondary at closest approach, with its own offset ping */}
        <circle cx={missX} cy={cy} r={4.5} fill="var(--series-1)"
          stroke="var(--surface-1)" strokeWidth={2}
          className="svg-pop" style={{ animationDelay: "0.35s" }} />
        <circle cx={missX} cy={cy} r={4.5} fill="none"
          stroke="var(--series-1)" strokeWidth={1.5}
          className="svg-ping" style={{ animationDelay: "1.3s" }} />

        {/* ---- planned (counterfactual) outcome, if a campaign is shown ----
            Everything here is dashed and in the campaign accent: the shifted
            crossing point, its own 1σ/2σ band (which includes the campaign's
            displacement uncertainty), and the displacement arrow between the
            two positions. This is the whole argument in one picture — where
            the secondary would cross instead, and how well that is known. */}
        {planned && plannedGeo && (
          <g className="ep-planned">
            <line x1={missX} y1={cy} x2={cx + planned.mu[0] * scale} y2={cy}
              stroke="var(--series-3)" strokeWidth={1.5} strokeDasharray="5 3"
              opacity={0.9} pathLength={1} className="draw-in"
              style={{ animationDelay: "0.8s" }} />
            {[2, 1].map((k) => (
              <ellipse key={k}
                cx={cx + planned.mu[0] * scale} cy={cy}
                rx={k * plannedGeo.s1 * scale} ry={k * plannedGeo.s2 * scale}
                transform={`rotate(${plannedGeo.angleDeg} ${cx + planned.mu[0] * scale} ${cy})`}
                fill={k === 1 ? "rgba(213,81,129,0.14)" : "none"}
                stroke="var(--series-3)" strokeWidth={k === 1 ? 2 : 1}
                strokeDasharray={k === 1 ? "6 3" : "3 4"}
                opacity={k === 1 ? 0.95 : 0.5}
                className="fade-in"
                style={{ animationDelay: `${0.85 + (2 - k) * 0.1}s` }} />
            ))}
            <circle cx={cx + planned.mu[0] * scale} cy={cy} r={4.5}
              fill="none" stroke="var(--series-3)" strokeWidth={2}
              strokeDasharray="3 2" className="svg-pop"
              style={{ animationDelay: "0.9s" }} />
            <text x={cx + planned.mu[0] * scale} y={cy - 14} fontSize={10.5}
              fill="var(--series-3)" textAnchor="middle" className="fade-in"
              style={{ animationDelay: "1s" }}>
              planned · {fmtDist(Math.abs(planned.mu[0]))}
            </text>
          </g>
        )}

        {/* labels — ink tokens, marks carry the color */}
        <text x={cx + 6} y={cy - 8} fontSize={11} fill="var(--text-secondary)"
          className="fade-in" style={{ animationDelay: "0.5s" }}>asset + HBR</text>
        <text x={missX + 8} y={cy + 16} fontSize={11} fill="var(--text-secondary)"
          className="fade-in" style={{ animationDelay: "0.6s" }}>
          secondary · {fmtDist(missKm)}
        </text>
        <text x={6} y={size - 8} fontSize={10.5} fill="var(--text-muted)"
          className="fade-in" style={{ animationDelay: "0.7s" }}>
          grid {gridStep < 1 ? gridStep * 1000 + " m" : gridStep + " km"} · plane ⊥ relative velocity at closest approach
        </text>
      </svg>
      <div className="ep-guide fade-in" style={{ animationDelay: "0.75s" }}>
        <div>
          <span className="k" style={{ color: "var(--series-3)" }}>●</span>
          <b>Hard-body circle</b> — both objects' combined size ({Math.round(hbrKm * 1000)} m),
          centered on the asset. A hit means the true pass lands inside it.
        </div>
        <div>
          <span className="k" style={{ color: "var(--series-1)" }}>●</span>
          <b>Predicted pass</b> — the secondary crosses this plane {fmtDist(missKm)} from
          the asset at closest approach.
        </div>
        <div>
          <span className="k" style={{ color: "var(--series-1)" }}>◌</span>
          <b>Uncertainty rings</b> — where the pass could actually be. The solid
          ring is the modeled error at its measured 68.3% level; the outer rings
          are 2× and 3× that. They are <i>not</i> Gaussian 86%/99% contours: the
          real error is heavy-tailed, which is exactly why the model predicts
          calibrated quantiles instead of one width. Pc is the slice of this
          probability landing inside the hard-body circle.
        </div>
        {covBand && (
          <div>
            <span className="k" style={{ color: "var(--series-1)" }}>⋯</span>
            <b>Calibrated band</b> (dotted) — the same encounter at the model's
            median and 99.7% error quantiles. The Pc range quoted above is this
            picture, integrated.
          </div>
        )}
        {planned && (
          <div>
            <span className="k" style={{ color: "var(--series-3)" }}>◌</span>
            <b>Planned outcome</b> (dashed) — where the pass would be after a{" "}
            {planned.displacementKm >= 0 ? "+" : ""}
            {planned.displacementKm.toFixed(1)} km along-track shift, with its own
            band widened by the ±{planned.displacementSigmaKm.toFixed(1)} km
            uncertainty on that shift. Dashed because it is a prediction about a
            maneuver nothing has flown, not a measurement.
          </div>
        )}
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

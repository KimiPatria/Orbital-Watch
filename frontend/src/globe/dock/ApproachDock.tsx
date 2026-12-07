import { useMemo, useRef, useState } from "react";
import { clock, useClock } from "../clock";
import { stateAt } from "../orbit";
import { APPROACH_HALF_MS, useGlobe, type Encounter } from "../store";
import { Figures, KV, f } from "../ui";

const N = 361, H = 150, PAD = { l: 52, r: 10, t: 8, b: 18 };

function separation(e: Encounter, t: number): number | null {
  const a = stateAt(e.satA, t), b = stateAt(e.satB, t);
  return a && b && Math.hypot(a.r[0] - b.r[0], a.r[1] - b.r[1], a.r[2] - b.r[2]);
}

/** Distance between the pair over the three minutes either side of closest
 * approach. Drag along it to move the globe's clock. */
export function ApproachDock() {
  const enc = useGlobe((s) => s.encounter);
  const error = useGlobe((s) => s.encounterError);
  if (!enc) return <p className="oc-note" style={{ padding: 12 }}>{error ?? "Propagating the encounter."}</p>;
  return <Approach enc={enc} />;
}

function Approach({ enc }: { enc: Encounter }) {
  const now = useClock(50);
  const svg = useRef<SVGSVGElement>(null);
  const [w, setW] = useState(700);
  const hbr = enc.uq?.hbr_km ?? null;

  const curve = useMemo(() => {
    const pts: [number, number][] = [];
    for (let i = 0; i < N; i++) {
      // denser near TCA, where the log curve turns
      const u = (2 * i) / (N - 1) - 1;
      const tau = Math.sign(u) * u * u * APPROACH_HALF_MS;
      const d = separation(enc, enc.tca + tau);
      if (d !== null) pts.push([tau, Math.max(d, 1e-3)]);
    }
    return pts;
  }, [enc.satA, enc.satB, enc.tca]);

  const lo = Math.log10(Math.min(enc.missKm, hbr ?? Infinity)) - 0.3;
  const hi = Math.log10(Math.max(...curve.map((p) => p[1]), 1)) + 0.1;
  const x = (tau: number) => PAD.l + ((tau + APPROACH_HALF_MS) / (2 * APPROACH_HALF_MS)) * (w - PAD.l - PAD.r);
  const y = (km: number) => PAD.t + ((hi - Math.log10(km)) / (hi - lo)) * (H - PAD.t - PAD.b);
  const tau = now - enc.tca;
  const inside = Math.abs(tau) <= APPROACH_HALF_MS;
  // the exact clock, not the throttled one: 50 ms is 600 m at 12 km/s
  const sep = separation(enc, clock.t);

  const scrub = (e: React.PointerEvent) => {
    if (!e.buttons) return;
    const b = svg.current!.getBoundingClientRect();
    const u = (e.clientX - b.left - PAD.l) / (w - PAD.l - PAD.r);
    clock.setRate(0);
    clock.set(enc.tca + (Math.min(1, Math.max(0, u)) * 2 - 1) * APPROACH_HALF_MS);
  };
  const ticks = [];
  for (let p = Math.ceil(lo); p <= hi; p++) ticks.push(10 ** p);

  return (
    <div className="oc-cells">
      <div className="cell" ref={(el) => { if (el && Math.abs(el.clientWidth - 16 - w) > 2) setW(el.clientWidth - 16); }}>
        <h3>Separation, 3 minutes either side of closest approach (log scale)</h3>
        <svg ref={svg} width={w} height={H} style={{ cursor: "ew-resize", touchAction: "none", display: "block" }}
          onPointerDown={(e) => { e.currentTarget.setPointerCapture(e.pointerId); scrub(e); }} onPointerMove={scrub}>
          {ticks.map((t) => (
            <g key={t}>
              <line x1={PAD.l} x2={w - PAD.r} y1={y(t)} y2={y(t)} stroke="var(--grid)" />
              <text x={PAD.l - 6} y={y(t) + 4} textAnchor="end" fontSize={10.5} fill="var(--text-muted)">{f.dist(t)}</text>
            </g>
          ))}
          {(w < 520 ? [-180, 0, 180] : [-180, -120, -60, 0, 60, 120, 180]).map((s) => (
            <text key={s} x={x(s * 1000)} y={H - 4} fontSize={10.5} fill="var(--text-muted)"
              textAnchor={s === -180 ? "start" : s === 180 ? "end" : "middle"}>
              {s === 0 ? "closest approach" : `${s > 0 ? "+" : "−"}${Math.abs(s / 60)} min`}
            </text>
          ))}
          {hbr !== null && (
            <g>
              <line x1={PAD.l} x2={w - PAD.r} y1={y(hbr)} y2={y(hbr)} stroke="#f5d76e" strokeDasharray="5 4" />
              <text x={PAD.l + 4} y={y(hbr) - 4} fontSize={10.5} fill="var(--text-secondary)">combined hard body {f.dist(hbr)}</text>
            </g>
          )}
          <path fill="none" stroke="var(--series-1)" strokeWidth={2} strokeLinejoin="round"
            d={curve.map(([t, d], i) => `${i ? "L" : "M"}${x(t).toFixed(1)},${y(d).toFixed(1)}`).join("")} />
          {inside && sep !== null && (
            <g>
              <line x1={x(tau)} x2={x(tau)} y1={PAD.t} y2={H - PAD.b} stroke="#fff" />
              <circle cx={x(tau)} cy={y(Math.max(sep, 1e-3))} r={4} fill="#fff" />
            </g>
          )}
        </svg>
      </div>
      <div className="cell narrow">
        <Figures items={[
          { label: "separation now", value: f.dist(sep) },
          { label: "clock", value: f.rel(enc.tca, now) },
        ]} />
        <KV rows={[
          ["Minimum", f.dist(enc.missKm)],
          ["Closing speed", `${enc.speedKms.toFixed(2)} km/s`],
          ["Closest approach", f.utc(enc.tca, true)],
        ]} />
      </div>
    </div>
  );
}

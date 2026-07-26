import { useEffect } from "react";
import type { CSSProperties } from "react";

/** Cinematic ORBITALWATCH boot sequence (see the boot-splash section of
 * theme.css): tactical grid + crosshair axes draw in, the wordmark assembles
 * letter by letter, an orbit ring traces around it with a satellite flying
 * the ring, radar pings echo, a sheen sweeps the mark, then the whole stage
 * blurs/scales out. Used fullscreen at app start (`full`) and as an in-card
 * overlay to mask the 3D scene warm-up.
 *
 * `onReveal` fires when the exit fade starts (mount content behind it now);
 * `onDone` fires when fully faded (unmount the splash). Reduced motion skips
 * straight to the callbacks. */
const LIFE_S = 2.75; // time until the exit fade starts
const EXIT_S = 0.65; // exit fade duration

export function BrandSplash(props: {
  full?: boolean; // fixed fullscreen (app boot) vs absolute overlay (3D stage)
  onReveal?: () => void;
  onDone: () => void;
}) {
  const { onReveal, onDone } = props;
  useEffect(() => {
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
      onReveal?.();
      const t = setTimeout(onDone, 120);
      return () => clearTimeout(t);
    }
    const t1 = setTimeout(() => onReveal?.(), LIFE_S * 1000);
    const t2 = setTimeout(onDone, (LIFE_S + EXIT_S) * 1000);
    return () => {
      clearTimeout(t1);
      clearTimeout(t2);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  return (
    <div
      className={`brand-splash${props.full ? " full" : ""}`}
      style={{ "--bs-life": `${LIFE_S}s`, "--bs-exit": `${EXIT_S}s` } as CSSProperties}
      role="status"
      aria-label="ORBITALWATCH starting"
    >
      <div className="bs-stage">
        <div className="bs-mark">
          <svg className="bs-scene" viewBox="0 0 640 240" aria-hidden="true">
            {/* crosshair axes */}
            <line className="bs-axis" x1={0} y1={120} x2={640} y2={120} pathLength={1} />
            <line className="bs-axis v" x1={320} y1={0} x2={320} y2={240} pathLength={1} />
            {/* one-shot radar pings behind the wordmark: blue, then a magenta echo */}
            <circle className="bs-ping" cx={320} cy={120} r={46} />
            <circle className="bs-ping late" cx={320} cy={120} r={46} />
            {/* orbit ring traced around the mark, satellite flying it */}
            <g className="bs-orbit-tilt">
              <path
                id="bs-orbit-path"
                className="bs-orbit"
                d={orbitPath(320, 120, 238, 64)}
                pathLength={1}
              />
              <g className="bs-sat">
                <circle className="halo" r={8} />
                <circle className="core" r={3.2} />
                <animateMotion dur="3.2s" repeatCount="indefinite">
                  <mpath href="#bs-orbit-path" />
                </animateMotion>
              </g>
            </g>
          </svg>
          <div className="bs-word" aria-hidden="true">
            {"ORBITAL".split("").map((ch, i) => (
              <span key={i} style={{ animationDelay: `${0.3 + i * 0.055}s` }}>
                {ch}
              </span>
            ))}
            {"WATCH".split("").map((ch, i) => (
              <span
                key={`w${i}`}
                className="accent"
                style={{ animationDelay: `${0.3 + (7 + i) * 0.055}s` }}
              >
                {ch}
              </span>
            ))}
          </div>
        </div>
        <div className="bs-sub">conjunction screening &amp; orbit intelligence</div>
        <div className="bs-status" />
      </div>
    </div>
  );
}

/** Full ellipse as a path (two arcs) so animateMotion can follow it. */
function orbitPath(cx: number, cy: number, rx: number, ry: number): string {
  return (
    `M ${cx - rx} ${cy} A ${rx} ${ry} 0 1 0 ${cx + rx} ${cy}` +
    ` A ${rx} ${ry} 0 1 0 ${cx - rx} ${cy}`
  );
}

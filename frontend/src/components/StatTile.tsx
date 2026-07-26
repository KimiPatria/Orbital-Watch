import { useEffect, useRef, useState } from "react";

const NUM_RE = /\d+(?:\.\d+)?/g;

const prefersReducedMotion = () =>
  typeof window !== "undefined" &&
  window.matchMedia("(prefers-reduced-motion: reduce)").matches;

/** Renders text with every number eased from its previous value (count-up).
 * Non-numeric parts ("…", "prior", separators like " / ") pass through. */
function AnimatedNumberText({ text }: { text: string }) {
  const [shown, setShown] = useState(text);
  const prev = useRef<string | null>(null);

  useEffect(() => {
    const from = prev.current;
    prev.current = text;
    const targets = text.match(NUM_RE);
    if (!targets || prefersReducedMotion()) {
      setShown(text);
      return;
    }
    const fromNums = from?.match(NUM_RE);
    const starts = targets.map((t, i) =>
      fromNums && fromNums.length === targets.length ? parseFloat(fromNums[i]) : 0);
    if (starts.every((s, i) => s === parseFloat(targets[i]))) {
      setShown(text);
      return;
    }
    const t0 = performance.now();
    const dur = 900;
    let raf = 0;
    const frame = (now: number) => {
      const k = Math.min((now - t0) / dur, 1);
      const e = 1 - (1 - k) ** 3; // ease-out cubic
      let i = 0;
      setShown(text.replace(NUM_RE, (m) => {
        const idx = i++;
        const target = parseFloat(m);
        const v = starts[idx] + (target - starts[idx]) * e;
        const decimals = (m.split(".")[1] ?? "").length;
        return v.toFixed(decimals);
      }));
      if (k < 1) raf = requestAnimationFrame(frame);
    };
    raf = requestAnimationFrame(frame);
    return () => cancelAnimationFrame(raf);
  }, [text]);

  return <>{shown}</>;
}

export function StatTile(props: { label: string; value: string; hint?: string }) {
  return (
    <div className="card stat-tile">
      <div className="label">{props.label}</div>
      <div className="value"><AnimatedNumberText text={props.value} /></div>
      {props.hint && <div className="hint">{props.hint}</div>}
    </div>
  );
}

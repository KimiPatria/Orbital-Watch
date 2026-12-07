/** Propagates the whole catalogue off the main thread (~60 ms a pass). Each
 * reply is one snapshot of positions and velocities; the scene extrapolates
 * between snapshots. A failed object reports NaN and is not drawn. */
import { makeSat, stateAt, type Sat } from "./orbit";

let sats: (Sat | null)[] = [];

self.onmessage = (e: MessageEvent<{ lines?: [string[], string[]]; t?: number }>) => {
  const { lines, t } = e.data;
  if (lines) {
    sats = lines[0].map((l1, i) => {
      try { return makeSat(l1, lines[1][i]); } catch { return null; }
    });
  }
  if (t === undefined) return;
  const r = new Float32Array(sats.length * 3);
  const v = new Float32Array(sats.length * 3);
  for (let i = 0; i < sats.length; i++) {
    const s = sats[i] && stateAt(sats[i]!, t);
    for (let k = 0; k < 3; k++) {
      r[3 * i + k] = s ? s.r[k] : NaN;
      v[3 * i + k] = s ? s.v[k] : 0;
    }
  }
  (self as unknown as Worker).postMessage({ t, r, v }, [r.buffer, v.buffer]);
};

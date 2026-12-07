/** The scene clock: one simulated UTC time that the globe, the timeline and the
 * event list all read. It is mutable and read inside render loops, not React
 * state; components that only need to show it subscribe at a low rate. */
import { useSyncExternalStore } from "react";

export class SimClock {
  /** Simulated time, UTC ms. Fractional: sub-ms matters at 10 km/s. */
  t = Date.now();
  /** Simulated seconds per real second; 0 is paused. */
  rate = 0;
  /** When set, playback wraps inside this window (an encounter's +/- 3 min). */
  loop: [number, number] | null = null;
  private subs = new Set<() => void>();
  private last = 0;

  advance(dtS: number) {
    if (this.rate === 0) return;
    let t = this.t + dtS * this.rate * 1000;
    if (this.loop) {
      const [a, b] = this.loop;
      if (t > b || t < a) t = a;
    }
    this.t = t;
    const now = performance.now();
    if (now - this.last > 120) { this.last = now; this.emit(); }
  }
  set(t: number) { this.t = t; this.emit(); }
  setRate(r: number) { this.rate = r; this.emit(); }
  setLoop(l: [number, number] | null) { this.loop = l; this.emit(); }
  subscribe = (fn: () => void) => { this.subs.add(fn); return () => { this.subs.delete(fn); }; };
  private emit() { this.subs.forEach((f) => f()); }
}

export const clock = new SimClock();

/** Simulated time rounded down to `stepMs`: re-renders only when it changes. */
export function useClock(stepMs = 1000): number {
  return useSyncExternalStore(clock.subscribe, () => Math.floor(clock.t / stepMs) * stepMs);
}
export function useClockRate(): number {
  return useSyncExternalStore(clock.subscribe, () => clock.rate);
}

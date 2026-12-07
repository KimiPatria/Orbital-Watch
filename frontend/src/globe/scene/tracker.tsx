/** Live positions of everything the scene draws as a body, computed once per
 * frame and read by dots, ellipsoids, labels and links alike. Keys are strings:
 * a NORAD id for catalogue objects, "enc:a" / "enc:b" for the encounter pair,
 * which flies on its own (screening-time) TLEs. */
import { useFrame } from "@react-three/fiber";
import { useEffect, useMemo, type MutableRefObject } from "react";
import * as THREE from "three";
import { KM } from "../../components/orbitScene";
import type { Kin } from "../../components/uncertaintyScene";
import { clock } from "../clock";
import { stateAt, type Sat } from "../orbit";

interface Entry { sat: Sat | null; kin: MutableRefObject<Kin>; ok: boolean }
const entries = new Map<string, Entry>();

/** Live kinematics of a tracked body, or null when nothing tracks it (or its
 * TLE does not propagate to the current time). */
export function kinOf(key: string): Kin | null {
  const e = entries.get(key);
  return e?.ok ? e.kin.current : null;
}

/** Track a satellite while mounted. */
export function useTracked(key: string, sat: Sat | null): MutableRefObject<Kin> {
  const entry = useMemo<Entry>(() => {
    const e: Entry = {
      sat, ok: false,
      kin: { current: { p: new THREE.Vector3(), v: new THREE.Vector3() } },
    };
    update(e);
    return e;
  }, [sat]);
  useEffect(() => {
    entries.set(key, entry);
    return () => { if (entries.get(key) === entry) entries.delete(key); };
  }, [key, entry]);
  return entry.kin;
}

function update(e: Entry) {
  const s = e.sat && stateAt(e.sat, clock.t);
  e.ok = !!s;
  if (!s) return;
  e.kin.current.p.set(s.r[0] * KM, s.r[1] * KM, s.r[2] * KM);
  e.kin.current.v.set(s.v[0], s.v[1], s.v[2]);
}

/** Advances the clock and refreshes every tracked body before anything draws. */
export function Tracker() {
  useFrame((_, dt) => {
    clock.advance(Math.min(dt, 0.1));
    entries.forEach(update);
  }, -10);
  return null;
}

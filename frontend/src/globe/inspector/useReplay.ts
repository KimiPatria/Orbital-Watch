/** One shared copy of each replay's stored results: the inspector and the dock
 * show the same scenario and must not fetch (or disagree about) it twice. */
import { useEffect, useSyncExternalStore } from "react";
import { api, type ReplayDetail, type ReplayPoint } from "../../api";

interface Entry { detail: ReplayDetail | null; error: string | null }

const PENDING: Entry = { detail: null, error: null };
const entries = new Map<string, Entry>();
const subs = new Set<() => void>();
const subscribe = (fn: () => void) => { subs.add(fn); return () => { subs.delete(fn); }; };

function put(id: string, entry: Entry) {
  entries.set(id, entry);
  subs.forEach((fn) => fn());
}

/** Fetch again, keeping what is already shown until the answer lands. */
export function loadReplay(id: string) {
  const { detail } = entries.get(id) ?? PENDING;
  put(id, { detail, error: null });
  api.replayDetail(id).then(
    (d) => put(id, { detail: d, error: null }),
    (e) => put(id, { detail, error: e instanceof Error ? e.message : String(e) }),
  );
}

export function useReplay(id: string): Entry {
  const entry = useSyncExternalStore(subscribe, () => entries.get(id) ?? PENDING);
  useEffect(() => {
    const e = entries.get(id);
    if (!e || e.error) loadReplay(id);
  }, [id]);
  return entry;
}

/** The checkpoint a selection points at; the last one when it names none. */
export function checkpointIndex(points: ReplayPoint[], asOf: string | undefined): number {
  const i = points.findIndex((p) => p.as_of === asOf);
  return i >= 0 ? i : points.length - 1;
}

/** Hours before the real event: "T−22 h", "T−14.3 d". */
export const lead = (hours: number) =>
  hours < 48 ? `T−${hours.toFixed(0)} h` : `T−${(hours / 24).toFixed(1)} d`;

/** Conventions shared by the 3D scenes: 1 unit = 1000 km (Earth radius 6.371),
 * positions in TEME with z up. */
export const KM = 1 / 1000;
export const R_EARTH = 6371 * KM;

export const PREFERS_REDUCED =
  typeof window !== "undefined" &&
  window.matchMedia("(prefers-reduced-motion: reduce)").matches;

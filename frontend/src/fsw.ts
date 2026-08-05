/* Flight-software telemetry films.
 *
 * These are static artifacts, not API responses: `cargo xtask telemetry` runs
 * the Rust acceptance scenarios and writes them into `public/fsw/`, and Vite
 * serves that directory at the site root. Nothing here talks to the backend,
 * which is the honest shape — the flight software is a separate program that
 * ran offline, and pretending it is a live feed would be a lie about what the
 * viewer is showing.
 *
 * The schema is documented in `fsw/fsw-sim/src/telemetry.rs`; each film also
 * carries a `fields` block describing its own keys. */

export const FILM_SCHEMA = "fsw.telemetry.v1";

export type Vec3 = [number, number, number];
export type Quat = [number, number, number, number]; // [w,x,y,z]

/** One sample, normalised across both film kinds so the viewer has one shape
 * to render. Absent quantities stay null rather than defaulting to zero: a
 * campaign film has no estimator error, and drawing a zero there would claim
 * a perfect estimate. */
export interface FilmFrame {
  t: number;
  q: Quat | null;
  qEst: Quat | null;
  qCmd: Quat | null;
  eclipsed: boolean;
  /** Airflow direction in body coordinates. */
  vb: Vec3 | null;
  /** Sun direction in body coordinates; null or zero in eclipse. */
  sb: Vec3 | null;
  /** Per-axis wheel momentum, signed fraction of storage. */
  hb: Vec3 | null;
  /** Wheel momentum magnitude, fraction of storage. */
  h: number | null;
  pointingErrorRad: number | null;

  // Campaign films
  segment: number | null;
  planned: number | null;
  commanded: number | null;
  achieved: number | null;
  status: string | null;
  soc: number | null;
  inPass: boolean;

  // Attitude films
  mode: string | null;
  rate: number | null;
  estimatorErrorRad: number | null;
  sigmaRad: number | null;
  /** Error in the estimated gyro bias, rad/s.
   *
   * Worth plotting next to the estimator error rather than filed away: on a
   * single reference vector the filter cannot tell an attitude error from a
   * bias error, and this is where the attitude error it cannot correct ends
   * up. It is the evidence for what the sigma trace only hints at. */
  biasErrorRadS: number | null;
  area: number | null;
  /** Name of the hardware fault being injected this frame, or null.
   *
   * Only fault-injection films carry this. It is the caption the rest of the
   * trace needs: an estimator error that climbs for no visible reason reads as
   * a bug, and the same climb next to "gyro_bias_step" reads as the point. */
  fault: string | null;
  /** Times the flight computer has given up its attitude fix and re-acquired.
   *
   * A step here is the moment the software stopped believing itself. */
  reacquisitions: number | null;
}

export interface FilmVehicle {
  area_coeff_m2: Vec3;
  min_area_m2: number;
  max_area_m2: number;
  inertia_kg_m2: Vec3;
  max_wheel_momentum_nms?: number;
}

export interface FilmResult {
  planned_area_time_cm2_s: number;
  achieved_area_time_cm2_s: number;
  true_area_time_cm2_s: number;
  ratio: number;
  verdict: string;
  divergence_tolerance: number;
  worst_momentum_fraction: number;
  min_battery_soc: number;
  degraded_cycles: number;
  power_override_cycles: number;
  reverted_cycles: number;
  cycles: number;
}

export interface Film {
  schema: string;
  kind: "campaign" | "attitude";
  name: string;
  label: string;
  note: string;
  cadence_s: number;
  vehicle: FilmVehicle;
  result?: FilmResult;
  frames: FilmFrame[];
}

export interface FilmIndexEntry {
  name: string;
  label: string;
}

const nz = (v: unknown): number | null => (typeof v === "number" ? v : null);
const vec = (v: unknown): Vec3 | null =>
  Array.isArray(v) && v.length === 3 && v.every((n) => typeof n === "number")
    ? (v as Vec3)
    : null;
const quat = (v: unknown): Quat | null =>
  Array.isArray(v) && v.length === 4 && v.every((n) => typeof n === "number")
    ? (v as Quat)
    : null;

/* eslint-disable @typescript-eslint/no-explicit-any */
function normalise(kind: Film["kind"], raw: any): FilmFrame {
  const common = {
    t: raw.t as number,
    q: quat(raw.q),
    qCmd: quat(raw.qc),
    eclipsed: raw.ec === 1,
    h: nz(raw.h),
    pointingErrorRad: nz(raw.pe),
  };
  if (kind === "campaign") {
    return {
      ...common,
      qEst: null,
      vb: vec(raw.vb),
      sb: vec(raw.sb),
      hb: vec(raw.hb),
      segment: raw.seg === null || raw.seg === undefined ? null : (raw.seg as number),
      planned: nz(raw.pl),
      commanded: nz(raw.cm),
      achieved: nz(raw.ac),
      status: typeof raw.st === "string" ? raw.st : null,
      soc: nz(raw.soc),
      inPass: raw.ps === 1,
      mode: null,
      rate: null,
      estimatorErrorRad: null,
      sigmaRad: null,
      biasErrorRadS: null,
      area: nz(raw.ac),
      fault: null,
      reacquisitions: null,
    };
  }
  return {
    ...common,
    qEst: quat(raw.qe),
    // An attitude film has no airflow vector of its own; the area it records
    // is against the same relative-velocity model, so the body-frame direction
    // is not reconstructible here and is left absent rather than guessed.
    vb: null,
    sb: null,
    hb: null,
    segment: null,
    planned: null,
    commanded: null,
    achieved: null,
    status: null,
    soc: null,
    inPass: false,
    mode: typeof raw.md === "string" ? raw.md : null,
    rate: nz(raw.rt),
    estimatorErrorRad: nz(raw.ee),
    sigmaRad: nz(raw.sg),
    biasErrorRadS: nz(raw.be),
    area: nz(raw.ar),
    fault: typeof raw.fl === "string" ? raw.fl : null,
    reacquisitions: nz(raw.rq),
  };
}
/* eslint-enable @typescript-eslint/no-explicit-any */

export async function loadFilmIndex(): Promise<FilmIndexEntry[]> {
  const r = await fetch("/fsw/index.json");
  if (!r.ok) throw new Error(`no film index (${r.status}) — run \`cargo xtask telemetry\``);
  const j = await r.json();
  return j.films as FilmIndexEntry[];
}

export async function loadFilm(name: string): Promise<Film> {
  const r = await fetch(`/fsw/${name}.json`);
  if (!r.ok) throw new Error(`cannot load film "${name}" (${r.status})`);
  const j = await r.json();
  if (j.schema !== FILM_SCHEMA) {
    throw new Error(`film "${name}" is schema ${j.schema}, viewer expects ${FILM_SCHEMA}`);
  }
  const kind: Film["kind"] = j.kind === "campaign" ? "campaign" : "attitude";
  return {
    schema: j.schema,
    kind,
    name: j.name,
    label: j.label,
    note: j.note,
    cadence_s: j.cadence_s,
    vehicle: j.vehicle,
    result: j.result,
    frames: (j.samples as unknown[]).map((s) => normalise(kind, s)),
  };
}

/** The playback clock.
 *
 * Deliberately outside React. The scene reads `frame()` in useFrame at display
 * rate; the HUD samples it a few times a second. Putting the index in state
 * instead would re-render the whole tree sixty times a second to move one
 * quaternion. */
export class Playback {
  private frames: FilmFrame[] = [];
  /** Fractional sample index. */
  idx = 0;
  playing = false;
  /** Samples advanced per wall second. */
  rate = 20;

  load(frames: FilmFrame[]) {
    this.frames = frames;
    this.idx = 0;
  }

  get length() {
    return this.frames.length;
  }

  frame(): FilmFrame | null {
    if (!this.frames.length) return null;
    const i = Math.min(Math.max(Math.round(this.idx), 0), this.frames.length - 1);
    return this.frames[i];
  }

  /** Advance by a wall-clock delta. Stops at the end rather than looping —
   * a campaign that has ended has ended, and wrapping around would make the
   * deadman revert at the end look like a glitch. */
  advance(dtS: number) {
    if (!this.playing || !this.frames.length) return;
    this.idx += dtS * this.rate;
    if (this.idx >= this.frames.length - 1) {
      this.idx = this.frames.length - 1;
      this.playing = false;
    }
  }

  seek(i: number) {
    this.idx = Math.min(Math.max(i, 0), Math.max(this.frames.length - 1, 0));
  }
}

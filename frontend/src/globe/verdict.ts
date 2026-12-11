/** One plain-English sentence about a pass, for a reader who does not know
 * what Pc is. Pure, so it can be tested on its own (verdict.test.ts).
 *
 * The project's rule is never to fake covariance precision, and a summary line
 * is where that is easiest to break. So the wording rules are strict:
 * - never "safe", "confident", "guaranteed" or "no risk";
 * - always "1 in N" next to the scientific value, never instead of it;
 * - the threshold is "a common manoeuvre line", not "the industry threshold";
 * - when the number is soft (large uncertainty, models disagree, stale data,
 *   a manoeuvre since), say so: a low Pc can mean "far apart" or "unknown". */

export interface VerdictInput {
  pc: number | null;
  /** Pc at each end of the model's calibrated band, when it has one. */
  pcLo?: number | null;
  pcHi?: number | null;
  missKm: number;
  pcAlert: number;
  pcWatch: number;
  missAlertKm: number;
  /** 1-sigma semi-major axis of the combined encounter-plane covariance, km. */
  sigmaMajorKm?: number | null;
  /** Pc under each uncertainty model, when both were evaluated. */
  modelPc?: { v2: number | null; pigat: number | null } | null;
  /** A burn was detected after the TLE this pass was screened with. */
  maneuvered?: boolean;
  /** The uncertainty is the shipped generic prior, not a trained model. */
  prior?: boolean;
  /** The oldest TLE in the pair, when older than the models were fitted on. */
  staleTle?: { name: string; days: number } | null;
}

export interface Verdict {
  tone: "danger" | "warning" | "none";
  headline: string;
  detail: string;
  /** At most two, most important first. */
  qualifiers: string[];
}

/** 1-sigma semi-axes (km) of a 2x2 encounter-plane covariance, major first. */
export function planeAxes(cov: number[][]): [number, number] {
  const [a, b, c] = [cov[0][0], cov[0][1], cov[1][1]];
  const mid = (a + c) / 2, half = Math.sqrt(((a - c) / 2) ** 2 + b * b);
  return [Math.sqrt(mid + half), Math.sqrt(Math.max(mid - half, 0))];
}

/** Below this, "the true risk could be higher" is noise, not information. */
const SOFT_FLOOR = 1e-8;
/** Models this far apart (ratio) make the number soft. */
const DISAGREE = 10;

function dist(km: number): string {
  if (km < 1) return `${Math.round(km * 1000)} m`;
  return km < 100 ? `${km.toFixed(km < 10 ? 2 : 1)} km` : `${Math.round(km).toLocaleString("en-US")} km`;
}

const sci = (p: number) => (p < 1e-30 ? "<1e-30" : p.toExponential(1));

/** "1 in 120,000": the odds as a reader says them, two significant figures. */
export function oneIn(p: number | null | undefined): string {
  if (p == null) return "—";
  if (!(p > 0) || p < 1e-12) return "less than 1 in a trillion";
  if (p >= 0.5) return "better than even";
  const n = 1 / p;
  if (n < 100) return `1 in ${Math.round(n)}`;
  const digits = Math.floor(Math.log10(n)) - 1;
  const r = Math.round(n / 10 ** digits) * 10 ** digits;
  if (r >= 1e9) return `1 in ${(r / 1e9).toPrecision(2)} billion`;
  return `1 in ${r.toLocaleString("en-US")}`;
}

export function verdict(v: VerdictInput): Verdict {
  const { pc, missKm } = v;
  const odds = pc == null ? "" : `${oneIn(pc)} (${sci(pc)})`;
  const line = oneIn(v.pcAlert);

  let tone: Verdict["tone"] = "none";
  let headline: string;
  let detail: string;
  if (pc == null) {
    headline = "No collision estimate for this pass.";
    detail = missKm <= v.missAlertKm
      ? `The predicted miss of ${dist(missKm)} is inside the ${v.missAlertKm} km alert distance.`
      : `The predicted miss is ${dist(missKm)}.`;
    if (missKm <= v.missAlertKm) tone = "warning";
  } else if (pc >= v.pcAlert) {
    tone = "danger";
    headline = "Above the usual manoeuvre line.";
    detail = `Estimated chance of collision: about ${odds}. Operators commonly plan an avoidance burn at ${line}.`;
  } else if (missKm <= v.missAlertKm) {
    tone = "warning";
    headline = "Flagged for a very close pass.";
    detail = `The predicted miss of ${dist(missKm)} is inside the ${v.missAlertKm} km alert distance. `
      + `Estimated chance of collision: about ${odds}.`;
  } else if (pc >= v.pcWatch) {
    tone = "warning";
    headline = "Worth watching.";
    detail = `Estimated chance of collision: about ${odds}, below the ${line} line where operators commonly act.`;
  } else {
    headline = "Below the watch line.";
    detail = `Estimated chance of collision: about ${odds}.`;
  }

  const q: string[] = [];
  if (v.maneuvered) {
    q.push("One of these satellites has manoeuvred since this was computed, so the prediction may be out of date.");
  }
  if (pc != null && pc < v.pcAlert && pc >= SOFT_FLOOR) {
    const bandReaches = v.pcHi != null && v.pcHi >= v.pcAlert;
    const wide = v.sigmaMajorKm != null && v.sigmaMajorKm > missKm;
    if (wide) {
      q.push(`Position uncertainty (about ${dist(v.sigmaMajorKm!)}, 1σ) is large next to the ${dist(missKm)} miss, `
        + "so the true risk could be higher than this number suggests.");
    } else if (bandReaches) {
      q.push("Within the model's uncertainty band, this pass could reach the manoeuvre line.");
    }
  }
  const a = v.modelPc?.v2, b = v.modelPc?.pigat;
  if (a && b && a > 0 && b > 0) {
    const ratio = Math.max(a / b, b / a);
    if (ratio >= DISAGREE) q.push(`The two uncertainty models differ by ${Math.round(ratio)}x on this pass.`);
  }
  if (v.prior) q.push("The uncertainty here is a generic estimate, not learned from orbit-data track records.");
  if (v.staleTle) q.push(`Orbit data for ${v.staleTle.name} is ${Math.round(v.staleTle.days)} days old.`);

  return { tone, headline, detail, qualifiers: q.slice(0, 2) };
}

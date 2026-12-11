import { describe, expect, it } from "vitest";
import { oneIn, verdict, type VerdictInput } from "./verdict";

const base: VerdictInput = { pc: 1e-7, missKm: 20, pcAlert: 1e-4, pcWatch: 1e-6, missAlertKm: 1 };

/** The README's case study (Figure I.3): FLOCK 4G-15 vs STARLINK-6194. */
const flock = (model: "v2" | "pigat"): VerdictInput => ({
  ...base,
  missKm: 1.1805,
  pc: model === "v2" ? 7.224e-7 : 8.666e-6,
  pcHi: model === "v2" ? 1.795e-6 : 8.666e-6,
  sigmaMajorKm: model === "v2" ? 43.76 : 12.94,
  modelPc: { v2: 7.224e-7, pigat: 8.666e-6 },
});

describe("oneIn", () => {
  it.each([
    [1e-4, "1 in 10,000"],
    [8.666e-6, "1 in 120,000"],
    [7.224e-7, "1 in 1,400,000"],
    [0.02, "1 in 50"],
    [3e-10, "1 in 3.3 billion"],
    [1e-15, "less than 1 in a trillion"],
    [0, "less than 1 in a trillion"],
    [0.7, "better than even"],
    [null, "—"],
  ])("%s -> %s", (p, text) => expect(oneIn(p)).toBe(text));
});

describe("headline bands", () => {
  it("above the alert line", () => {
    const v = verdict({ ...base, pc: 3e-4 });
    expect(v.tone).toBe("danger");
    expect(v.headline).toBe("Above the usual manoeuvre line.");
    expect(v.detail).toContain("1 in 3,300 (3.0e-4)");
  });
  it("a miss inside the alert distance is flagged even when Pc is low", () => {
    const v = verdict({ ...base, pc: 2e-7, missKm: 0.4 });
    expect(v.tone).toBe("warning");
    expect(v.headline).toBe("Flagged for a very close pass.");
    expect(v.detail).toContain("400 m");
  });
  it("watch band", () => {
    const v = verdict({ ...base, pc: 5e-6 });
    expect(v.headline).toBe("Worth watching.");
    expect(v.detail).toContain("below the 1 in 10,000 line");
  });
  it("below the watch line", () => {
    const v = verdict(base);
    expect(v.tone).toBe("none");
    expect(v.headline).toBe("Below the watch line.");
  });
  it("no Pc", () => {
    expect(verdict({ ...base, pc: null }).headline).toBe("No collision estimate for this pass.");
  });
});

describe("qualifiers", () => {
  it("FLOCK under PI-GAT: watch band, soft number, models disagree 12x", () => {
    const v = verdict(flock("pigat"));
    expect(v.headline).toBe("Worth watching.");
    expect(v.detail).toContain("1 in 120,000");
    expect(v.qualifiers).toHaveLength(2);
    expect(v.qualifiers[0]).toContain("about 12.9 km, 1σ");
    expect(v.qualifiers[0]).toContain("1.18 km miss");
    expect(v.qualifiers[1]).toBe("The two uncertainty models differ by 12x on this pass.");
  });
  it("FLOCK under v2: below the watch line, still soft", () => {
    const v = verdict(flock("v2"));
    expect(v.headline).toBe("Below the watch line.");
    expect(v.qualifiers[0]).toContain("about 43.8 km");
  });
  it("band reaching the alert line is soft without a sigma", () => {
    const v = verdict({ ...base, pc: 2e-5, pcHi: 2e-4 });
    expect(v.qualifiers[0]).toContain("could reach the manoeuvre line");
  });
  it("no soft-number qualifier for negligible Pc", () => {
    const v = verdict({ ...base, pc: 1e-14, sigmaMajorKm: 40 });
    expect(v.qualifiers).toEqual([]);
  });
  it("a manoeuvre comes first, and at most two are shown", () => {
    const v = verdict({ ...flock("pigat"), maneuvered: true, prior: true, staleTle: { name: "X", days: 20 } });
    expect(v.qualifiers).toHaveLength(2);
    expect(v.qualifiers[0]).toContain("manoeuvred");
  });
  it("prior and stale data", () => {
    const v = verdict({ ...base, prior: true, staleTle: { name: "TERRA", days: 14.4 } });
    expect(v.qualifiers).toEqual([
      "The uncertainty here is a generic estimate, not learned from orbit-data track records.",
      "Orbit data for TERRA is 14 days old.",
    ]);
  });
});

describe("wording rules", () => {
  const banned = /\b(safe|safely|confident|confidence|guarantee[ds]?|no risk|industry)\b/i;
  const cases: VerdictInput[] = [
    base, flock("v2"), flock("pigat"), { ...base, pc: 3e-4 }, { ...base, pc: null, missKm: 0.2 },
    { ...base, pc: 1e-14 }, { ...base, pc: 5e-6, maneuvered: true, prior: true },
  ];
  it.each(cases.map((c, i) => [i, c]))("case %s uses none of the banned words", (_, c) => {
    const v = verdict(c as VerdictInput);
    for (const text of [v.headline, v.detail, ...v.qualifiers]) expect(text).not.toMatch(banned);
  });
});

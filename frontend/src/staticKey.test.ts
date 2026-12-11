/** Mirrors STATIC_KEYS in backend/tests/test_export_static.py: the exporter and
 * the frontend must map every API URL to the same snapshot file. */
import { describe, expect, it } from "vitest";
import { staticKey } from "./api";

const STATIC_KEYS: [string, string][] = [
  ["/api/status", "status.json"],
  ["/api/conjunctions/123/encounter", "conjunctions/123/encounter.json"],
  ["/api/globe/sigma?at=2026-12-10T06:00:00.000Z", "globe/sigma__at_2026-12-10T06_00_00.000Z.json"],
  ["/api/globe/replay/x/encounter?as_of=2026-07-26T13%3A17%3A54.606336%2B00%3A00",
    "globe/replay/x/encounter__as_of_2026-07-26T13_17_54.606336_00_00.json"],
  ["/api/globe/replay/x/encounter?as_of=2026-07-26T13:17:54.606336+00:00",
    "globe/replay/x/encounter__as_of_2026-07-26T13_17_54.606336_00_00.json"],
  ["/api/spaceweather?days_back=400&days_ahead=45", "spaceweather__days_back_400_days_ahead_45.json"],
  ["/api/anomalies?limit=1000", "anomalies__limit_1000.json"],
];

describe("staticKey", () => {
  it.each(STATIC_KEYS)("%s", (url, key) => expect(staticKey(url)).toBe(key));
  it("encodes the replay checkpoint the way api.replayEncounter does", () => {
    const asOf = "2026-07-26T13:17:54.606336+00:00";
    expect(staticKey(`/api/globe/replay/x/encounter?as_of=${encodeURIComponent(asOf)}`))
      .toBe("globe/replay/x/encounter__as_of_2026-07-26T13_17_54.606336_00_00.json");
  });
});

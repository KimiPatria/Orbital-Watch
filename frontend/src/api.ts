/** Typed client for the FastAPI backend (proxied via Vite in dev). */

export interface Status {
  last_ingest: string | null;
  last_satcat: string | null;
  catalog_size: number;
  watchlist_size: number;
  pipeline_running: boolean;
  last_screening: Record<string, unknown> | null;
  llm: { enabled: boolean; model: string; calls_today: number; daily_cap: number };
  models: {
    uncertainty: ModelProvenance;
    anomaly: ModelProvenance & { threshold?: number };
  };
  thresholds: {
    screen_km: number;
    pc_alert: number;
    miss_alert_km: number;
    horizon_days: number;
  };
}

export interface ModelProvenance {
  artifact: string;
  data_source: string;
  trained_at: string | null;
  n_samples: number;
  notes?: string;
}

export interface WatchlistAsset {
  norad_id: number;
  label: string | null;
  name: string | null;
  hbr_m: number | null;
  tle_epoch: string | null;
  object_type: string | null;
  country: string | null;
  launch_date: string | null;
  perigee_km: number | null;
  apogee_km: number | null;
  inclination: number | null;
  upcoming_max_pc: number | null;
  upcoming_min_miss_km: number | null;
  upcoming_events: number;
  pc_trend: { day: string; max_pc: number | null; events: number }[];
}

export interface Conjunction {
  id: number;
  asset_norad: number;
  object_norad: number;
  asset_name: string | null;
  object_name: string | null;
  object_type: string | null;
  tca: string;
  miss_km: number;
  rel_speed_kms: number;
  pc: number | null;
  hbr_m: number;
  alerted: number;
}

export interface ConjunctionDetail extends Conjunction {
  sigma_asset: number[] | null;
  sigma_object: number[] | null;
  geometry: {
    tca: string;
    asset_r_teme: number[];
    asset_v_teme: number[];
    object_r_teme: number[];
    object_v_teme: number[];
    rel_r_rsw_km: number[];
    rel_v_rsw_kms: number[];
    plane_cov_km2: number[][];
    plane_mu_km: number[];
    hbr_km: number;
    asset_tle_age_days: number;
    object_tle_age_days: number;
    uncertainty_provenance: ModelProvenance;
  } | null;
  asset: Record<string, unknown>;
  object: Record<string, unknown>;
  briefing: { id: number; mode: string; model: string | null; created_at: string } | null;
}

export interface EncounterTrack {
  role: "asset" | "object";
  norad_id: number;
  name: string;
  points_teme_km: number[][];
}

/** TCA-centered tracks for one conjunction: full orbits for geometry lines
 * plus a dense TCA±3 min window that actually resolves a km-scale miss. */
export interface EncounterTracks {
  id: number;
  tca: string;
  miss_km: number;
  rel_speed_kms: number;
  pc: number | null;
  gmst_rad_fine_t0: number;
  fine: { t0: string; step_s: number; tracks: EncounterTrack[] };
  coarse: { tracks: (EncounterTrack & { period_min: number })[] };
}

export interface OrbitTracks {
  t0: string;
  step_s: number;
  gmst_rad_t0: number;
  tracks: { norad_id: number; name: string; points_teme_km: number[][] }[];
}

export interface CatalogPositions {
  t: string;
  gmst_rad: number;
  count: number;
  points: { norad_id: number; name: string; r: number[]; watched: boolean }[];
}

export interface UncertaintyModelInfo {
  provenance: ModelProvenance;
  curves: {
    regime: string;
    points: { age_days: number; sigma_r_km: number; sigma_s_km: number; sigma_w_km: number }[];
  }[];
}

export interface BriefingSummary {
  id: number;
  conjunction_id: number;
  created_at: string;
  mode: string;
  model: string | null;
  asset_name: string | null;
  object_name: string | null;
  tca: string;
  miss_km: number;
  pc: number | null;
}

export interface ObjectDetail {
  norad_id: number;
  satcat: Record<string, unknown> | null;
  tle?: {
    epoch: string; age_days: number; perigee_alt_km: number; apogee_alt_km: number;
    incl_deg: number; ecc: number; mean_motion_rev_day: number; bstar: number;
  };
  sigma_now_km?: number[];
  uncertainty_curve?: { age_days: number; sigma_r_km: number; sigma_s_km: number; sigma_w_km: number }[];
  uncertainty_provenance?: ModelProvenance;
  anomalies: { epoch: string; prev_epoch: string; score: number; kind: string | null }[];
  tle_history: { count: number; first: string | null; last: string | null };
}

/* ---- historical replay (backtest) ----
 * Everything under /api/replay is archival-data reprocessing, tagged
 * data_source="historical_replay" by the backend so it can never be
 * confused with live monitoring output. */

export interface ReplayScenario {
  id: string;
  title: string;
  primary: { norad_id: number; name: string };
  secondary: { norad_id: number; name: string };
  outcome: string;
  outcome_utc: string;
  outcome_note: string;
  window_days: number;
  cached_tles: { primary: number; secondary: number };
  points: number;
  computed_at: string | null;
  data_source: string;
  running?: boolean;
}

export interface ReplayPoint {
  as_of: string;
  lead_hours: number;
  tca: string;
  miss_km: number;
  rel_speed_kms: number;
  pc: number | null;
  sigma_primary: number[] | null;
  sigma_secondary: number[] | null;
  primary_age_days: number;
  secondary_age_days: number;
  data_source: string;
}

export interface ReplayAnomalyScan {
  norad_id: number;
  name: string;
  pairs_scored: number;
  max_score: number;
  threshold: number;
  flags: { epoch: string; score: number; kind: string }[];
  data_source: string;
}

export interface ReplayDetail {
  scenario: ReplayScenario;
  running: boolean;
  data_source: string;
  thresholds: { pc_alert: number; miss_alert_km: number };
  points: ReplayPoint[];
  final: (ReplayPoint & { geometry: ConjunctionDetail["geometry"] }) | null;
  first_flagged: ReplayPoint | null;
  anomaly_scan: ReplayAnomalyScan[];
}

async function get<T>(path: string): Promise<T> {
  const res = await fetch(path);
  if (!res.ok) throw new Error(`${path}: ${res.status}`);
  return res.json();
}

export const api = {
  status: () => get<Status>("/api/status"),
  watchlist: () => get<WatchlistAsset[]>("/api/watchlist"),
  conjunctions: (params = "") => get<Conjunction[]>(`/api/conjunctions?${params}`),
  conjunction: (id: number) => get<ConjunctionDetail>(`/api/conjunctions/${id}`),
  encounter: (id: number) => get<EncounterTracks>(`/api/conjunctions/${id}/encounter`),
  objectDetail: (norad: number) => get<ObjectDetail>(`/api/objects/${norad}`),
  orbits: (ids: number[], minutes = 100) =>
    get<OrbitTracks>(`/api/orbits?ids=${ids.join(",")}&minutes=${minutes}`),
  catalogPositions: (limit = 6000) =>
    get<CatalogPositions>(`/api/catalog/positions?limit=${limit}`),
  uncertaintyModel: () => get<UncertaintyModelInfo>("/api/uncertainty/model"),
  briefings: () => get<BriefingSummary[]>("/api/briefings"),
  briefing: (id: number) =>
    get<{ id: number; content_md: string; mode: string; model: string | null; created_at: string }>(
      `/api/briefings/${id}`,
    ),
  replayScenarios: () => get<ReplayScenario[]>("/api/replay/scenarios"),
  replayDetail: (id: string) => get<ReplayDetail>(`/api/replay/${id}`),
  runReplay: (id: string) =>
    fetch(`/api/replay/${id}/run`, { method: "POST" }),
  runPipeline: (stages?: string[]) =>
    fetch("/api/pipeline/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ stages: stages ?? null }),
    }),
  forceBriefing: (conjId: number) =>
    fetch(`/api/conjunctions/${conjId}/briefing`, { method: "POST" }).then((r) => r.json()),
};

/** Shared formatters. */
export const fmt = {
  pc(v: number | null | undefined): string {
    if (v == null) return "—";
    if (v === 0) return "<1e-30";
    return v.toExponential(1);
  },
  km(v: number | null | undefined, digits = 2): string {
    return v == null ? "—" : v.toFixed(digits);
  },
  date(iso: string | null | undefined): string {
    if (!iso) return "—";
    return iso.replace("T", " ").slice(0, 16) + "Z";
  },
};

/** Risk banding for an event: drives status color + label (never color alone). */
export function riskBand(pc: number | null, missKm: number):
  { label: string; cls: string; icon: string } {
  if ((pc ?? 0) >= 1e-4 || missKm <= 1)
    return { label: "ALERT", cls: "risk-critical", icon: "▲" };
  if ((pc ?? 0) >= 1e-6 || missKm <= 5)
    return { label: "WATCH", cls: "risk-serious", icon: "◆" };
  return { label: "LOW", cls: "risk-good", icon: "●" };
}

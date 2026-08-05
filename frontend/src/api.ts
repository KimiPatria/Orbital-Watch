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
  /** 2 once the model predicts calibrated quantiles rather than one sigma. */
  version?: number;
  /** "conformal" only when a coverage guarantee was actually measured. */
  calibration?: string;
  levels?: number[];
  sigma_anchor_level?: number;
  scoring?: string;
  target_fpr?: number;
  maneuver_screening?: {
    applied: boolean;
    detector_artifact?: string;
    threshold?: number;
    n_excluded?: number;
    fraction_excluded?: number;
  };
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
  /** Pc re-evaluated at each end of the calibrated sigma band. Null on rows
   *  screened before the model could express one. */
  pc_lo: number | null;
  pc_hi: number | null;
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
    /** Projected covariance at each end of the calibrated band. Absent on
     *  rows screened by a model that could not express one. */
    plane_cov_lo_km2?: number[][] | null;
    plane_cov_hi_km2?: number[][] | null;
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

/** One point of a growth curve. Beyond the three sigma columns it carries a
 *  `q<level>_<component>_km` key per calibrated level, e.g. `q0.954_s_km`. */
export type GrowthPoint = {
  age_days: number;
  sigma_r_km: number;
  sigma_s_km: number;
  sigma_w_km: number;
} & Record<string, number>;

export interface LevelMetrics {
  coverage: number;
  target: number;
  pinball: number;
  coverage_uncalibrated?: number;
  coverage_by_regime?: Record<string, number>;
}

export interface UncertaintyModelInfo {
  provenance: ModelProvenance;
  curves: { regime: string; points: GrowthPoint[] }[];
  levels: number[];
  /** Null for a v1 artifact: it has no calibration evidence to show. */
  calibration: {
    reliability: Record<string, { nominal: number; empirical: number; empirical_v1: number }[]>;
    metrics: Record<string, Record<string, LevelMetrics>>;
    baseline_metrics: Record<string, Record<string, LevelMetrics>>;
    conformal_fallbacks: Record<string, string[]>;
    rejected_models: Record<string, string>;
    regimes: { name: string; perigee_max_km: number }[];
  } | null;
}

export interface AnomalyModelInfo {
  provenance: ModelProvenance & { threshold: number };
  weak_labels: {
    negatives: string;
    positive_pool: string;
    n_never_maneuvers: number | null;
    n_payloads: number | null;
  };
  operating_point: OperatingPoint | null;
  sweep: (OperatingPoint & { target_fpr: number })[] | null;
  roc: { threshold: number; fpr: number; flag_rate: number }[] | null;
  regimes_without_measured_fpr: string[];
}

export interface OperatingPoint {
  threshold: number;
  fpr_never_maneuvers: number;
  flag_rate_payloads: number;
  prevalence_estimate: number;
  precision_estimate: number | null;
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

/* ---- differential-drag avoidance campaigns ----
 * Everything under /api/campaigns is a PLANNED COUNTERFACTUAL trajectory,
 * tagged data_source="campaign_plan" by the backend. It describes what the
 * asset would do if a drag schedule were flown — no flight software exists
 * to fly one, and the UI is styled (dashed, magenta) so it can never read as
 * measured monitoring output. */

export interface VehicleProperties {
  norad_id: number;
  label: string;
  vehicle_class: string;
  mass_kg: number;
  area_min_m2: number;
  area_nominal_m2: number;
  area_max_m2: number;
  safe_area_m2: number;
  drag_coefficient: number;
  slew_time_s: number;
  cd_area_over_mass_nominal: number;
  area_ratio_min: number;
  area_ratio_max: number;
  source: string;
  assumption_note: string;
}

export interface SteerableAsset {
  norad_id: number;
  label: string | null;
  steerable: boolean;
  vehicle: VehicleProperties | null;
  reason: string | null;
}

export interface SpaceWeatherPoint {
  day: string;
  f107: number | null;
  f107_81: number | null;
  ap: number | null;
  data_type: string;
  observed: boolean;
}

export interface SpaceWeather {
  coverage: {
    days: number; first: string | null; last: string | null;
    last_observed: string | null; fetched_at: string | null;
    today: { f107: number; f107_81: number; ap: number; data_type: string } | null;
  };
  points: SpaceWeatherPoint[];
}

export interface CampaignSegment {
  start_s: number; end_s: number;
  start_utc: string; end_utc: string;
  duration_h: number; area_m2: number; area_ratio: number; density_scale: number;
}

/** Columns stored on every campaign row. */
export interface CampaignRow {
  id: number;
  conjunction_id: number;
  asset_norad: number;
  plan_id: number;
  status: "certified" | "infeasible" | "not_steerable";
  reason: string;
  planned_at: string;
  decision_by: string | null;
  lead_hours: number | null;
  displacement_km: number | null;
  displacement_sigma_km: number | null;
  pc_before: number | null;
  pc_after: number | null;
  miss_before_km: number | null;
  miss_after_km: number | null;
  data_source: string;
}

/** List rows join the conjunction and object names; the detail endpoint
 * returns the campaign row alone, so those fields live only here. */
export interface CampaignSummary extends CampaignRow {
  tca: string;
  object_norad: number;
  rel_speed_kms: number;
  asset_name: string | null;
  object_name: string | null;
}

export interface CampaignDetail extends CampaignRow {
  schedule: { t0: string; nominal_area_m2: number; segments: CampaignSegment[] } | null;
  tca_after: string | null;
  pc_after_pessimistic: number | null;
  detail: {
    decision_curve?: {
      start_utc: string; lead_hours: number; certified: boolean;
      pc: number | null; displacement_km: number | null;
    }[];
    timeline?: {
      t_utc: string; hours: number; displacement_km: number;
      final_displacement_km: number; pc_if_stopped_here: number | null;
      miss_if_stopped_here_km: number | null; sigma_km: number;
    }[];
    uncertainty_budget?: Record<string, number>;
    drag_authority?: {
      accel_nominal_m_s2: number; source: string;
      sgp4_accel_m_s2: number | null; physical_accel_m_s2: number | null;
      model_disagreement: number | null; fit_residual: number; note: string;
    };
    vehicle?: VehicleProperties;
    space_weather?: { at_start: SpaceWeatherPoint; forecast_days_in_window: number };
    model_validity?: {
      altitude_change_km: number; scale_height_km: number;
      radial_term_neglected_km: number; note: string;
    };
    geometry_after?: NonNullable<ConjunctionDetail["geometry"]>;
    geometry_before?: NonNullable<ConjunctionDetail["geometry"]>;
    baseline?: {
      source: string; pc: number; miss_km: number;
      sigma_alongtrack_combined_km: number; miss_drift_km: number; stale: boolean;
      screening_row: { pc: number | null; miss_km: number; tca: string };
    };
    sigma_alongtrack_combined_km?: number;
    best_displacement_km?: number;
    displacement_sigma_km?: number;
    failing_test?: string;
    thresholds?: { pc_alert: number; miss_alert_km: number; margin_sigma: number };
  } | null;
}

export interface CampaignForConjunction {
  conjunction_id: number;
  data_source: string;
  steerable: boolean;
  vehicle: VehicleProperties | null;
  reason_not_steerable: string | null;
  planning: boolean;
  campaign: CampaignDetail | null;
}

export interface CampaignUplink {
  campaign_id: number;
  format: {
    magic: string; version: number; bytes: number;
    header_bytes: number; segment_bytes: number; max_segments: number;
  };
  hex: string;
  decoded: {
    satellite_id: number; plan_id: number; supersedes: number; epoch: string;
    valid_from_s: number; valid_until_s: number;
    area_min_m2: number; area_max_m2: number; safe_area_m2: number;
    planned_area_time_m2_s: number;
    segments: { start_s: number; duration_s: number; area_m2: number; mode: number }[];
  };
  data_source: string;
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
  anomalyModel: () => get<AnomalyModelInfo>("/api/anomalies/model"),
  briefings: () => get<BriefingSummary[]>("/api/briefings"),
  briefing: (id: number) =>
    get<{ id: number; content_md: string; mode: string; model: string | null; created_at: string }>(
      `/api/briefings/${id}`,
    ),
  replayScenarios: () => get<ReplayScenario[]>("/api/replay/scenarios"),
  replayDetail: (id: string) => get<ReplayDetail>(`/api/replay/${id}`),
  runReplay: (id: string) =>
    fetch(`/api/replay/${id}/run`, { method: "POST" }),
  vehicles: () => get<{ assets: SteerableAsset[] }>("/api/vehicles"),
  spaceWeather: () => get<SpaceWeather>("/api/spaceweather?days_back=30&days_ahead=21"),
  campaigns: () => get<CampaignSummary[]>("/api/campaigns"),
  campaignFor: (conjId: number) =>
    get<CampaignForConjunction>(`/api/conjunctions/${conjId}/campaign`),
  campaignUplink: (id: number) => get<CampaignUplink>(`/api/campaigns/${id}/uplink`),
  planCampaign: (conjId: number) =>
    fetch(`/api/conjunctions/${conjId}/campaign/plan`, { method: "POST" }),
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

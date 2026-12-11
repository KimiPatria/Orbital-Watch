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
  /** "pigat" when the graph model is the one served. */
  model?: string;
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
    /** Set when the stored values were recalculated after the screening. */
    recomputed?: { at: string; reason: string; previous: { pc: number | null; miss_km: number } };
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
  /** "screening": the TLEs this event was screened with; "current" is the
   *  fallback when the history no longer holds them. */
  tle_source?: "screening" | "current";
  pair?: EncounterPair;
  gmst_rad_fine_t0: number;
  fine: { t0: string; step_s: number; tracks: EncounterTrack[] };
  coarse: { tracks: (EncounterTrack & { period_min: number })[] };
}

/** One principal axis of a covariance: 1-sigma length and unit direction in
 *  the covariance's own frame (RSW for `axes_rsw`). */
export interface CovAxis { sigma_km: number; dir: [number, number, number] }

/** The served model's nominal uncertainty for one orbit track at t0. */
export interface TrackUncertainty {
  age_days?: number;
  extrapolated?: boolean;
  sigma_rsw_km?: [number, number, number];
  axes_rsw?: CovAxis[];
  context_mode?: string | null;
  error?: string;
}

/** One object's covariance at one band end ("lo" 0.5, "nominal" 0.683
 *  anchor = 1-sigma equivalent, "hi" 0.997). */
export interface UqBandEnd {
  sigma_rsw_km: [number, number, number];
  corr_rsw: { RS: number; RW: number; SW: number };
  cov_rsw_km2: number[][];
  cov_teme_km2: number[][];
  axes_rsw: CovAxis[];
}

export interface UqObject {
  norad_id: number;
  r_teme_km: [number, number, number];
  v_teme_kms: [number, number, number];
  rsw_to_teme: number[][];
  tle_age_days: number;
  bands: Partial<Record<"lo" | "nominal" | "hi", UqBandEnd>>;
  mean_shift_teme_km: [number, number, number] | null;
  context_mode: string | null;
}

export type UqModel =
  | { available: false; reason: string }
  | {
      available: true;
      calibration: string;
      context_mode: string | null;
      pc: number; pc_lo: number | null; pc_hi: number | null; pc_band: boolean;
      miss_corrected_km: number | null;
      plane: { cov_km2: number[][]; cov_lo_km2?: number[][]; cov_hi_km2?: number[][] };
      asset: UqObject;
      object: UqObject;
    };

/** Both uncertainty models at an encounter's (exactly refined) TCA. */
export interface EncounterUncertainty {
  tca: string;
  hbr_km: number;
  miss_km: number;
  rel_speed_kms: number;
  plane: {
    origin_teme_km: [number, number, number];
    x_hat: [number, number, number];
    z_hat: [number, number, number];
    normal: [number, number, number];
    miss_plane_km: number;
  };
  models: { v2: UqModel; pigat: UqModel };
  stored_pc?: number | null;
  tle_source?: "screening" | "current";
}

export interface SyntheticParams {
  asset?: number;
  miss_m: number;
  crossing_deg: number;
  asset_age_d: number;
  object_age_d: number;
  miss_axis: "radial" | "lateral";
}

/** A constructed encounter: same shape as EncounterTracks plus its
 *  uncertainty and how it was made. */
export interface SyntheticEncounter extends EncounterTracks {
  uncertainty: EncounterUncertainty;
  synthetic: {
    spec: Record<string, number | string>;
    note: string;
    asset: { norad_id: number; name: string; tle: [string, string]; epoch: string };
    object: { norad_id: number; name: string; tle: [string, string]; epoch: string };
    requested_tca: string;
    achieved: { tca: string; miss_m: number; miss_plane_m: number; crossing_deg: number };
    pc_model: string;
  };
}

/* ---- globe console: bulk columnar payloads (backend/app/api/globe.py) ---- */

/** Every current TLE, parallel arrays. `type` is SATCAT: PAY / R/B / DEB / UNK. */
export interface GlobeCatalog {
  count: number;
  epoch_max: string | null;
  last_ingest: string | null;
  norad: number[];
  name: string[];
  line1: string[];
  line2: string[];
  type: string[];
  country: string[];
  perigee_km: number[];
  apogee_km: number[];
}

export interface GlobeSigma {
  at: string;
  model: string;
  component: string;
  /** `GlobeCatalog` order; null outside the ages the model was fitted on. */
  sigma_s_km: (number | null)[];
}

/** Every screened conjunction, parallel arrays, oldest TCA first. */
export interface GlobeEvents {
  id: number[];
  asset: number[];
  object: number[];
  /** Unix seconds. */
  tca: number[];
  miss_km: number[];
  rel_speed_kms: number[];
  pc: (number | null)[];
  pc_lo: (number | null)[];
  pc_hi: (number | null)[];
  alerted: number[];
  asset_name: (string | null)[];
  object_name: (string | null)[];
  object_type: (string | null)[];
  /** Asset position at TCA as screened, TEME km. */
  r: ([number, number, number] | null)[];
  /** Screened again later from fresher TLEs; the later row is the one to show. */
  superseded: boolean[];
  screenings: number[];
  /** A later run covered this pass with fresher TLEs and it is no longer close. */
  cleared: boolean[];
  /** Time actually screened, [start, end] Unix seconds. */
  coverage: [number, number][];
}

export interface GlobeUncertainty {
  at: string;
  model: string;
  objects: Record<string, TrackUncertainty>;
}

export interface PairTle { norad_id: number; name: string; tle: [string, string]; epoch: string }
export interface EncounterPair { asset: PairTle; object: PairTle }

export interface ReplayEncounter {
  scenario: string;
  as_of: string;
  data_source: string;
  tle_source: "archive";
  pair: EncounterPair;
  uncertainty: EncounterUncertainty;
}

export interface Anomaly {
  id: number;
  norad_id: number;
  name: string | null;
  epoch: string;
  prev_epoch: string;
  score: number;
  kind: string | null;
  features: Record<string, number> | null;
  detected_at?: string;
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

/* ---- PI-GAT (opt-in graph uncertainty model) ----
 * `/api/uncertainty/pigat` serves the frozen test-benchmark report
 * (docs/pigat-design.md 6.2) as stored: these are held-out numbers measured
 * once, never recomputed by the UI. R/S/W lists are [R, S, W]. */

export interface CI { point: number; lo: number; hi: number }
export interface BootCI extends CI {
  boot_mean: number; boot_sd: number; reps: number; frac_gt_0: number;
}
export interface MeanStd { mean: number; std: number }

export interface PigatArm {
  arm: string;
  desc: string;
  n_seeds: number;
  /** A0 only: SGP4 RMSE with no mean correction, km. */
  rmse_km?: number[];
  /** Flattened keys, e.g. "uncorrected.joint_coverage.0.954". */
  metrics?: Record<string, MeanStd>;
  volume_ratio_vs_A1?: MeanStd;
  note?: string;
}

export interface PigatGroupCoverage {
  n: number;
  n_objects: number;
  pigat_joint_0954: CI;
  pigat_isolated_joint_0954: CI;
  v2_diag_joint_0954: CI;
  pigat_marginal_0954: number[];
  v2_marginal_0954: number[];
  pigat_median_logdet_0954: number;
}

export interface PigatFlockRun {
  context_mode: string | null;
  sigma_S_asset_km: number;
  sigma_S_object_km: number;
  combined_alongtrack_marginal_km: number;
  combined_alongtrack_joint_cov_km: number | null;
  combined_projected_km: number;
  pc: number;
  planner_status: string;
  planner_displacement_km: number;
  planner_sigma_alongtrack_combined_km: number;
  failing_test: string | null;
}

export interface PigatReplayRun {
  n_points: number;
  peak_pc: number;
  peak_at: string;
  context_modes: string[];
  weather_defaulted_all: boolean;
  series: [string, number, number][];
}

export interface PigatExample {
  label: string;
  level: number;
  frame: string;
  units: string;
  pigat_cov: number[][];
  pigat_corr: number[][];
  v2_cov_diag: number[][];
  source?: string;
  rule?: string;
  y_km?: number[];
}

export interface PigatCrossCorr {
  n: number;
  rank: CI;
  pearson: CI;
}

export interface PigatReport {
  kind: string;
  version: number;
  provenance: {
    arm: string; seed: number; selected_by: string;
    production_sha256: string; v2_sha256: string;
    run_sha256: Record<string, string>;
    eval_date: string; split: string; rows: number; objects: number;
    script: string; protocol: string; limitations: string[];
  };
  levels: number[];
  arms: PigatArm[];
  reliability: {
    grid: number[];
    v2: { marginal: Record<"R" | "S" | "W", number[]>; joint_diag: number[] };
    pigat: {
      seed: string;
      marginal: Record<"R" | "S" | "W", number[]>;
      joint: number[]; joint_raw: number[]; joint_isolated: number[];
    };
  };
  coverage_by_group: Record<string, Record<string, PigatGroupCoverage>>;
  correlation_by_regime: Record<string, { RS: number; RW: number; SW: number; n: number }>;
  bootstrap: {
    reps: number; cluster: string;
    differences: Record<string, { joint_coverage_0954: BootCI; median_logdet_0954: BootCI }>;
  };
  cross_correlation: {
    normalisation: string; statistic: string; split: string;
    components: Record<"R" | "S" | "W", Record<string, PigatCrossCorr | CI>>;
  };
  flock: {
    event: {
      asset: number; secondary: number; tca: string; plan_now: string;
      readme_displacement_km: number; readme_v2_combined_sigma_km: number;
    };
    runs: Record<string, PigatFlockRun>;
    backend_test_skip: string[];
  };
  replay: {
    scenario: string;
    quantile: PigatReplayRun;
    pigat: PigatReplayRun;
    paired: Record<string, Record<string, number>>;
  };
  examples: PigatExample[];
}

export interface PigatInfo {
  available: boolean;
  reason: string | null;
  /** The configured setting (OCW_UNCERTAINTY_MODEL). */
  active_model: string;
  /** What screening actually serves (differs on a fallback). */
  served_model: string;
  fallback_reason: string | null;
  default_model: string;
  enable: string;
  provenance: (ModelProvenance & {
    model: string; arm?: string; seed?: number; selected_by?: string;
    conformal_set?: string; mean_correction?: boolean; context_mode?: string;
    context?: { enabled: boolean; uses_graph: boolean };
  }) | null;
  artifact_sha256: string | null;
  /** null when either hash is unknown. */
  report_matches_artifact: boolean | null;
  report: PigatReport | null;
  report_reason: string | null;
}

export interface PigatDiagnostics {
  available: true;
  norad_id: number;
  name: string | null;
  frame: string;
  active_model: string;
  /** "now" or "tle_epoch_plus_age_days" (the `age_days` query parameter). */
  evaluated_at: string;
  /** TLE ages present in the training pairs, days. */
  trained_age_days: [number, number];
  /** tau outside trained_age_days: the network is extrapolating. */
  out_of_trained_range: boolean;
  diagnostics: {
    norad_id: number;
    tle_epoch: string;
    at: string;
    tau_days: number;
    snapshot_day: string;
    mode: string;
    isolated_reason: string | null;
    calibration_table: string;
    conformal_set: string;
    regime: string;
    n_neighbours: number;
    neighbours: number[];
    n_context: number;
    n_context_edges: number;
    context_build_s: number;
    context_forward_s: number;
    query_history: string;
    weather: {
      day: string; f107: number | null; f107_trail81: number | null; ap: number | null;
      carried_days: number; defaulted: boolean;
    };
    mu_km: number[];
    Sigma_km2: number[][];
    corr: number[][];
    sigma_km: number[];
    dT_K: number | null;
    g_free_kmday2: number | null;
    band: {
      lo: number[]; nominal: number[]; hi: number[];
      cov_lo: number[][]; cov_nominal: number[][]; cov_hi: number[][];
      mean_rsw_km?: number[];
      context_mode: string;
    };
  };
  v2: { lo: number[]; nominal: number[]; hi: number[]; calibration: string; artifact: string };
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

/** Burns the sequence detector found in one object's TLE history. `margin` is
 * the score above the alarm threshold, one per TLE step ending at `t`. */
export interface ManeuverHistory {
  status: "ok" | "short_history" | "no_model";
  t?: string[];
  /** null where a gap between TLEs is too long to score. */
  margin?: (number | null)[];
  burns?: {
    after: string; by: string; da_km: number; margin: number;
    /** Scored with later TLEs in view, not only the past. */
    confirmed: boolean;
    /** Share of equally strong alarms that were real burns on labelled satellites. */
    real_share: number;
  }[];
}

/** A pass's Pc at each TLE update, and a forecast of its final Pc from the updates
 * 2+ days out when a forecaster is installed that passed the check on this system's
 * own passes (none has, so far: docs/risk-forecast.md). */
export interface RiskOutlook {
  history: { at: string; time_to_tca: number; log_pc: number }[];
  forecast?: {
    p_high: number;
    final_log_pc: { q10: number; q50: number; q90: number };
    called_high: boolean;
    warnings_used: number;
    latest_log_pc: number;
    as_of: string;
  } | null;
  model?: { trained_on: string; threshold: number; transfer: { better_than_latest: boolean; note: string } | null } | null;
}

export interface EventManeuver {
  role: "asset" | "object";
  norad: number;
  status: "quiet" | "burned_after" | "unsettled" | "short_history" | "unknown";
  burn?: string;
  real_share?: number;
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
  /** Where the archival TLEs came from; only some sources may be published. */
  tle_source?: string;
  tle_source_label?: string;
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
    /** The planner's density (docs/density.md): learned correction or the app model, and why. */
    density?: {
      rho: number; rho_app: number; alt_km: number; source: "learned_correction" | "atmosphere_model";
      sigma_frac: number | null; log_correction: number; reason: string | null;
    };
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

/* ---- static mode: the public build reads a JSON snapshot instead of the API ---- */

/** True in the public build (VITE_DATA_MODE=static): no backend, every read
 * comes from /data, written by backend/scripts/export_static.py. */
export const STATIC = import.meta.env.VITE_DATA_MODE === "static";

/** Why a control that writes, or computes on demand, is absent from the public site. */
export const LOCAL_ONLY = "This needs the local backend. The public site is a read-only snapshot.";

/** A read the snapshot does not carry: shown as a note, not as a failure. */
export class NotExported extends Error {
  constructor() {
    super("not in the published snapshot, which carries full detail only for watch-level events and the objects in them");
    this.name = "NotExported";
  }
}

/** For errors kept as strings in state. */
export const isNotExported = (message: string | null | undefined) =>
  !!message && message.startsWith("not in the published snapshot");

const UNSAFE = /[^A-Za-z0-9/._-]/g;

/** API URL -> snapshot file under /data. The same rule as static_key() in
 * backend/scripts/export_static.py: keep the two identical. */
export function staticKey(url: string): string {
  const q = url.indexOf("?");
  const path = (q < 0 ? url : url.slice(0, q)).replace(/^\/api\//, "");
  const query = q < 0 ? "" : decodeURIComponent(url.slice(q + 1));
  return (path + (query ? `__${query}` : "")).replace(UNSAFE, "_") + ".json";
}

async function getStatic<T>(path: string): Promise<T> {
  const res = await fetch(`/data/${staticKey(path)}`);
  // a missing file can come back as the SPA's index.html with a 200
  if (!res.ok || !(res.headers.get("content-type") ?? "").includes("json")) throw new NotExported();
  const body = await res.json();
  const err = body?.__static_error;
  if (err) throw new Error(`${path}: ${err.status}${err.detail ? ` ${err.detail}` : ""}`);
  return body as T;
}

const localOnly = (): Promise<never> => Promise.reject(new Error(LOCAL_ONLY));

async function get<T>(path: string): Promise<T> {
  if (STATIC) return getStatic<T>(path);
  const res = await fetch(path);
  if (!res.ok) throw new Error(`${path}: ${res.status}`);
  return res.json();
}

/** Time buckets the snapshot is exported at; the live API takes any time. */
export const SIGMA_BUCKET_MS = 6 * 3_600_000;
export const UQ_BUCKET_MS = 3 * 3_600_000;
const bucketIso = (at: string, ms: number) => new Date(Math.floor(Date.parse(at) / ms) * ms).toISOString();

export const api = {
  status: () => get<Status>("/api/status"),
  watchlist: () => get<WatchlistAsset[]>("/api/watchlist"),
  conjunction: (id: number) => get<ConjunctionDetail>(`/api/conjunctions/${id}`),
  encounter: (id: number) => get<EncounterTracks>(`/api/conjunctions/${id}/encounter`),
  encounterUncertainty: (id: number) =>
    get<EncounterUncertainty>(`/api/conjunctions/${id}/encounter/uncertainty`),
  /** Errors carry the backend's reason (422: geometry it cannot build). */
  syntheticEncounter: async (p: SyntheticParams): Promise<SyntheticEncounter> => {
    if (STATIC) return localOnly();
    const q = new URLSearchParams();
    Object.entries(p).forEach(([k, v]) => v !== undefined && q.set(k, String(v)));
    const res = await fetch(`/api/scenarios/synthetic-encounter?${q}`);
    if (!res.ok) {
      const body = await res.json().catch(() => null);
      throw new Error(body?.detail ?? `synthetic encounter: ${res.status}`);
    }
    return res.json();
  },
  objectDetail: (norad: number) => get<ObjectDetail>(`/api/objects/${norad}`),
  globeCatalog: () => get<GlobeCatalog>("/api/globe/catalog"),
  globeEvents: () => get<GlobeEvents>("/api/globe/events"),
  maneuvers: (norad: number) => get<ManeuverHistory>(`/api/globe/maneuvers/${norad}`),
  eventOutlook: (id: number) => get<RiskOutlook>(`/api/globe/events/${id}/outlook`),
  eventManeuvers: (id: number) => get<EventManeuver[]>(`/api/globe/events/${id}/maneuvers`),
  globeSigma: (at: string) =>
    get<GlobeSigma>(`/api/globe/sigma?at=${encodeURIComponent(STATIC ? bucketIso(at, SIGMA_BUCKET_MS) : at)}`),
  /** The snapshot holds the whole watchlist per time bucket, so it is asked by time only. */
  globeUncertainty: (ids: number[], at: string) =>
    get<GlobeUncertainty>(STATIC
      ? `/api/globe/uncertainty?at=${encodeURIComponent(bucketIso(at, UQ_BUCKET_MS))}`
      : `/api/globe/uncertainty?ids=${ids.join(",")}&at=${encodeURIComponent(at)}`),
  replayEncounter: (id: string, asOf?: string) =>
    get<ReplayEncounter>(`/api/globe/replay/${id}/encounter${asOf ? `?as_of=${encodeURIComponent(asOf)}` : ""}`),
  anomalies: () => get<Anomaly[]>("/api/anomalies?limit=1000"),
  uncertaintyModel: () => get<UncertaintyModelInfo>("/api/uncertainty/model"),
  anomalyModel: () => get<AnomalyModelInfo>("/api/anomalies/model"),
  pigat: () => get<PigatInfo>("/api/uncertainty/pigat"),
  /** Live PI-GAT diagnostics for one object's current TLE. Errors carry the
   * backend's reason (404: no TLE; 503: artifact absent or unusable). */
  pigatDiagnostics: async (norad: number, ageDays?: number | null): Promise<PigatDiagnostics> => {
    if (STATIC) return localOnly();
    const age = ageDays != null ? `&age_days=${ageDays}` : "";
    const res = await fetch(`/api/uncertainty/pigat?norad=${norad}${age}`);
    const body = await res.json().catch(() => null);
    if (!res.ok) {
      const why = body?.reason ?? (typeof body?.detail === "string" ? body.detail : null);
      throw new Error(why ? `${res.status}: ${why}` : `HTTP ${res.status}`);
    }
    return body as PigatDiagnostics;
  },
  briefings: () => get<BriefingSummary[]>("/api/briefings"),
  briefing: (id: number) =>
    get<{ id: number; content_md: string; mode: string; model: string | null; created_at: string }>(
      `/api/briefings/${id}`,
    ),
  replayScenarios: () => get<ReplayScenario[]>("/api/replay/scenarios"),
  replayDetail: (id: string) => get<ReplayDetail>(`/api/replay/${id}`),
  runReplay: (id: string) =>
    STATIC ? localOnly() : fetch(`/api/replay/${id}/run`, { method: "POST" }),
  vehicles: () => get<{ assets: SteerableAsset[] }>("/api/vehicles"),
  spaceWeather: () => get<SpaceWeather>("/api/spaceweather?days_back=400&days_ahead=45"),
  campaigns: () => get<CampaignSummary[]>("/api/campaigns"),
  campaignFor: (conjId: number) =>
    get<CampaignForConjunction>(`/api/conjunctions/${conjId}/campaign`),
  campaignUplink: (id: number) => get<CampaignUplink>(`/api/campaigns/${id}/uplink`),
  planCampaign: (conjId: number) =>
    STATIC ? localOnly() : fetch(`/api/conjunctions/${conjId}/campaign/plan`, { method: "POST" }),
  runPipeline: (stages?: string[]) =>
    STATIC ? localOnly() : fetch("/api/pipeline/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ stages: stages ?? null }),
    }),
  forceBriefing: (conjId: number) =>
    STATIC ? localOnly() : fetch(`/api/conjunctions/${conjId}/briefing`, { method: "POST" }).then((r) => r.json()),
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

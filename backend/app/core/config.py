"""Central configuration. Everything tunable lives here, overridable via
environment variables with the OCW_ prefix (or a .env file in backend/)."""
from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# Repo root = two levels up from this file's package (backend/app/core -> repo)
REPO_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = REPO_ROOT / "data"
ARTIFACT_DIR = Path(__file__).resolve().parents[2] / "ml_artifacts"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="OCW_",
        # Absolute path so this resolves the same regardless of the caller's
        # cwd (training/ scripts, backend/ uvicorn, pytest, etc.).
        env_file=Path(__file__).resolve().parents[2] / ".env",
        extra="ignore",
    )

    # --- storage ---
    db_path: Path = DATA_DIR / "ocw.sqlite3"

    # --- data sources ---
    # CelesTrak GP groups fetched on ingest. "active" covers operational
    # payloads; the debris groups cover the three big fragmentation clouds
    # that dominate LEO conjunction risk.
    celestrak_groups: list[str] = [
        "active",
        "cosmos-2251-debris",
        "iridium-33-debris",
        "fengyun-1c-debris",
        "cosmos-1408-debris",
    ]
    celestrak_base: str = "https://celestrak.org/NORAD/elements/gp.php"
    satcat_url: str = "https://celestrak.org/pub/satcat.csv"
    # Daily F10.7 solar flux + Ap geomagnetic index, observed history plus a
    # 45-day forecast. Drives the atmosphere model behind drag-campaign
    # planning; also the intended source of drag-error features for the
    # uncertainty model, so it lives in its own table rather than in the planner.
    space_weather_url: str = "https://celestrak.org/SpaceData/SW-Last5Years.csv"
    space_weather_max_age_h: float = 12.0   # skip refetch if cached this recently
    http_timeout_s: float = 120.0

    # Optional Space-Track credentials (free account) unlock the full
    # catalog and historical TLEs for training. Never required at runtime.
    spacetrack_user: str = ""
    spacetrack_password: str = ""

    # Space-Track base URL. Defaults to their dedicated test environment so
    # a local/dev run (or a misconfigured CI job) can never silently hit
    # production. Switching to production requires setting BOTH this URL
    # AND spacetrack_allow_production=true — one alone isn't enough, so it
    # can't happen by accident (e.g. copy-pasting a .env with the prod URL
    # already filled in). See backend/app/services/spacetrack.py.
    spacetrack_base_url: str = "https://for-testing-only.space-track.org"
    spacetrack_allow_production: bool = False

    # --- screening ---
    horizon_days: float = 2.0          # how far ahead to screen
    coarse_step_s: float = 60.0        # coarse sampling step
    screen_threshold_km: float = 25.0  # report events with miss below this
    sieve_pad_km: float = 50.0         # apogee/perigee overlap padding
    # Exclude quasi-co-orbital pairs (docked vehicles, formation flyers):
    # they'd register as permanent "conjunctions", and the short-encounter
    # Pc method is invalid at low relative speed anyway.
    min_rel_speed_kms: float = 0.1
    max_rel_speed_kms: float = 15.5    # bounds the coarse capture radius
    refine_window_s: float = 90.0      # fine search half-window around coarse min
    refine_step_s: float = 1.0
    candidate_chunk: int = 400         # catalog objects propagated per batch

    # Hard-body radii by object type (metres); combined radius = sum.
    hbr_payload_m: float = 5.0
    hbr_rocket_body_m: float = 5.0
    hbr_debris_m: float = 1.0

    # --- alerting / briefing gate ---
    pc_alert_threshold: float = 1e-4   # Pc above this triggers a briefing
    miss_alert_km: float = 1.0         # ...or miss distance below this
    llm_enabled: bool = True
    llm_model: str = "gemini-3.1-flash-lite"  # override with OCW_LLM_MODEL
    llm_daily_cap: int = 5             # hard cap; template fallback beyond it
    llm_max_tokens: int = 1200
    gemini_api_key: str = ""           # falls back to GEMINI_API_KEY env

    # --- differential-drag avoidance campaigns ---
    # Vehicle properties (mass, area range, Cd) are data, not code: see
    # backend/vehicles.json. Assets without an entry are not steerable and
    # the planner says so explicitly rather than skipping them.
    vehicles_file: Path = Path(__file__).resolve().parents[2] / "vehicles.json"
    campaign_max_segments: int = 4         # schedule segments searched
    campaign_min_segment_h: float = 6.0    # no segment shorter than this
    campaign_max_lead_days: float = 7.0    # ignore lead time beyond this
    # Discrete drag settings the planner may command, as a fraction of the
    # span between the vehicle's min and max frontal area (0 = min drag /
    # runs ahead, 1 = max drag / falls behind). Coarse on purpose — an
    # exhaustive search over a small grid is defensible; an optimiser whose
    # behaviour can't be explained is not.
    campaign_area_levels: list[float] = [0.0, 0.5, 1.0]
    # Certification margin. Two things are tested at this many sigma: the
    # recomputed Pc must clear the alert gate at both +k and -k sigma of the
    # predicted displacement, and the displacement must exceed its own k-sigma
    # error bar. Note the second test is degenerate in a useful way: the
    # displacement error is multiplicative (sigma = frac * displacement), so
    # "displacement > k*sigma" reduces to "frac < 1/k" — a gate on how well
    # the drag prediction is known, not on how big the plan is. At k=2 that
    # demands better than 50% fractional accuracy, which the density model
    # (25%) plus execution error (15%) can meet; k=3 would demand better than
    # 33% and reject essentially everything. See README.
    campaign_margin_sigma: float = 2.0
    # Note there is deliberately no "Pc must fall by N times" knob. The test
    # that stops a plan from "succeeding" while the real risk is unchanged is
    # physical, not a tuned constant: the displacement must exceed the pair's
    # combined along-track position uncertainty. See
    # planner._certification_failure and README, "When it refuses".
    # Fractional 1-sigma on displacement from attitude/Cd/area execution
    # error. The density-model and solar-forecast terms are not knobs — they
    # come from atmosphere.density_uncertainty_factor, which owns them — and
    # the SGP4-vs-physical model disagreement is measured per object.
    campaign_sigma_execution: float = 0.15
    # Planner density: "learned" applies the correction trained on Swarm densities
    # (ml_artifacts/density_model.json, docs/density.md) where it is valid; "app" keeps
    # atmosphere.density_kg_m3. Either way, inside the trained altitudes the density
    # error charged to the displacement is the measured one, not the assumed 25%.
    density_model: str = "learned"

    # --- position-uncertainty model ---
    # "quantile" = the v2 quantile-regression + conformal artifact (default).
    # "pigat" = the PI-GAT graph model (backend/ml_artifacts/pigat_model.json),
    # opt-in; if that artifact is missing or unusable the v2 model is served
    # and the reason is put in its provenance. docs/pigat-design.md section 7.
    uncertainty_model: str = "quantile"
    # Apply PI-GAT's learned mean error to positions (shift by -mu, use the
    # "corrected" conformal set). Off: positions stay pure SGP4 and the
    # "uncorrected" set (Sigma + mu mu^T) is used.
    pigat_mean_correction: bool = False
    # Build the catalog-graph context from the DB. Off (or no usable context
    # for the query's snapshot day): isolated mode, its own conformal tables.
    pigat_context: bool = True

    # --- API ---
    cors_origins: list[str] = ["http://localhost:5173", "http://127.0.0.1:5173"]


settings = Settings()

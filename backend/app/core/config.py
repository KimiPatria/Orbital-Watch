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

    # --- API ---
    cors_origins: list[str] = ["http://localhost:5173", "http://127.0.0.1:5173"]


settings = Settings()

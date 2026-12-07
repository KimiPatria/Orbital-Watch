"""Optional Space-Track client. Nothing in the live pipeline requires it
(live data comes from CelesTrak). Respect their rate limits: this client is
deliberately slow (1 request per ~3 s), and failed requests are surfaced
immediately rather than retried — see _get below for why.

The only data query is gp_created_since: their recommended optimized GP
query, filtered on CREATION_DATE. There is no gp_history access at all —
a prior production-account suspension was caused by excessive gp_history
querying from CI.

Base URL defaults to Space-Track's test environment (see _resolve_base).
Production requires an explicit, two-part opt-in, and production requests
are refused outside the quiet minutes Space-Track asks scripts to use."""
from __future__ import annotations

import time
from datetime import datetime, timezone

import httpx

from ..core.config import settings

PROD_BASE = "https://www.space-track.org"
TEST_BASE = "https://for-testing-only.space-track.org"

# Space-Track asks scripts to run 10-20 minutes off the top and bottom of
# the hour (09:12 / 09:48 fine, 09:00 / 09:30 not). Inclusive minute ranges.
QUIET_MINUTES = ((10, 20), (40, 50))


def in_quiet_window(now: datetime) -> bool:
    m = now.astimezone(timezone.utc).minute
    return any(lo <= m <= hi for lo, hi in QUIET_MINUTES)


class SpaceTrackClient:
    def __init__(self, user: str = "", password: str = ""):
        self.user = user or settings.spacetrack_user
        self.password = password or settings.spacetrack_password
        if not self.user or not self.password:
            raise RuntimeError(
                "Space-Track credentials missing: set OCW_SPACETRACK_USER / "
                "OCW_SPACETRACK_PASSWORD (free account at space-track.org)"
            )
        self.base = self._resolve_base()
        self._client = httpx.Client(timeout=180, follow_redirects=True)
        self._last_request = 0.0
        self._login()

    @staticmethod
    def _resolve_base() -> str:
        base = settings.spacetrack_base_url.rstrip("/")
        if base == PROD_BASE and not settings.spacetrack_allow_production:
            raise RuntimeError(
                f"Refusing to use Space-Track production ({PROD_BASE}) "
                "without an explicit override. This project defaults to the "
                f"test environment ({TEST_BASE}) after a prior production "
                "suspension caused by excessive gp_history querying from CI. "
                "To deliberately use production, set BOTH "
                "OCW_SPACETRACK_BASE_URL=https://www.space-track.org AND "
                "OCW_SPACETRACK_ALLOW_PRODUCTION=true."
            )
        return base

    def _require_quiet_window(self) -> None:
        if self.base == PROD_BASE and not in_quiet_window(datetime.now(timezone.utc)):
            raise RuntimeError(
                "Refusing to query Space-Track production outside the quiet "
                "minutes (:10-:20 and :40-:50 UTC). Run again then."
            )

    def _login(self) -> None:
        self._require_quiet_window()
        resp = self._client.post(
            f"{self.base}/ajaxauth/login",
            data={"identity": self.user, "password": self.password},
        )
        resp.raise_for_status()

    def _get(self, path: str) -> httpx.Response:
        self._require_quiet_window()
        # crude rate limit: Space-Track allows ~30 req/min; stay well under
        wait = 3.0 - (time.monotonic() - self._last_request)
        if wait > 0:
            time.sleep(wait)
        resp = self._client.get(f"{self.base}{path}")
        self._last_request = time.monotonic()
        # Deliberately no retry-on-failure here: a failed request (rate
        # limit, auth, timeout) propagates to the caller immediately rather
        # than looping. Immediate retries against a rate-limited endpoint
        # are exactly the pattern that caused the prior suspension, and
        # callers must not substitute a fan-out of smaller requests either.
        resp.raise_for_status()
        return resp

    @staticmethod
    def gp_created_since_path(since: datetime) -> str:
        """The one query this project sends: Space-Track's recommended
        optimized GP query, with the lower bound on CREATION_DATE set to the
        time of our previous check — so each record is downloaded once."""
        stamp = since.astimezone(timezone.utc).strftime("%Y-%m-%d%%20%H:%M:%S")
        return (
            "/basicspacedata/query/class/gp/decay_date/null-val"
            f"/CREATION_DATE/%3E{stamp}/format/tle"
        )

    def gp_created_since(self, since: datetime) -> str:
        """TLE text for every on-orbit object whose element set was published
        after `since` (UTC). There is deliberately no gp_history method: that
        class is for one-off queries, and bulk history comes from the yearly
        zip bundles Space-Track publishes (see training/load_tle_zip.py)."""
        return self._get(self.gp_created_since_path(since)).text

    def close(self) -> None:
        self._client.close()

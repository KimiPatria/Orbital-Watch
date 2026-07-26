"""Optional Space-Track client. A free account unlocks the full ~27k-object
catalog and, more importantly, historical TLEs for offline training.
Nothing in the live pipeline requires it. Respect their rate limits:
this client is deliberately slow (1 request per ~3 s), and failed requests
are surfaced immediately rather than retried — see _get below for why.

Base URL defaults to Space-Track's test environment (see
_resolve_base) after a prior production-account suspension caused by
excessive gp_history querying from CI. Production requires an explicit,
two-part opt-in; nothing here can silently point at prod again."""
from __future__ import annotations

import time

import httpx

from ..core.config import settings

PROD_BASE = "https://www.space-track.org"
TEST_BASE = "https://for-testing-only.space-track.org"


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

    def _login(self) -> None:
        resp = self._client.post(
            f"{self.base}/ajaxauth/login",
            data={"identity": self.user, "password": self.password},
        )
        resp.raise_for_status()

    def _get(self, path: str) -> httpx.Response:
        # crude rate limit: Space-Track allows ~30 req/min; stay well under
        wait = 3.0 - (time.monotonic() - self._last_request)
        if wait > 0:
            time.sleep(wait)
        resp = self._client.get(f"{self.base}{path}")
        self._last_request = time.monotonic()
        # Deliberately no retry-on-failure here: a failed request (rate
        # limit, auth, timeout) propagates to the caller immediately rather
        # than looping. Immediate retries against a rate-limited endpoint
        # are exactly the pattern that caused the prior suspension; callers
        # (see training/collect_history.py) fall back to smaller/per-object
        # requests on failure rather than re-hitting the same one.
        resp.raise_for_status()
        return resp

    def gp_latest_tle(self, epoch_since_days: int = 30) -> str:
        """Latest TLE for every object updated in the last N days (3LE text)."""
        path = (
            f"/basicspacedata/query/class/gp/EPOCH/%3Enow-{epoch_since_days}"
            "/orderby/NORAD_CAT_ID/format/3le"
        )
        return self._get(path).text

    def gp_history_tle(self, norad_id: int, start: str, end: str) -> str:
        """Historical TLEs for one object between ISO dates (3LE text)."""
        path = (
            f"/basicspacedata/query/class/gp_history/NORAD_CAT_ID/{norad_id}"
            f"/EPOCH/{start}--{end}/orderby/EPOCH/format/3le"
        )
        return self._get(path).text

    def gp_history_tle_batch(self, norad_ids: list[int], start: str, end: str) -> str:
        """Historical TLEs for *multiple* objects in one request, via a
        comma-delimited NORAD_CAT_ID predicate — Space-Track's documented
        way to combine per-object queries (see their API usage-policy
        guidance on /api-restOperators). Callers should chunk large id
        lists (see training/collect_history.py) to keep URLs reasonable."""
        ids = ",".join(str(n) for n in norad_ids)
        path = (
            f"/basicspacedata/query/class/gp_history/NORAD_CAT_ID/{ids}"
            f"/EPOCH/{start}--{end}/orderby/NORAD_CAT_ID,EPOCH/format/3le"
        )
        return self._get(path).text

    def close(self) -> None:
        self._client.close()

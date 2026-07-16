"""Optional Space-Track client. A free account unlocks the full ~27k-object
catalog and, more importantly, historical TLEs for offline training.
Nothing in the live pipeline requires it. Respect their rate limits:
this client is deliberately slow (1 request per ~3 s)."""
from __future__ import annotations

import time

import httpx

from ..core.config import settings

BASE = "https://www.space-track.org"


class SpaceTrackClient:
    def __init__(self, user: str = "", password: str = ""):
        self.user = user or settings.spacetrack_user
        self.password = password or settings.spacetrack_password
        if not self.user or not self.password:
            raise RuntimeError(
                "Space-Track credentials missing: set OCW_SPACETRACK_USER / "
                "OCW_SPACETRACK_PASSWORD (free account at space-track.org)"
            )
        self._client = httpx.Client(timeout=180, follow_redirects=True)
        self._last_request = 0.0
        self._login()

    def _login(self) -> None:
        resp = self._client.post(
            f"{BASE}/ajaxauth/login",
            data={"identity": self.user, "password": self.password},
        )
        resp.raise_for_status()

    def _get(self, path: str) -> httpx.Response:
        # crude rate limit: Space-Track allows ~30 req/min; stay well under
        wait = 3.0 - (time.monotonic() - self._last_request)
        if wait > 0:
            time.sleep(wait)
        resp = self._client.get(f"{BASE}{path}")
        self._last_request = time.monotonic()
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

    def close(self) -> None:
        self._client.close()

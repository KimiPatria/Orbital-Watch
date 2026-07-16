import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from app.core.config import settings  # noqa: E402


@pytest.fixture(autouse=True)
def tmp_db(tmp_path, monkeypatch):
    """Point every test at a throwaway database."""
    monkeypatch.setattr(settings, "db_path", tmp_path / "test.sqlite3")
    yield


# Real archived ISS TLE (from the python-sgp4 documentation) — epoch 2019-12-09.
ISS_TLE = (
    "1 25544U 98067A   19343.69339541  .00001764  00000-0  40967-4 0  9997",
    "2 25544  51.6439 211.2001 0007417  17.6667  85.6398 15.50103472202482",
)

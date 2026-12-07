"""Space-Track access: the single CREATION_DATE query, the checkpoint that
prevents duplicate downloads, the production guards, the bulk-zip loader, and
the guarantee that no code path can reach gp_history. Fully offline — the
client is faked and httpx never touches the network.

Run from the repo root:  backend/.venv/Scripts/python.exe -m pytest training/tests -q
"""
from __future__ import annotations

import zipfile
from datetime import datetime, timedelta, timezone

import pytest

import collect_history as ch
import load_tle_zip as lz
from app.core.config import settings
from app.core.db import get_conn
from app.services import replay, spacetrack
from app.services.spacetrack import (
    PROD_BASE, SpaceTrackClient, in_quiet_window,
)

L1 = "1 25544U 98067A   19343.69339541  .00001764  00000-0  40967-4 0  9997"
L2 = "2 25544  51.6439 211.2001 0007417  17.6667  85.6398 15.50103472202482"


def _checksum(line: str) -> str:
    body = line[:68]
    return str((sum(int(c) for c in body if c.isdigit()) + body.count("-")) % 10)


_A5 = "ABCDEFGHJKLMNPQRSTUVWXYZ"  # I and O skipped


def catnum_field(norad: int) -> str:
    if norad < 100000:
        return f"{norad:05d}"
    hi, lo = divmod(norad, 10000)
    return _A5[hi - 10] + f"{lo:04d}"


def make_tle(norad: int, epoch: str = "19343.69339541") -> tuple[str, str]:
    f = catnum_field(norad)
    l1 = L1[:2] + f + L1[7:18] + epoch + L1[32:68]
    l2 = L2[:2] + f + L2[7:68]
    return l1 + _checksum(l1), l2 + _checksum(l2)


def tle_text(*items: tuple[int, str], names: bool = True) -> str:
    out = []
    for norad, epoch in items:
        l1, l2 = make_tle(norad, epoch)
        out += ([f"SAT {norad}"] if names else []) + [l1, l2]
    return "\n".join(out) + "\n"


@pytest.fixture(autouse=True)
def tmp_db(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "db_path", tmp_path / "t.sqlite3")
    conn = get_conn()
    conn.executemany("INSERT INTO watchlist (norad_id, label, added_at) VALUES (?,?,?)",
                     [(25544, "ISS", "x")])
    conn.commit()
    return conn


class FakeClient:
    """Stands in for SpaceTrackClient; records every request it is asked for."""
    calls: list[datetime] = []
    reply = ""
    fail = False

    def __init__(self):
        pass

    def gp_created_since(self, since):
        FakeClient.calls.append(since)
        if FakeClient.fail:
            raise RuntimeError("503")
        return FakeClient.reply

    def close(self):
        pass


@pytest.fixture(autouse=True)
def fake_client():
    FakeClient.calls, FakeClient.reply, FakeClient.fail = [], "", False
    return FakeClient


# ---------------------------------------------------------------- the URL

def test_query_is_gp_class_filtered_on_creation_date():
    since = datetime(2026, 12, 7, 9, 12, 5, tzinfo=timezone.utc)
    assert SpaceTrackClient.gp_created_since_path(since) == (
        "/basicspacedata/query/class/gp/decay_date/null-val"
        "/CREATION_DATE/%3E2026-12-07%2009:12:05/format/tle"
    )


def test_since_is_converted_to_utc():
    est = timezone(timedelta(hours=-5))
    since = datetime(2026, 12, 7, 4, 12, 5, tzinfo=est)
    assert "2026-12-07%2009:12:05" in SpaceTrackClient.gp_created_since_path(since)


def test_no_code_path_can_reach_gp_history():
    assert not hasattr(SpaceTrackClient, "gp_history_tle")
    assert not hasattr(SpaceTrackClient, "gp_history_tle_batch")
    assert not hasattr(SpaceTrackClient, "gp_latest_tle")
    import inspect
    for mod in (spacetrack, replay, ch, lz):
        src = inspect.getsource(mod)
        code = [ln for ln in src.splitlines() if "gp_history" in ln and
                not ln.lstrip().startswith(("#", '"', "'")) and "gp_history_tle" in ln]
        assert not code, (mod.__name__, code)


# ----------------------------------------------------------- checkpointing

NOW = datetime(2026, 12, 7, 9, 12, tzinfo=timezone.utc)


def test_first_run_asks_for_last_day_only(tmp_db):
    since, _ = ch.plan(tmp_db, NOW)
    assert since == NOW - timedelta(hours=24)


def test_recent_check_skips_with_no_request(tmp_db, fake_client):
    tmp_db.execute("INSERT INTO meta VALUES (?,?)",
                   (ch.META_KEY, (datetime.now(timezone.utc) - timedelta(hours=3)).isoformat()))
    tmp_db.commit()
    assert ch.collect(200, client_factory=FakeClient) == 0
    assert fake_client.calls == []


def test_stale_check_requests_exactly_since_previous_check_no_overlap(tmp_db):
    prev = NOW - timedelta(days=2)
    tmp_db.execute("INSERT INTO meta VALUES (?,?)", (ch.META_KEY, prev.isoformat()))
    tmp_db.commit()
    since, _ = ch.plan(tmp_db, NOW)
    assert since == prev


def test_collect_sends_one_request_stores_targets_and_advances_checkpoint(tmp_db, fake_client):
    fake_client.reply = tle_text((25544, "19343.69339541"), (99999, "19343.70000000"))
    before = datetime.now(timezone.utc)
    stored = ch.collect(0, client_factory=FakeClient)
    assert len(fake_client.calls) == 1
    assert stored == 1  # 99999 is neither watched nor sampled
    rows = tmp_db.execute("SELECT norad_id, source FROM tle_history").fetchall()
    assert [(r["norad_id"], r["source"]) for r in rows] == [(25544, "spacetrack")]
    cp = ch.last_check(tmp_db)
    assert cp is not None and cp >= before
    # an immediate second run sends nothing: the checkpoint blocks it
    assert ch.collect(0, client_factory=FakeClient) == 0
    assert len(fake_client.calls) == 1


def test_second_run_after_interval_asks_only_since_first_checkpoint(tmp_db, fake_client):
    fake_client.reply = tle_text((25544, "19343.69339541"))
    ch.collect(0, client_factory=FakeClient)
    first_cp = ch.last_check(tmp_db)
    # time passes: age the checkpoint, then run again
    aged = first_cp - timedelta(hours=30)
    tmp_db.execute("UPDATE meta SET value=? WHERE key=?", (aged.isoformat(), ch.META_KEY))
    tmp_db.commit()
    ch.collect(0, client_factory=FakeClient)
    assert fake_client.calls[1] == aged


def test_failure_makes_one_attempt_and_keeps_checkpoint(tmp_db, fake_client):
    fake_client.fail = True
    with pytest.raises(RuntimeError):
        ch.collect(0, client_factory=FakeClient)
    assert len(fake_client.calls) == 1          # no retry, no fan-out
    assert ch.last_check(tmp_db) is None        # next run asks for the same range
    assert tmp_db.execute("SELECT COUNT(*) c FROM tle_history").fetchone()["c"] == 0


# ------------------------------------------------------ production guards

@pytest.mark.parametrize("hh,mm,ok", [
    (9, 12, True), (9, 48, True), (9, 10, True), (9, 20, True), (9, 40, True),
    (9, 50, True), (9, 0, False), (9, 30, False), (9, 5, False), (9, 25, False),
    (9, 35, False), (9, 55, False), (9, 59, False),
])
def test_quiet_window(hh, mm, ok):
    assert in_quiet_window(datetime(2026, 12, 7, hh, mm, tzinfo=timezone.utc)) is ok


def _no_network(monkeypatch):
    import httpx

    def boom(*a, **k):
        raise AssertionError("network used")
    monkeypatch.setattr(httpx.Client, "post", boom)
    monkeypatch.setattr(httpx.Client, "get", boom)


def test_default_base_is_the_test_server():
    assert settings.spacetrack_base_url == spacetrack.TEST_BASE


def test_production_needs_both_opt_ins(monkeypatch):
    _no_network(monkeypatch)
    monkeypatch.setattr(settings, "spacetrack_user", "u")
    monkeypatch.setattr(settings, "spacetrack_password", "p")
    monkeypatch.setattr(settings, "spacetrack_base_url", PROD_BASE)
    monkeypatch.setattr(settings, "spacetrack_allow_production", False)
    with pytest.raises(RuntimeError, match="explicit override"):
        SpaceTrackClient()


def test_production_refused_outside_quiet_minutes_before_any_network(monkeypatch):
    _no_network(monkeypatch)
    monkeypatch.setattr(settings, "spacetrack_user", "u")
    monkeypatch.setattr(settings, "spacetrack_password", "p")
    monkeypatch.setattr(settings, "spacetrack_base_url", PROD_BASE)
    monkeypatch.setattr(settings, "spacetrack_allow_production", True)
    monkeypatch.setattr(spacetrack, "in_quiet_window", lambda now: False)
    with pytest.raises(RuntimeError, match="quiet"):
        SpaceTrackClient()   # login is a request too; refused before sending


def test_test_server_is_not_time_gated(monkeypatch):
    import httpx

    sent = []

    class R:
        status_code = 200
        text = ""
        def raise_for_status(self): pass

    monkeypatch.setattr(httpx.Client, "post", lambda self, url, **k: sent.append(url) or R())
    monkeypatch.setattr(settings, "spacetrack_user", "u")
    monkeypatch.setattr(settings, "spacetrack_password", "p")
    monkeypatch.setattr(settings, "spacetrack_base_url", spacetrack.TEST_BASE)
    monkeypatch.setattr(spacetrack, "in_quiet_window", lambda now: False)
    SpaceTrackClient()
    assert sent and sent[0].startswith(spacetrack.TEST_BASE)


def test_client_does_not_retry_and_spaces_requests(monkeypatch):
    import httpx

    class R:
        def __init__(self, code): self.status_code, self.text = code, ""
        def raise_for_status(self):
            if self.status_code >= 400:
                raise httpx.HTTPStatusError("x", request=None, response=None)

    gets = []
    monkeypatch.setattr(httpx.Client, "post", lambda self, url, **k: R(200))
    monkeypatch.setattr(httpx.Client, "get", lambda self, url, **k: gets.append(url) or R(503))
    monkeypatch.setattr(settings, "spacetrack_user", "u")
    monkeypatch.setattr(settings, "spacetrack_password", "p")
    monkeypatch.setattr(settings, "spacetrack_base_url", spacetrack.TEST_BASE)
    c = SpaceTrackClient()
    with pytest.raises(httpx.HTTPStatusError):
        c.gp_created_since(NOW)
    assert len(gets) == 1


# ----------------------------------------------------------- bulk zip load

def _zip(path, members: dict[str, str]):
    with zipfile.ZipFile(path, "w") as z:
        for name, text in members.items():
            z.writestr(name, text)
    return path


def test_zip_loader_filters_to_targets_and_is_idempotent(tmp_db, tmp_path):
    members = {
        "a.txt": tle_text((25544, "19343.69339541"), (25544, "19344.69339541"),
                          (88888, "19343.5")),
        "sub/b.tle": tle_text((25544, "19345.69339541"), (77777, "19343.5"), names=False),
    }
    z = _zip(tmp_path / "2019.zip", members)
    seen, new = lz.load_zip(tmp_db, z, {25544})
    assert (seen, new) == (3, 3)
    rows = tmp_db.execute("SELECT DISTINCT norad_id, source FROM tle_history").fetchall()
    assert [(r["norad_id"], r["source"]) for r in rows] == [(25544, "spacetrack_bulk")]
    seen2, new2 = lz.load_zip(tmp_db, z, {25544})
    assert (seen2, new2) == (3, 0)             # re-running changes nothing
    assert tmp_db.execute("SELECT COUNT(*) c FROM tle_history").fetchone()["c"] == 3


@pytest.mark.parametrize("field,expected", [
    ("25544", 25544), ("99999", 99999), ("A0001", 100001), ("A9999", 109999),
    ("H0000", 170000), ("J0000", 180000), ("N0000", 220000), ("P0000", 230000),
    ("Z9999", 339999), ("I0001", None), ("O0001", None), ("12x45", None),
])
def test_alpha5_catalog_numbers(field, expected):
    assert lz._norad_of("1 " + field) == expected


def test_alpha5_decoding_agrees_with_sgp4():
    from sgp4.api import Satrec
    for n in (100001, 109999, 170000, 180000, 230000, 339999):
        l1, l2 = make_tle(n)
        assert Satrec.twoline2rv(l1, l2).satnum == n
        assert lz._norad_of(l1) == n


def test_zip_loader_keeps_six_digit_targets(tmp_db, tmp_path):
    text = tle_text((100001, "19343.69339541"), (25544, "19343.69339541"),
                    (100002, "19343.69339541"))
    z = _zip(tmp_path / "a5.zip", {"m.txt": text})
    seen, new = lz.load_zip(tmp_db, z, {100001})
    assert (seen, new) == (1, 1)
    row = tmp_db.execute("SELECT norad_id, line1 FROM tle_history").fetchone()
    assert row["norad_id"] == 100001 and row["line1"][2:7] == "A0001"


def test_collect_keeps_six_digit_targets(tmp_db, fake_client):
    tmp_db.execute("INSERT INTO watchlist (norad_id, label, added_at) VALUES (?,?,?)",
                   (100001, "NEW", "x"))
    tmp_db.commit()
    fake_client.reply = tle_text((100001, "19343.69339541"), (100002, "19343.69339541"))
    assert ch.collect(0, client_factory=FakeClient) == 1
    ids = [r["norad_id"] for r in tmp_db.execute("SELECT norad_id FROM tle_history")]
    assert ids == [100001]


def test_zip_loader_skips_malformed_lines(tmp_db, tmp_path):
    text = tle_text((25544, "19343.69339541")) + "1 25544 garbage\n2 25544 garbage\n"
    z = _zip(tmp_path / "x.zip", {"m.txt": text})
    seen, new = lz.load_zip(tmp_db, z, {25544})
    assert (seen, new) == (1, 1)


# ------------------------------------------------------------------ replay

def test_replay_never_reaches_space_track(monkeypatch, tmp_path):
    monkeypatch.setattr(replay, "REPLAY_DIR", tmp_path)   # no snapshots here
    boom = lambda *a, **k: (_ for _ in ()).throw(AssertionError("Space-Track used"))
    monkeypatch.setattr(spacetrack.SpaceTrackClient, "__init__", boom)
    sc = next(iter(replay.SCENARIOS.values()))
    with pytest.raises(RuntimeError, match="never queries Space-Track"):
        replay.ensure_scenario_tles(sc)

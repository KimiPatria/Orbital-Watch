"""OMM ingest: 6-digit catalog numbers, exact TLE reproduction, CelesTrak's 403.

The reference lines below are CelesTrak's own FORMAT=tle output for the same
element sets as the CSV records (both downloaded 2026-12-07). On that day the
formatter matched CelesTrak byte for byte on all 719 objects of the stations,
visual and geo groups; these cases are the ones that needed care.
"""
import csv
import io

import httpx
import pytest

from app.astro.tle import alpha5, omm_to_tle, parse_omm_csv, parse_tle
from app.core.db import get_conn
from app.services import ingest

HEADER = ("OBJECT_NAME,OBJECT_ID,EPOCH,MEAN_MOTION,ECCENTRICITY,INCLINATION,RA_OF_ASC_NODE,"
          "ARG_OF_PERICENTER,MEAN_ANOMALY,EPHEMERIS_TYPE,CLASSIFICATION_TYPE,NORAD_CAT_ID,"
          "ELEMENT_SET_NO,REV_AT_EPOCH,BSTAR,MEAN_MOTION_DOT,MEAN_MOTION_DDOT")
ISS = ("ISS (ZARYA),1998-067A,2026-12-06T22:32:47.833728,15.49758380,.0007394,51.6298,165.1374,"
       "102.8447,257.3368,0,U,25544,999,59853,.16631E-3,.8972E-4,0")
# 8-digit eccentricity in OMM; CelesTrak's TLE truncates it (0004473), not rounds.
KNACKSAT = ("KNACKSAT-2,1998-067YA,2026-12-06T15:56:11.690880,15.86825356,.00044739,51.6198,"
            "133.8747,204.3727,155.7066,0,U,67683,999,4737,.89988491E-3,.242106E-2,0")
# Negative ndot, zero B*, GEO.
TDRS = ("TDRS 3,1988-091B,2026-12-06T21:11:29.275008,1.00280970,.0043207,12.4724,339.8631,"
        "354.3781,10.2144,0,U,19548,999,12712,0,-.293E-5,0")
# 6-digit catalog number: absent from CelesTrak's TLE output altogether.
SOYUZ = ("SOYUZ-MS 29,2026-162A,2026-12-06T20:59:56.422176,15.49758380,.00073685,51.6298,"
         "165.4565,102.6523,257.5290,0,U,100057,999,59966,.17591258E-3,.9517E-4,0")

CELESTRAK_TLE = {
    25544: ("1 25544U 98067A   26340.93944252  .00008972  00000+0  16631-3 0  9998",
            "2 25544  51.6298 165.1374 0007394 102.8447 257.3368 15.49758380598533"),
    67683: ("1 67683U 98067YA  26340.66402420  .00242106  00000+0  89988-3 0  9998",
            "2 67683  51.6198 133.8747 0004473 204.3727 155.7066 15.86825356 47378"),
    19548: ("1 19548U 88091B   26340.88297772 -.00000293  00000+0  00000+0 0  9991",
            "2 19548  12.4724 339.8631 0043207 354.3781  10.2144  1.00280970127121"),
}


def _rec(row: str) -> dict:
    return next(csv.DictReader(io.StringIO(HEADER + "\n" + row)))


@pytest.mark.parametrize("row", [ISS, KNACKSAT, TDRS])
def test_omm_reproduces_celestrak_tle_text(row):
    rec = _rec(row)
    _, l1, l2 = omm_to_tle(rec)
    assert (l1, l2) == CELESTRAK_TLE[int(rec["NORAD_CAT_ID"])]


def test_six_digit_object_parses_with_its_real_catalog_number():
    name, l1, l2 = omm_to_tle(_rec(SOYUZ))
    assert l1[2:7] == "A0057" and l2[2:7] == "A0057"
    t = parse_tle(l1, l2, name)
    assert t.norad_id == 100057
    assert t.name == "SOYUZ-MS 29"
    assert 400 < t.perigee_alt_km < 430   # docked at the ISS, as its elements say


def test_alpha5_encoding():
    assert alpha5(99999) == "99999"
    assert alpha5(100000) == "A0000"
    assert alpha5(180000) == "J0000"   # I is skipped
    assert alpha5(339999) == "Z9999"
    with pytest.raises(ValueError):
        alpha5(340000)


def test_parse_omm_csv_skips_malformed_rows():
    text = HEADER + "\n" + ISS + "\n" + "BROKEN,,,,,,,,,,,1,,,,,\n" + SOYUZ + "\n"
    assert [t.norad_id for t in parse_omm_csv(text)] == [25544, 100057]


def _client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_fetch_uses_csv_and_reads_six_digit_objects():
    seen = {}

    def handler(request):
        seen.update(request.url.params)
        return httpx.Response(200, text=HEADER + "\n" + ISS + "\n" + SOYUZ + "\n")

    with _client(handler) as c:
        got = ingest.fetch_celestrak_group("stations", c)
    assert seen["FORMAT"] == "csv" and seen["GROUP"] == "stations"
    assert sorted(t.norad_id for t in got) == [25544, 100057]


def test_not_updated_403_means_unchanged_and_other_errors_stop():
    not_updated = "GP data has not updated since your last successful download of GROUP=stations"
    with _client(lambda r: httpx.Response(403, text=not_updated)) as c:
        assert ingest.fetch_celestrak_group("stations", c) is None
    with _client(lambda r: httpx.Response(403, text="Forbidden")) as c, pytest.raises(httpx.HTTPStatusError):
        ingest.fetch_celestrak_group("stations", c)
    with _client(lambda r: httpx.Response(404, text="")) as c, pytest.raises(httpx.HTTPStatusError):
        ingest.fetch_celestrak_group("stations", c)


def test_unchanged_group_keeps_its_objects(monkeypatch):
    groups = {"a": [ISS], "b": [TDRS]}
    monkeypatch.setattr(ingest.settings, "celestrak_groups", ["a", "b"])

    def fake_fetch(group, client):
        rows = groups[group]
        return None if rows is None else parse_omm_csv(HEADER + "\n" + "\n".join(rows) + "\n")

    monkeypatch.setattr(ingest, "fetch_celestrak_group", fake_fetch)

    def current():
        with get_conn() as conn:
            return sorted(r[0] for r in conn.execute("SELECT norad_id FROM tle_current"))

    assert ingest.ingest_catalog()["pruned"] is True
    assert current() == [19548, 25544]

    # b unchanged: its object must survive even though this run did not see it
    groups.update(a=[ISS, SOYUZ], b=None)
    out = ingest.ingest_catalog()
    assert out["groups"]["b"] == "unchanged" and out["pruned"] is False
    assert out["six_digit"] == 1
    assert current() == [19548, 25544, 100057]

    # every group fresh again: objects no group returns are pruned
    groups.update(a=[ISS], b=[])
    ingest.ingest_catalog()
    assert current() == [25544]


def test_watchlist_asset_outside_every_group_is_fetched_by_number(monkeypatch):
    """TERRA left CelesTrak's 'active' group and silently stopped being screened."""
    from app.core.db import tx

    with tx() as conn:
        conn.execute("INSERT INTO watchlist (norad_id, label, added_at) VALUES (19548, 'TDRS 3', 'x')")
    monkeypatch.setattr(ingest.settings, "celestrak_groups", ["a"])
    monkeypatch.setattr(ingest, "fetch_celestrak_group",
                        lambda g, c: parse_omm_csv(HEADER + "\n" + ISS + "\n"))
    asked = []

    def by_number(norad, client):
        asked.append(norad)
        return parse_omm_csv(HEADER + "\n" + TDRS + "\n")

    monkeypatch.setattr(ingest, "fetch_celestrak_object", by_number)
    out = ingest.ingest_catalog()
    assert asked == [19548]
    assert out["groups"]["watchlist"] == 1 and out["pruned"] is True
    with get_conn() as conn:
        assert sorted(r[0] for r in conn.execute("SELECT norad_id FROM tle_current")) == [19548, 25544]

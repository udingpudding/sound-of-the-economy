"""Parsing OECD SDMX-JSON into a country-month unemployment panel."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import pytest

from pipeline.archive.sources import oecd

FIXTURE = Path(__file__).parent / "fixtures" / "oecd_unemployment.json"


@pytest.fixture
def payload() -> dict:
    return json.loads(FIXTURE.read_text())


def test_reads_a_rate_for_each_country_month(payload: dict) -> None:
    frame = oecd.parse_unemployment(payload)
    assert frame.height == 8  # 2 countries x 4 months
    got = {(r["market"], r["date"]): r["unemployment_rate"] for r in frame.iter_rows(named=True)}
    assert got[("US", dt.date(2024, 1, 1))] == pytest.approx(3.7)
    assert ("GB", dt.date(2024, 2, 1)) in got


def test_country_codes_become_the_panel_s_market_codes(payload: dict) -> None:
    """The charts are keyed on ISO 3166-1 alpha-2 ("US"), OECD publishes alpha-3 ("USA").
    Joining these two without converting silently produces an empty panel."""
    assert set(oecd.parse_unemployment(payload)["market"]) == {"US", "GB"}


def test_a_month_becomes_its_first_day(payload: dict) -> None:
    """SDMX writes a month as "2024-01". A date column that is really a month needs a
    convention, and the first of the month is the one every join downstream assumes."""
    dates = sorted(set(oecd.parse_unemployment(payload)["date"]))
    assert dates[0] == dt.date(2024, 1, 1)
    assert all(d.day == 1 for d in dates)


def test_dimensions_are_found_by_name_not_position() -> None:
    """OECD has reordered dimensions across API versions. Reading REF_AREA from index 0
    would keep parsing happily and attribute every rate to the wrong country."""
    payload = {
        "data": {
            "structures": [
                {
                    "dimensions": {
                        "observation": [
                            {"id": "TIME_PERIOD", "values": [{"id": "2024-01"}]},
                            {"id": "REF_AREA", "values": [{"id": "USA"}]},
                        ]
                    }
                }
            ],
            "dataSets": [{"observations": {"0:0": [4.2, None]}}],
        }
    }
    frame = oecd.parse_unemployment(payload)
    assert frame["market"].to_list() == ["US"]
    assert frame["unemployment_rate"].to_list() == [pytest.approx(4.2)]


def test_a_missing_observation_is_dropped_not_zeroed() -> None:
    """A null unemployment rate is "not published", and a zero would be a claim of full
    employment. The distinction matters for a panel that will be regressed on."""
    payload = {
        "data": {
            "structures": [
                {
                    "dimensions": {
                        "observation": [
                            {"id": "REF_AREA", "values": [{"id": "USA"}]},
                            {"id": "TIME_PERIOD", "values": [{"id": "2024-01"}, {"id": "2024-02"}]},
                        ]
                    }
                }
            ],
            "dataSets": [{"observations": {"0:0": [None, None], "0:1": [4.2, None]}}],
        }
    }
    frame = oecd.parse_unemployment(payload)
    assert frame.height == 1
    assert frame["date"].to_list() == [dt.date(2024, 2, 1)]


def test_a_country_outside_the_panel_is_kept_with_its_alpha3() -> None:
    """Unmapped is not the same as invalid. Dropping silently would make a country vanish
    from the panel with no record of why."""
    payload = {
        "data": {
            "structures": [
                {
                    "dimensions": {
                        "observation": [
                            {"id": "REF_AREA", "values": [{"id": "ZZZ"}]},
                            {"id": "TIME_PERIOD", "values": [{"id": "2024-01"}]},
                        ]
                    }
                }
            ],
            "dataSets": [{"observations": {"0:0": [1.0, None]}}],
        }
    }
    assert oecd.parse_unemployment(payload)["market"].to_list() == ["ZZZ"]

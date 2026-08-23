"""Oxford COVID stringency, as a daily per-country treatment with staggered timing."""

from __future__ import annotations

import datetime as dt

import polars as pl

from pipeline.archive.sources import oxcgrt

HEADER = "CountryName,CountryCode,RegionName,RegionCode,Jurisdiction,Date,StringencyIndex_Average"
ROWS = [
    "United States,USA,,,NAT_TOTAL,20200315,42.59",
    "United States,USA,,,NAT_TOTAL,20200316,55.56",
    # A subnational row for the same country-day. OxCGRT ships these in the wider files, and
    # keeping them would give one country several different stringencies on one date.
    "United States,USA,Texas,US_TX,STATE_TOTAL,20200315,38.10",
    "Aruba,ABW,,,NAT_TOTAL,20200315,11.11",
    # Blank rather than zero: the index was not published that day.
    "United States,USA,,,NAT_TOTAL,20200317,",
]


def payload() -> str:
    return "\n".join([HEADER, *ROWS])


def test_a_national_row_becomes_a_market_observation() -> None:
    frame = oxcgrt.parse_stringency(payload())
    row = frame.filter(pl.col("date") == dt.date(2020, 3, 16)).to_dicts()[0]
    assert row["market"] == "US"
    assert row["stringency"] == 55.56


def test_subnational_rows_are_dropped() -> None:
    """One country-day must yield one stringency. A state total alongside a national one
    would put two different treatments on the same observation."""
    frame = oxcgrt.parse_stringency(payload())
    same_day = frame.filter((pl.col("market") == "US") & (pl.col("date") == dt.date(2020, 3, 15)))
    assert same_day.height == 1
    assert same_day["stringency"][0] == 42.59


def test_a_country_with_no_chart_market_is_dropped() -> None:
    """Aruba has an OxCGRT entry and no chart. A treatment we cannot attach to an outcome is
    weight, not data."""
    assert "ABW" not in set(oxcgrt.parse_stringency(payload())["market"])
    assert "AW" not in set(oxcgrt.parse_stringency(payload())["market"])


def test_a_blank_index_is_absent_rather_than_zero() -> None:
    """Zero stringency means no restrictions in force, which is a strong claim. A day the
    index was not published must not make it."""
    frame = oxcgrt.parse_stringency(payload())
    assert frame.filter(pl.col("date") == dt.date(2020, 3, 17)).height == 0


def test_every_chart_market_that_oxcgrt_covers_can_be_mapped() -> None:
    """The alpha-3 map has to reach past the OECD list, or the countries this study most
    wants -- Argentina, Ukraine, Russia -- silently carry no treatment."""
    for alpha3 in ("ARG", "UKR", "RUS", "TWN", "HKG", "VNM"):
        assert alpha3 in oxcgrt.ALPHA3_TO_ALPHA2

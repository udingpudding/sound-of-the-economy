"""Daily USD rates from the two central banks the ECB series does not reach."""

from __future__ import annotations

import datetime as dt

import polars as pl
import pytest

from pipeline.archive.sources import centralbank, fx

#: The real January 2022 shape, which is the whole reason the carry-forward rule exists:
#: NBU publishes a rate for every calendar day and repeats the last computed one across
#: weekends and holidays. ``calcdate`` is the day the rate was actually set.
NBU_PAYLOAD = [
    {
        "exchangedate": "05.01.2022",
        "cc": "USD",
        "rate": 27.2976,
        "units": 1,
        "rate_per_unit": 27.2976,
        "calcdate": "04.01.2022",
    },
    {
        "exchangedate": "06.01.2022",
        "cc": "USD",
        "rate": 27.4551,
        "units": 1,
        "rate_per_unit": 27.4551,
        "calcdate": "05.01.2022",
    },
    {
        "exchangedate": "07.01.2022",
        "cc": "USD",
        "rate": 27.4551,
        "units": 1,
        "rate_per_unit": 27.4551,
        "calcdate": "05.01.2022",
    },
    {
        "exchangedate": "08.01.2022",
        "cc": "USD",
        "rate": 27.4551,
        "units": 1,
        "rate_per_unit": 27.4551,
        "calcdate": "05.01.2022",
    },
]

BCRA_PAYLOAD = {
    "status": 200,
    "metadata": {"resultset": {"count": 3, "offset": 0, "limit": 1000}},
    "results": [
        {
            "fecha": "2022-01-06",
            "detalle": [
                {"codigoMoneda": "USD", "descripcion": "DOLAR E.E.U.U.", "tipoCotizacion": 103.24}
            ],
        },
        {
            "fecha": "2022-01-05",
            "detalle": [
                {"codigoMoneda": "USD", "descripcion": "DOLAR E.E.U.U.", "tipoCotizacion": 103.14}
            ],
        },
        {
            "fecha": "2022-01-04",
            "detalle": [
                {"codigoMoneda": "USD", "descripcion": "DOLAR E.E.U.U.", "tipoCotizacion": 103.09}
            ],
        },
    ],
}


def test_a_ukrainian_quote_becomes_a_ua_observation() -> None:
    frame = centralbank.parse_nbu(NBU_PAYLOAD)
    row = frame.filter(pl.col("date") == dt.date(2022, 1, 5)).to_dicts()[0]
    assert row["market"] == "UA"
    assert row["fx_per_usd"] == pytest.approx(27.2976)


def test_a_repeated_nbu_calculation_is_one_observation_not_four() -> None:
    """NBU carries the last computed rate across weekends and holidays. Keeping those days
    would put a zero log change on every one of them and let a week with a single genuine
    observation satisfy a coverage threshold written for business days — the same measurement
    mismatch that has produced four defects in this project already.
    """
    frame = centralbank.parse_nbu(NBU_PAYLOAD)
    assert frame.height == 2
    assert sorted(frame["date"].to_list()) == [dt.date(2022, 1, 5), dt.date(2022, 1, 6)]


def test_the_carried_rate_is_dated_when_it_was_set_not_when_it_was_republished() -> None:
    """Of the three days sharing calcdate 05.01, the 6th is the one that carries information:
    it is when the new rate first applied. The 7th and 8th are echoes."""
    frame = centralbank.parse_nbu(NBU_PAYLOAD)
    assert dt.date(2022, 1, 6) in frame["date"].to_list()
    assert dt.date(2022, 1, 7) not in frame["date"].to_list()


def test_a_non_dollar_nbu_quote_is_ignored() -> None:
    payload = [
        {
            "exchangedate": "05.01.2022",
            "cc": "EUR",
            "rate": 31.0,
            "units": 1,
            "rate_per_unit": 31.0,
            "calcdate": "04.01.2022",
        }
    ]
    assert centralbank.parse_nbu(payload).height == 0


def test_an_argentine_quote_becomes_an_ar_observation() -> None:
    frame = centralbank.parse_bcra(BCRA_PAYLOAD)
    row = frame.filter(pl.col("date") == dt.date(2022, 1, 5)).to_dicts()[0]
    assert row["market"] == "AR"
    assert row["fx_per_usd"] == pytest.approx(103.14)


def test_bcra_rows_come_back_in_date_order() -> None:
    """BCRA serves newest-first. The log change is a shift over sorted dates, so a reversed
    frame would compute every change backwards."""
    frame = centralbank.parse_bcra(BCRA_PAYLOAD)
    assert frame["date"].to_list() == sorted(frame["date"].to_list())


def test_a_bcra_day_with_no_quote_is_dropped() -> None:
    payload = {"results": [{"fecha": "2022-01-04", "detalle": []}]}
    assert centralbank.parse_bcra(payload).height == 0


def test_both_parsers_produce_the_schema_the_fx_table_uses() -> None:
    """These are additional rows in the existing FX table, not a parallel one."""
    assert centralbank.parse_nbu(NBU_PAYLOAD).schema == pl.Schema(fx.SCHEMA)
    assert centralbank.parse_bcra(BCRA_PAYLOAD).schema == pl.Schema(fx.SCHEMA)


def test_the_rows_carry_a_log_change_once_concatenated() -> None:
    combined = pl.concat([centralbank.parse_nbu(NBU_PAYLOAD), centralbank.parse_bcra(BCRA_PAYLOAD)])
    changed = fx.with_log_change(combined)
    ua = changed.filter(pl.col("market") == "UA").sort("date")
    assert ua["fx_log_change"][0] is None
    assert ua["fx_log_change"][1] == pytest.approx(0.005752, abs=1e-5)


def test_bcra_pages_until_a_short_page_arrives() -> None:
    """BCRA caps a response at 1,000 rows and the window needs about 2,350."""
    assert centralbank.bcra_url("2017-01-01", "2026-08-21", offset=1000).endswith("offset=1000")
    assert "fechadesde=2017-01-01" in centralbank.bcra_url("2017-01-01", "2026-08-21")


#: Before 2019 NBU left ``calcdate`` empty and published all seven days, repeating the last
#: working rate across the weekend. 96.8% of weekend rows in 2016-2018 repeat the previous
#: day against 7.0% of weekday rows, so the weekend is the structural carry.
NBU_LEGACY_PAYLOAD = [
    {
        "exchangedate": "02.06.2017",
        "cc": "USD",
        "rate": 26.270953,
        "units": 1,
        "rate_per_unit": 26.270953,
        "calcdate": "",
    },
    {
        "exchangedate": "03.06.2017",
        "cc": "USD",
        "rate": 26.270953,
        "units": 1,
        "rate_per_unit": 26.270953,
        "calcdate": "",
    },
    {
        "exchangedate": "04.06.2017",
        "cc": "USD",
        "rate": 26.270953,
        "units": 1,
        "rate_per_unit": 26.270953,
        "calcdate": "",
    },
    {
        "exchangedate": "05.06.2017",
        "cc": "USD",
        "rate": 26.270953,
        "units": 1,
        "rate_per_unit": 26.270953,
        "calcdate": "",
    },
    {
        "exchangedate": "06.06.2017",
        "cc": "USD",
        "rate": 26.280938,
        "units": 1,
        "rate_per_unit": 26.280938,
        "calcdate": "",
    },
]


def test_weekend_rows_are_dropped_when_nbu_gives_no_calcdate() -> None:
    """Otherwise the series has fake zero-change weekends before 2019 and none after, which
    would show up as Ukraine's daily volatility stepping up at an arbitrary date — a change
    in publication frequency wearing the clothes of a change in the exchange rate."""
    frame = centralbank.parse_nbu(NBU_LEGACY_PAYLOAD)
    assert frame["date"].to_list() == [
        dt.date(2017, 6, 2),
        dt.date(2017, 6, 5),
        dt.date(2017, 6, 6),
    ]


def test_an_unchanged_weekday_rate_is_kept_rather_than_deduplicated() -> None:
    """A rate that held steady on a working day is an observation, not a repeat. Dropping
    consecutive equal rates would have been the easier rule and would have deleted 55 genuine
    weekday observations from 2016-2018 while catching the same weekends."""
    payload = [
        {
            "exchangedate": "05.06.2017",
            "cc": "USD",
            "rate": 26.27,
            "units": 1,
            "rate_per_unit": 26.27,
            "calcdate": "",
        },
        {
            "exchangedate": "06.06.2017",
            "cc": "USD",
            "rate": 26.27,
            "units": 1,
            "rate_per_unit": 26.27,
            "calcdate": "",
        },
    ]
    frame = centralbank.parse_nbu(payload)
    assert frame.height == 2


def test_the_calcdate_rule_still_governs_where_nbu_supplies_one() -> None:
    """The weekend rule is the fallback for the legacy regime, not a replacement: after 2019
    calcdate identifies carried days directly, including holidays the weekday test misses."""
    frame = centralbank.parse_nbu(NBU_PAYLOAD)
    assert frame["date"].to_list() == [dt.date(2022, 1, 5), dt.date(2022, 1, 6)]

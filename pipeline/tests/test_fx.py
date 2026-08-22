"""Daily FX against USD, as a per-market macro covariate."""

from __future__ import annotations

import datetime as dt

import polars as pl
import pytest

from pipeline.archive.sources import fx

PAYLOAD = {
    "base": "USD",
    "rates": {
        "2024-01-02": {"TRY": 29.5, "BRL": 4.90, "JPY": 141.0},
        "2024-01-03": {"TRY": 29.8, "BRL": 4.95, "JPY": 143.0},
    },
}


def test_each_currency_becomes_its_market() -> None:
    frame = fx.parse_rates(PAYLOAD)
    got = {(r["market"], r["date"]): r["fx_per_usd"] for r in frame.iter_rows(named=True)}
    assert got[("TR", dt.date(2024, 1, 2))] == pytest.approx(29.5)
    assert got[("BR", dt.date(2024, 1, 3))] == pytest.approx(4.95)


def test_a_currency_with_no_market_in_the_panel_is_dropped() -> None:
    """The panel is keyed on markets, not currencies. A rate we cannot attach to a chart is
    not data, it is weight."""
    payload = {"base": "USD", "rates": {"2024-01-02": {"XYZ": 1.0, "TRY": 29.5}}}
    assert set(fx.parse_rates(payload)["market"]) == {"TR"}


def test_the_euro_is_not_mapped_to_a_single_market() -> None:
    """EUR covers twenty-odd chart markets at once, so attributing it to one would be wrong
    and attributing it to all would make a shared currency look like twenty observations."""
    payload = {"base": "USD", "rates": {"2024-01-02": {"EUR": 0.91}}}
    assert fx.parse_rates(payload).height == 0


def test_log_change_is_computed_per_market_in_date_order() -> None:
    """The covariate is the daily change, not the level: a peso is not comparable to a lira,
    but a 3% daily depreciation is comparable to a 3% daily depreciation."""
    frame = fx.with_log_change(fx.parse_rates(PAYLOAD))
    turkey = frame.filter(pl.col("market") == "TR").sort("date")
    assert turkey["fx_log_change"][0] is None
    assert turkey["fx_log_change"][1] == pytest.approx(0.010118, abs=1e-5)


def test_a_market_s_first_day_has_no_change_rather_than_a_zero() -> None:
    """Zero would assert the currency held steady on a day we have nothing to compare to."""
    frame = fx.with_log_change(fx.parse_rates(PAYLOAD))
    firsts = frame.sort("date").group_by("market").first()
    assert firsts["fx_log_change"].null_count() == firsts.height

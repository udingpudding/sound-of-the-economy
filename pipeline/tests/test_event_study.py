"""Event-time construction: turning a staggered treatment into leads and lags."""

from __future__ import annotations

import datetime as dt

import polars as pl

from pipeline.analysis import event

MONDAY = dt.date(2020, 3, 2)


def weeks(market: str, n: int) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "market": [market] * n,
            "week": [MONDAY + dt.timedelta(weeks=i) for i in range(n)],
            "hhi": [0.02 + 0.001 * i for i in range(n)],
        }
    )


def test_event_time_is_zero_in_the_week_the_country_is_treated() -> None:
    frame = weeks("US", 6)
    onsets = {"US": MONDAY + dt.timedelta(weeks=2)}
    got = event.add_event_time(frame, onsets)
    assert got.sort("week")["event_week"].to_list() == [-2, -1, 0, 1, 2, 3]


def test_countries_treated_at_different_times_get_their_own_clocks() -> None:
    """The whole design: a week that is k=0 for one country is k=-3 for another, which is
    what lets the date fixed effects absorb anything global."""
    frame = pl.concat([weeks("US", 6), weeks("JP", 6)])
    onsets = {"US": MONDAY + dt.timedelta(weeks=1), "JP": MONDAY + dt.timedelta(weeks=4)}
    got = event.add_event_time(frame, onsets)
    us = got.filter((pl.col("market") == "US") & (pl.col("week") == MONDAY))["event_week"][0]
    jp = got.filter((pl.col("market") == "JP") & (pl.col("week") == MONDAY))["event_week"][0]
    assert us == -1
    assert jp == -4


def test_a_market_with_no_onset_is_dropped_rather_than_treated_as_never_treated() -> None:
    """A country OxCGRT does not cover is missing data, not a control that never locked down.
    Silently treating it as never-treated would put it in the comparison group and bias every
    coefficient toward zero."""
    frame = pl.concat([weeks("US", 4), weeks("XX", 4)])
    got = event.add_event_time(frame, {"US": MONDAY})
    assert set(got["market"]) == {"US"}


def test_weeks_outside_the_window_are_dropped() -> None:
    frame = weeks("US", 40)
    got = event.add_event_time(frame, {"US": MONDAY + dt.timedelta(weeks=20)}, lead=2, lag=3)
    assert got["event_week"].min() == -2
    assert got["event_week"].max() == 3


def test_the_reference_week_is_excluded_from_the_dummies() -> None:
    """k=-1 is the omitted category. Including every lead and lag alongside the fixed effects
    would be collinear, and the estimator would silently drop whichever one it met last."""
    frame = weeks("US", 8)
    got = event.add_event_time(frame, {"US": MONDAY + dt.timedelta(weeks=3)}, lead=2, lag=3)
    columns = event.dummy_columns(got)
    assert "k_m1" not in columns
    assert "k_0" in columns


def test_onsets_are_the_first_crossing_not_the_maximum() -> None:
    """Lockdowns tightened for months. Dating the event to peak stringency would put k=0 well
    after the behaviour it is supposed to explain."""
    stringency = pl.DataFrame(
        {
            "market": ["US"] * 4,
            "date": [
                dt.date(2020, 3, 1),
                dt.date(2020, 3, 10),
                dt.date(2020, 4, 1),
                dt.date(2020, 5, 1),
            ],
            "stringency": [5.0, 60.0, 80.0, 95.0],
        }
    )
    got = event.onsets(stringency, threshold=50.0)
    assert got["US"] == dt.date(2020, 3, 10)


def test_a_country_that_never_crosses_the_threshold_has_no_onset() -> None:
    stringency = pl.DataFrame(
        {
            "market": ["SE"] * 3,
            "date": [dt.date(2020, 3, i) for i in (1, 2, 3)],
            "stringency": [5.0, 9.0, 12.0],
        }
    )
    assert event.onsets(stringency, threshold=50.0) == {}


def test_two_periods_are_normalised_not_one() -> None:
    """With every market eventually treated and no never-treated group, event week is exactly
    calendar week minus onset. A linear trend in event time is therefore indistinguishable
    from a calendar trend plus a market constant, and both are already absorbed -- so the
    dummies carry one more dependency than the single omitted reference removes. Measured on
    the real panel the rank deficit is exactly 1 at every window size, which is the signature
    of that dependency rather than of anything about this data.
    """
    frame = weeks("US", 12)
    got = event.with_dummies(
        event.add_event_time(frame, {"US": MONDAY + dt.timedelta(weeks=6)}, lead=3, lag=4)
    )
    columns = event.dummy_columns(got, lead=3)
    assert "k_m1" not in columns
    assert "k_m3" not in columns
    assert "k_0" in columns
    assert "k_m2" in columns


def test_the_normalised_periods_are_both_before_onset() -> None:
    """Normalising a post-onset period would define away part of the effect being measured."""
    for k in event.references(lead=8):
        assert k < 0

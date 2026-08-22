"""Assembling the country-week analysis frame from components and macro series."""

from __future__ import annotations

import datetime as dt

import polars as pl
import pytest

from pipeline.analysis import panel


def components(rows: list[tuple[str, str, float, float]]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "market": [r[0] for r in rows],
            "date": [dt.date.fromisoformat(r[1]) for r in rows],
            "hhi": [r[2] for r in rows],
            "catalog_share": [r[3] for r in rows],
        }
    )


def test_a_week_is_labelled_by_its_monday() -> None:
    """Every join downstream assumes one convention. 2024-01-03 is a Wednesday."""
    frame = panel.to_weekly(components([("US", "2024-01-03", 0.02, 0.1)]))
    assert frame["week"][0] == dt.date(2024, 1, 1)


def test_days_within_a_week_are_averaged_not_summed() -> None:
    """HHI is a share; adding seven of them would leave the scale meaningless."""
    frame = panel.to_weekly(
        components([("US", "2024-01-01", 0.02, 0.1), ("US", "2024-01-02", 0.04, 0.3)])
    )
    assert frame["hhi"][0] == pytest.approx(0.03)
    assert frame["catalog_share"][0] == pytest.approx(0.2)


def test_markets_are_kept_separate() -> None:
    frame = panel.to_weekly(
        components([("US", "2024-01-01", 0.02, 0.1), ("GB", "2024-01-01", 0.05, 0.4)])
    )
    assert dict(zip(frame["market"], frame["hhi"], strict=True)) == {
        "US": pytest.approx(0.02),
        "GB": pytest.approx(0.05),
    }


def test_a_month_of_unemployment_reaches_every_week_it_covers() -> None:
    """Monthly against weekly needs a rule, and this is it: a week takes the rate of the
    month its Monday falls in."""
    weekly = pl.DataFrame(
        {"market": ["US", "US"], "week": [dt.date(2024, 1, 1), dt.date(2024, 2, 5)]}
    )
    macro = pl.DataFrame(
        {
            "market": ["US", "US"],
            "date": [dt.date(2024, 1, 1), dt.date(2024, 2, 1)],
            "unemployment_rate": [3.7, 3.9],
        }
    )
    got = panel.attach_unemployment(weekly, macro).sort("week")
    assert got["unemployment_rate"].to_list() == [pytest.approx(3.7), pytest.approx(3.9)]


def test_a_week_never_takes_a_rate_from_a_later_month() -> None:
    """The leakage gate in docs/methodology.md. A covariate published after the week it
    describes cannot be used to explain that week."""
    weekly = pl.DataFrame({"market": ["US"], "week": [dt.date(2024, 1, 1)]})
    macro = pl.DataFrame(
        {"market": ["US"], "date": [dt.date(2024, 6, 1)], "unemployment_rate": [9.9]}
    )
    assert panel.attach_unemployment(weekly, macro)["unemployment_rate"][0] is None


def test_the_weekly_fx_move_is_the_sum_of_its_daily_moves() -> None:
    """Log changes add. Averaging them would report a daily rate as if it were a weekly one."""
    weekly = pl.DataFrame({"market": ["TR"], "week": [dt.date(2024, 1, 1)]})
    rates = pl.DataFrame(
        {
            "market": ["TR", "TR", "TR"],
            "date": [dt.date(2024, 1, 2), dt.date(2024, 1, 3), dt.date(2024, 1, 4)],
            "fx_log_change": [0.01, 0.02, None],
        }
    )
    got = panel.attach_fx(weekly, rates, minimum_days=2)
    assert got["fx_log_change"][0] == pytest.approx(0.03)


def test_markets_with_too_little_history_are_dropped() -> None:
    """A market observed for a handful of weeks contributes noise to a fixed-effects panel
    and a country dummy that fits it exactly."""
    weeks = [dt.date(2024, 1, 1) + dt.timedelta(weeks=i) for i in range(10)]
    frame = pl.DataFrame(
        {"market": ["US"] * 10 + ["ZZ"] * 2, "week": weeks + weeks[:2], "hhi": [0.02] * 12}
    )
    kept = panel.require_history(frame, minimum_weeks=5)
    assert set(kept["market"]) == {"US"}


def test_weeks_before_the_preregistered_window_are_dropped() -> None:
    """docs/methodology.md fixes the window at 2017-01-01 onward. A single chart day from
    the 2016-12-26 week was entering as a full observation."""
    frame = panel.apply_window(
        pl.DataFrame(
            {
                "market": ["US", "US"],
                "week": [dt.date(2016, 12, 26), dt.date(2017, 1, 2)],
                "days": [1, 7],
            }
        ),
        last_complete=dt.date(2026, 1, 1),
    )
    assert frame["week"].to_list() == [dt.date(2017, 1, 2)]


def test_a_week_that_has_not_finished_is_dropped() -> None:
    """ "The last complete week" is a real bound: a Monday-labelled week whose seven days run
    past the last observed date is a partial week wearing a full week's label."""
    frame = panel.apply_window(
        pl.DataFrame(
            {
                "market": ["US", "US"],
                "week": [dt.date(2026, 8, 10), dt.date(2026, 8, 17)],
                "days": [7, 2],
            }
        ),
        last_complete=dt.date(2026, 8, 16),
    )
    assert frame["week"].to_list() == [dt.date(2026, 8, 10)]


def test_weeks_observed_for_too_few_days_are_dropped() -> None:
    """A one-day HHI and a seven-day HHI are not the same measurement, and mixing them is
    the coverage failure this project has already met four times: a change in how much a
    market published reading as a change in what it listened to."""
    frame = panel.require_days(
        pl.DataFrame({"market": ["US", "US", "US"], "week": [1, 2, 3], "days": [7, 5, 1]}),
        minimum_days=5,
    )
    assert frame["days"].to_list() == [7, 5]


def test_a_partial_fx_week_is_null_rather_than_a_smaller_move() -> None:
    """Summing two of a week's five trading days reports a partial move as a whole one.
    Absence stays null here, as everywhere else in this pipeline."""
    weekly = pl.DataFrame({"market": ["TR"], "week": [dt.date(2024, 1, 1)]})
    rates = pl.DataFrame(
        {
            "market": ["TR", "TR"],
            "date": [dt.date(2024, 1, 2), dt.date(2024, 1, 3)],
            "fx_log_change": [0.01, 0.02],
        }
    )
    assert panel.attach_fx(weekly, rates, minimum_days=4)["fx_log_change"][0] is None

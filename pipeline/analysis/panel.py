"""Assemble the country-week frame the preregistered specification runs on.

`docs/methodology.md` fixes the shape: country-week, 2017 onward, markets with at least 104
weeks of coverage, two-way fixed effects. This module builds that frame and nothing else — it
runs no test and reports no estimate, so that the specification and the data assembly can be
reviewed separately.

Weekly rather than daily because the macro covariates are monthly, and daily chart noise buys
nothing against a monthly regressor. Every week is labelled by its Monday, because the joins
here and every chart downstream need one convention and silently mixing two would misalign a
series by up to six days without ever erroring.
"""

from __future__ import annotations

import datetime as dt

import polars as pl

#: The preregistered minimum. A market seen for a handful of weeks contributes noise and a
#: country dummy that fits it exactly.
MIN_WEEKS = 104

#: Chart days a week must carry before its average is treated as a weekly measurement. A
#: one-day HHI and a seven-day HHI are not the same quantity, and mixing them silently is
#: how a change in publishing cadence becomes a change in listening. Five allows a normal
#: gap or two without admitting weeks that are really a single day.
MIN_DAYS_PER_WEEK = 5

#: Trading days an FX week needs before its summed log change is a weekly move.
MIN_FX_DAYS_PER_WEEK = 4

#: The preregistered start of the analysis window.
WINDOW_START = dt.date(2017, 1, 1)

_MEASURES = ("hhi", "catalog_share")


def to_weekly(components: pl.DataFrame) -> pl.DataFrame:
    """Collapse daily market rows to one row per market-week.

    Averaged, never summed: these are shares, and seven added shares are not a share.
    """
    present = [column for column in _MEASURES if column in components.columns]
    return (
        components.with_columns(pl.col("date").dt.truncate("1w").alias("week"))
        .group_by("market", "week")
        .agg([pl.col(column).mean() for column in present] + [pl.len().alias("days")])
        .sort("market", "week")
    )


def attach_unemployment(weekly: pl.DataFrame, macro: pl.DataFrame) -> pl.DataFrame:
    """Give each week the rate of the month its Monday falls in.

    A left join on the truncated month, not an as-of join: an as-of join would happily carry
    a rate forward across a year of missing months, and a stale rate is indistinguishable
    from a current one once it is in the frame. A week whose month is absent gets a null,
    which the specification then drops explicitly rather than silently.
    """
    monthly = macro.with_columns(pl.col("date").dt.truncate("1mo").alias("month")).select(
        "market", "month", "unemployment_rate"
    )
    return (
        weekly.with_columns(pl.col("week").dt.truncate("1mo").alias("month"))
        .join(monthly, on=["market", "month"], how="left")
        .drop("month")
    )


def apply_window(
    weekly: pl.DataFrame, last_complete: dt.date, start: dt.date = WINDOW_START
) -> pl.DataFrame:
    """Trim to the preregistered window, and to weeks that actually finished.

    Both edges were ragged. A single chart day from the week of 2016-12-26 was entering as a
    full observation before the window opened, and the trailing weeks were partial ones
    wearing a full week's label — the current week is not a complete week until it ends.

    The window keeps weeks that BEGIN on or after the start date, rather than the week
    containing it. 2017-01-01 is a Sunday, so the week containing it is labelled 2016-12-26
    and is six-sevenths a 2016 observation. Stated here because the two readings differ by a
    week and the preregistration does not settle it.
    """
    return weekly.filter(
        (pl.col("week") >= start) & (pl.col("week") + pl.duration(days=6) <= last_complete)
    )


def require_days(weekly: pl.DataFrame, minimum_days: int = MIN_DAYS_PER_WEEK) -> pl.DataFrame:
    """Drop weeks whose average covers too few chart days."""
    if "days" not in weekly.columns:
        return weekly
    return weekly.filter(pl.col("days") >= minimum_days)


def attach_fx(
    weekly: pl.DataFrame, rates: pl.DataFrame, minimum_days: int = MIN_FX_DAYS_PER_WEEK
) -> pl.DataFrame:
    """Sum each week's daily log changes into one weekly move.

    Log changes add, so the week's move is the sum of its days. Averaging them would report a
    daily rate where the model expects a weekly one — a factor-of-five error that would look
    entirely plausible in a coefficient table.
    """
    weekly_fx = (
        rates.with_columns(pl.col("date").dt.truncate("1w").alias("week"))
        .group_by("market", "week")
        .agg(
            pl.col("fx_log_change").sum().alias("fx_log_change"),
            pl.col("fx_log_change").is_not_null().sum().alias("_fx_days"),
        )
        .with_columns(
            # Summing two of a week's five trading days would report a partial move as a
            # whole one. Absence stays null here, as everywhere else in this pipeline.
            pl.when(pl.col("_fx_days") >= minimum_days)
            .then(pl.col("fx_log_change"))
            .otherwise(None)
            .alias("fx_log_change")
        )
        .drop("_fx_days")
    )
    return weekly.join(weekly_fx, on=["market", "week"], how="left")


def require_history(frame: pl.DataFrame, minimum_weeks: int = MIN_WEEKS) -> pl.DataFrame:
    """Drop markets observed for fewer than ``minimum_weeks`` weeks."""
    counts = frame.group_by("market").agg(pl.col("week").n_unique().alias("weeks"))
    keep = counts.filter(pl.col("weeks") >= minimum_weeks)["market"].implode()
    return frame.filter(pl.col("market").is_in(keep))


def build(
    components: pl.DataFrame,
    unemployment: pl.DataFrame,
    fx_rates: pl.DataFrame,
    minimum_weeks: int = MIN_WEEKS,
) -> pl.DataFrame:
    """The full frame: weekly components, both covariates, markets with enough history."""
    weekly = to_weekly(components)
    last_complete = components["date"].max()
    weekly = apply_window(weekly, last_complete=last_complete)
    weekly = require_days(weekly)
    weekly = attach_unemployment(weekly, unemployment)
    weekly = attach_fx(weekly, fx_rates)
    return require_history(weekly, minimum_weeks).sort("market", "week")

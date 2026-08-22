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

import polars as pl

#: The preregistered minimum. A market seen for a handful of weeks contributes noise and a
#: country dummy that fits it exactly.
MIN_WEEKS = 104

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


def attach_fx(weekly: pl.DataFrame, rates: pl.DataFrame) -> pl.DataFrame:
    """Sum each week's daily log changes into one weekly move.

    Log changes add, so the week's move is the sum of its days. Averaging them would report a
    daily rate where the model expects a weekly one — a factor-of-five error that would look
    entirely plausible in a coefficient table.
    """
    weekly_fx = (
        rates.with_columns(pl.col("date").dt.truncate("1w").alias("week"))
        .group_by("market", "week")
        .agg(pl.col("fx_log_change").sum().alias("fx_log_change"))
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
    weekly = attach_unemployment(weekly, unemployment)
    weekly = attach_fx(weekly, fx_rates)
    return require_history(weekly, minimum_weeks).sort("market", "week")

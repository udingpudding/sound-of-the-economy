"""Event time: turning a staggered treatment into leads and lags around each country's onset.

``docs/methodology.md`` specifies the COVID event study as

    index[c,t] = a[c] + d[t] + sum_k b[k] * D[c,t-k] + e

with k from -8 to +12 weeks and an explicit pre-trend test on k < 0. The design's whole
strength is that countries were treated weeks apart, so a calendar week that is k=0 for one
country is k=-3 for another and the date fixed effects can absorb everything global —
including the pandemic itself — while the event-time dummies pick up what is specific to a
country's own lockdown.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import numpy as np
import polars as pl

#: Weeks before and after onset. From the preregistration, not chosen here.
LEAD = 8
LAG = 12

#: Stringency above which a country counts as treated. 50 is the midpoint of the index and
#: separates "some measures" from "a lockdown" for essentially every country in the window;
#: the onset dates it produces are robust to moving it, which `docs/event-study.md` records.
THRESHOLD = 50.0

#: The omitted category. Every event-time dummy is measured against the week before onset, so
#: one must be dropped or the dummies plus the fixed effects are collinear.
REFERENCE = -1


def references(lead: int = LEAD) -> tuple[int, int]:
    """The two normalised periods, both pre-onset.

    One is not enough. Every market in this panel is eventually treated and there is no
    never-treated group, so event week is exactly calendar week minus onset -- which makes a
    linear trend in event time indistinguishable from a calendar trend plus a market
    constant, and the fixed effects already absorb both. The dummies therefore carry one
    dependency beyond the one a single omitted reference removes, and on the real panel the
    rank deficit is exactly 1 at every window size tried, which is the signature of that
    structural fact rather than of anything about this data.

    The standard remedy is to normalise a second period, which is what this does. The cost is
    stated plainly: the event-time path is identified only up to a linear trend, so these
    coefficients measure deviation from a straight line through the two normalised weeks and
    cannot speak to a gradual drift. Both normalised periods are pre-onset, because
    normalising a post-onset week would define away part of the effect being measured.
    """
    return (REFERENCE, -lead)


@dataclass(frozen=True, slots=True)
class PreTrend:
    """The gate on the pre-period: leads should be flat if the design is credible."""

    n_leads: int
    largest_absolute: float
    largest_at: int
    mean_absolute: float
    share_of_post_mean: float


def onsets(stringency: pl.DataFrame, threshold: float = THRESHOLD) -> dict[str, dt.date]:
    """First date each market's stringency crosses the threshold.

    First crossing rather than peak. Lockdowns tightened over months, so dating the event to
    maximum stringency would place k=0 well after the behaviour it is meant to explain, and
    would also compress the staggering the design depends on — peaks cluster far more tightly
    across countries than first responses did.
    """
    crossed = stringency.filter(pl.col("stringency") >= threshold)
    if crossed.height == 0:
        return {}
    first = crossed.group_by("market").agg(pl.col("date").min().alias("onset"))
    return dict(zip(first["market"].to_list(), first["onset"].to_list(), strict=True))


def add_event_time(
    frame: pl.DataFrame,
    onset_by_market: dict[str, dt.date],
    lead: int = LEAD,
    lag: int = LAG,
) -> pl.DataFrame:
    """Attach event-week index, keeping only markets with a known onset and weeks in window.

    A market with no onset is dropped rather than kept as never-treated. Absence here means
    the tracker did not cover the country, which is missing data; calling it a control that
    never locked down would put it in the comparison group and pull every coefficient toward
    zero.
    """
    if not onset_by_market:
        return frame.head(0).with_columns(pl.lit(0, dtype=pl.Int32).alias("event_week"))
    onset_frame = pl.DataFrame(
        {
            "market": list(onset_by_market),
            "_onset": list(onset_by_market.values()),
        },
        schema={"market": pl.String, "_onset": pl.Date},
    )
    return (
        frame.join(onset_frame, on="market", how="inner")
        .with_columns(
            ((pl.col("week") - pl.col("_onset")).dt.total_days() // 7)
            .cast(pl.Int32)
            .alias("event_week")
        )
        .filter(pl.col("event_week").is_between(-lead, lag))
        .drop("_onset")
    )


def _name(k: int) -> str:
    return f"k_m{abs(k)}" if k < 0 else f"k_{k}"


def dummy_columns(frame: pl.DataFrame, lead: int = LEAD) -> list[str]:
    """Names of the event-time dummies present in the frame, both references excluded."""
    omitted = set(references(lead))
    present = sorted(set(frame["event_week"].to_list()))
    return [_name(k) for k in present if k not in omitted]


def with_dummies(frame: pl.DataFrame, lead: int = LEAD) -> pl.DataFrame:
    omitted = set(references(lead))
    present = sorted(set(frame["event_week"].to_list()))
    return frame.with_columns(
        [
            (pl.col("event_week") == k).cast(pl.Float64).alias(_name(k))
            for k in present
            if k not in omitted
        ]
    )


def pre_trend(coefficients: dict[int, float]) -> PreTrend:
    """Summarise the leads, which the preregistration requires be tested explicitly.

    Reported relative to the average post-onset effect, because a pre-trend matters in
    proportion to the effect it would be mistaken for: leads of 0.001 are reassuring beside a
    post effect of 0.05 and damning beside one of 0.002.
    """
    leads = {k: v for k, v in coefficients.items() if k < 0}
    posts = [abs(v) for k, v in coefficients.items() if k >= 0]
    if not leads:
        return PreTrend(0, 0.0, 0, 0.0, 0.0)
    worst = max(leads, key=lambda k: abs(leads[k]))
    mean_absolute = float(np.mean([abs(v) for v in leads.values()]))
    post_mean = float(np.mean(posts)) if posts else 0.0
    return PreTrend(
        n_leads=len(leads),
        largest_absolute=abs(leads[worst]),
        largest_at=worst,
        mean_absolute=mean_absolute,
        share_of_post_mean=(mean_absolute / post_mean) if post_mean else float("inf"),
    )

"""Normalising chart depth.

The sources publish different depths: 200 for the Kaggle legacy archive and kworb, 50 for
the Kaggle modern archive, 100 for Billboard. Concentration is not comparable across those —
an HHI over 200 rows is mechanically lower than one over 50, so a market that changed source
would show a concentration jump that is entirely an artefact of the source change.

Truncating everything to a common depth also absorbs a defect in the modern archive, which
blends two intra-day snapshots on some days: 2024-03-18 in the US has 54 rows for a top-50
chart, with two different songs at rank 3 and no rank 4. Ordering by rank and taking the
first N gives one coherent chart regardless.
"""

from __future__ import annotations

import datetime as dt

import polars as pl

from pipeline.transform import normalize


def chart(n: int, market: str = "US", day: int = 18) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "chart": ["spotify_daily"] * n,
            "market": [market] * n,
            "date": [dt.date(2024, 3, day)] * n,
            "rank": list(range(1, n + 1)),
            "spotify_track_id": [f"id{i:03d}" for i in range(n)],
            "streams": [1000 - i for i in range(n)],
        },
        schema_overrides={"rank": pl.Int16, "streams": pl.Int64},
    )


def test_truncates_to_the_common_depth() -> None:
    assert normalize.top_n(chart(200), n=50).height == 50


def test_keeps_the_highest_ranked_rows() -> None:
    out = normalize.top_n(chart(200), n=50)
    assert out["rank"].max() == 50
    assert out["rank"].min() == 1


def test_a_shallower_chart_is_left_alone() -> None:
    """Billboard is 100 deep and the modern archive 50. Neither should be padded."""
    assert normalize.top_n(chart(30), n=50).height == 30


def test_truncates_each_market_day_independently() -> None:
    frame = pl.concat([chart(200, "US"), chart(200, "GB"), chart(200, "US", day=19)])
    out = normalize.top_n(frame, n=50)
    assert out.height == 150
    counts = out.group_by("market", "date").len()["len"].to_list()
    assert counts == [50, 50, 50]


def test_duplicate_ranks_do_not_yield_more_than_n_rows() -> None:
    """The modern archive's blended-snapshot days. Taking 'rank <= n' would return 54 rows
    for a top-50 chart; taking the first n after ordering returns 50."""
    blended = chart(54).with_columns(
        pl.when(pl.col("rank") == 4).then(3).otherwise(pl.col("rank")).cast(pl.Int16).alias("rank")
    )
    out = normalize.top_n(blended, n=50)
    assert out.height == 50


def test_truncation_is_deterministic_under_ties() -> None:
    blended = chart(54).with_columns(
        pl.when(pl.col("rank") == 4).then(3).otherwise(pl.col("rank")).cast(pl.Int16).alias("rank")
    )
    first = normalize.top_n(blended, n=50)
    second = normalize.top_n(blended.reverse(), n=50)
    assert first["spotify_track_id"].to_list() == second["spotify_track_id"].to_list()

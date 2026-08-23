"""Separating chart rows from track attributes.

Merging sources row-by-row gathered what each knew, but it also mixed two chart *orderings*.
No priority rule fixes that, because the conflict is structural: a rank is a property of one
source's snapshot on one day, while valence is a property of the song and is the same
whoever reports it.

So the table splits. Chart rows come from a single source per market-day, keeping one
coherent ordering. Track attributes are collected once per track across every source and
joined on. Nothing then has to choose between "the rank kworb published" and "the valence
Spotify published" — they live in different tables and both are true.
"""

from __future__ import annotations

import datetime as dt

import polars as pl

from pipeline.transform import normalize


def rows() -> pl.DataFrame:
    """One market-day covered by two sources with different depth and different orderings."""

    def make(source, ranks, ids, streams, valence):
        return pl.DataFrame(
            {
                "chart": ["spotify_daily"] * len(ranks),
                "market": ["US"] * len(ranks),
                "date": [dt.date(2024, 3, 18)] * len(ranks),
                "rank": ranks,
                "spotify_track_id": ids,
                "title": [f"t{i}" for i in ids],
                "artist": ["a"] * len(ranks),
                "streams": streams,
                "valence": valence,
                "release_date": [dt.date(2020, 1, 1)] * len(ranks),
                "source": [source] * len(ranks),
            },
            schema_overrides={"streams": pl.Int64, "valence": pl.Float64, "rank": pl.Int16},
        )

    kworb = make("kworb", [1, 2, 3], ["x", "y", "z"], [300, 200, 100], [None] * 3)
    modern = make("kaggle_modern", [1, 3, 2], ["x", "y", "z"], [None] * 3, [0.1, 0.2, 0.3])
    return pl.concat([kworb, modern], how="diagonal")


def test_chart_rows_come_from_one_source_per_market_day() -> None:
    chart = normalize.select_chart_rows(rows())
    assert chart.height == 3
    assert chart["source"].unique().to_list() == ["kworb"]
    assert sorted(chart["rank"].to_list()) == [1, 2, 3]


def test_chart_rows_have_no_duplicate_ranks() -> None:
    """The failure this split exists to prevent: two different songs at rank 3 on one day."""
    chart = normalize.select_chart_rows(rows())
    assert chart["rank"].n_unique() == chart.height


def test_prefers_the_source_that_carries_streams() -> None:
    """Streams are what the ranking is. A source without them cannot define the ordering."""
    chart = normalize.select_chart_rows(rows())
    assert chart["streams"].null_count() == 0


def test_falls_back_when_no_source_has_streams() -> None:
    """The 2023-2025 window has days the Archive never captured. Those still have a chart,
    just one with no stream counts — dropping the day entirely would be worse."""
    modern_only = rows().filter(pl.col("source") == "kaggle_modern")
    chart = normalize.select_chart_rows(modern_only)
    assert chart.height == 3
    assert chart["source"].unique().to_list() == ["kaggle_modern"]


def test_track_features_are_collected_once_per_track() -> None:
    features = normalize.extract_track_features(rows())
    assert features.height == 3
    assert sorted(features["spotify_track_id"].to_list()) == ["x", "y", "z"]


def test_track_features_gather_across_sources() -> None:
    """Valence is published by one source and never by the other. The track table takes it
    from wherever it exists, with no bearing on which source defined the chart ordering."""
    features = normalize.extract_track_features(rows())
    row = features.filter(pl.col("spotify_track_id") == "x").row(0, named=True)
    assert row["valence"] == 0.1
    assert row["release_date"] == dt.date(2020, 1, 1)


def test_track_features_carry_no_chart_columns() -> None:
    """A rank or a stream count in the track table would be meaningless — which day's?"""
    features = normalize.extract_track_features(rows())
    for column in ("rank", "streams", "date", "market", "source"):
        assert column not in features.columns


def test_a_track_charting_many_times_appears_once() -> None:
    later = rows().with_columns(pl.lit(dt.date(2024, 3, 19)).cast(pl.Date).alias("date"))
    features = normalize.extract_track_features(pl.concat([rows(), later], how="diagonal"))
    assert features.height == 3

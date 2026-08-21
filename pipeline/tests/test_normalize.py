"""Unifying the two chart spines into one table.

The spines disagree about almost everything. Billboard is weekly, American, publishes a rank
and no stream count, and identifies songs by name. The streaming charts are daily, span
markets, publish stream counts, and identify songs by Spotify id. The index has to be one
definition applied to both, so they have to become one table without either being quietly
coerced into the other's shape.

The rule throughout: a column that a spine genuinely does not have is null, never zero and
never a default. Zero is a measurement.
"""

from __future__ import annotations

import datetime as dt

import polars as pl

from pipeline.transform import normalize


def billboard_rows() -> pl.DataFrame:
    from pipeline.archive.sources.billboard import SCHEMA

    return pl.DataFrame(
        {
            "chart": ["billboard_hot100"] * 2,
            "market": ["US"] * 2,
            "date": [dt.date(1975, 1, 4)] * 2,
            "rank": [1, 2],
            "title": ["Lucy In The Sky With Diamonds", "You're The First, The Last"],
            "artist": ["Elton John", "Barry White"],
            "last_week": [2, 3],
            "peak": [1, 2],
            "weeks_on": [6, 10],
            "streams": [None, None],
        },
        schema=SCHEMA,
    )


def streaming_rows() -> pl.DataFrame:
    from pipeline.archive.sources.kworb import SCHEMA

    return pl.DataFrame(
        {
            "chart": ["spotify_daily"] * 2,
            "market": ["US", "GB"],
            "date": [dt.date(2022, 2, 27)] * 2,
            "rank": [1, 1],
            "title": ["We Don't Talk About Bruno", "Heat Waves"],
            "artist": ["Carolina Gaitán - La Gaita", "Glass Animals"],
            "last_week": [None, None],
            "peak": [1, 1],
            "weeks_on": [None, None],
            "streams": [949598, 380000],
            "spotify_track_id": ["52xJxFP6TqMuO4Yt0eOkMz", "02MWAaffLxlfxAUY7c5dvx"],
            "spotify_artist_id": ["29PgYEggDV3cDP9QYTogwv", "4yvcSjfu4PC0CYQyLy4wSq"],
            "streams_7day": [7055201, 2600000],
            "streams_total": [75539137, 340824632],
        },
        schema=SCHEMA,
    )


def unified() -> pl.DataFrame:
    return normalize.unify(billboard_rows(), [streaming_rows()])


def test_both_spines_land_in_one_frame() -> None:
    frame = unified()
    assert frame.height == 4
    assert sorted(frame["chart"].unique().to_list()) == ["billboard_hot100", "spotify_daily"]


def test_billboard_rows_have_no_spotify_identifiers() -> None:
    """Billboard publishes names, not ids. The column has to exist for the shared schema and
    has to be null, because an empty string would join to nothing while looking like a value."""
    frame = unified().filter(pl.col("chart") == "billboard_hot100")
    assert frame["spotify_track_id"].null_count() == frame.height


def test_billboard_streams_stay_null_rather_than_zero() -> None:
    frame = unified().filter(pl.col("chart") == "billboard_hot100")
    assert frame["streams"].null_count() == frame.height


def test_every_row_gets_a_track_key() -> None:
    """The name-based join handle. It is what lets the Billboard spine reach the resolution
    table, and what lets the same song be recognised across both spines."""
    frame = unified()
    assert frame["track_key"].null_count() == 0
    assert frame["track_key"].n_unique() == 4


def test_the_same_song_gets_the_same_key_in_both_spines() -> None:
    """Heat Waves charted on both. If the key differed, the two spines could never be
    cross-checked and the song would resolve twice."""
    bb = billboard_rows().with_columns(
        pl.Series("title", ["Heat Waves", "Other"]),
        pl.Series("artist", ["Glass Animals", "Other"]),
    )
    frame = normalize.unify(bb, [streaming_rows()])
    heat = frame.filter(pl.col("title").str.contains("Heat Waves"))
    assert heat["track_key"].n_unique() == 1
    assert heat.height == 2


def test_markets_are_preserved_across_spines() -> None:
    assert sorted(unified()["market"].unique().to_list()) == ["GB", "US"]


def test_no_duplicate_chart_positions() -> None:
    """One market, one day, one rank, one row. A duplicate here would double-count a song in
    every stream-weighted component."""
    frame = unified()
    keys = frame.select("chart", "market", "date", "rank")
    assert keys.n_unique() == frame.height


def test_works_with_no_streaming_data() -> None:
    """Markets with nothing archived yield nothing. The long spine must still normalise."""
    frame = normalize.unify(billboard_rows(), [])
    assert frame.height == 2
    assert frame["spotify_track_id"].null_count() == 2

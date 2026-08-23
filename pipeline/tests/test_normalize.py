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


# -- Columns only one spine has ----------------------------------------------------
#
# Added after unification silently dropped release_date and Spotify's native audio features.
# _conform selects the unified schema, so any column absent from that schema is discarded
# without complaint — which quietly threw away the single most valuable thing the modern
# archive carries.


def modern_rows() -> pl.DataFrame:
    from pipeline.transform.normalize import SCHEMA

    base = {
        "chart": ["spotify_daily"],
        "market": ["US"],
        "date": [dt.date(2024, 6, 1)],
        "rank": [1],
        "title": ["Ordinary"],
        "artist": ["Alex Warren"],
        "streams": [None],
        "spotify_track_id": ["2RkZ5LkEzeHGRsmDqKwmaJ"],
        "release_date": [dt.date(2024, 9, 26)],
        "valence": [0.368],
        "tempo": [120.5],
        "energy": [0.694],
        "mode": [1],
    }
    return pl.DataFrame(base).select([pl.col(c).cast(SCHEMA[c]) for c in base if c in SCHEMA])


def test_release_date_survives_unification() -> None:
    """Component 5 asks whether a track is over 18 months old. This is the only column that
    answers it, and MusicBrainz's first-release-date is not a substitute — it returns
    2023-07-28 for Blinding Lights, dating the matched recording entity rather than the song."""
    frame = normalize.unify(billboard_rows(), [modern_rows()])
    row = frame.filter(pl.col("title") == "Ordinary")
    assert row["release_date"].item() == dt.date(2024, 9, 26)


def test_native_audio_features_survive_unification() -> None:
    frame = normalize.unify(billboard_rows(), [modern_rows()])
    row = frame.filter(pl.col("title") == "Ordinary")
    assert row["valence"].item() == 0.368
    assert row["tempo"].item() == 120.5


def test_spines_without_features_get_nulls_not_zeros() -> None:
    """A 1975 chart row has no valence. Zero is a valence — it means relentlessly bleak —
    and would drag the index's most important component toward exactly the answer the
    hypothesis predicts."""
    frame = normalize.unify(billboard_rows(), [modern_rows()])
    bb = frame.filter(pl.col("chart") == "billboard_hot100")
    assert bb["valence"].null_count() == bb.height
    assert bb["release_date"].null_count() == bb.height


# -- Overlapping sources -----------------------------------------------------------
#
# From 2023-10 the streaming panel has two sources covering the same days: the Kaggle modern
# archive (top 50, Spotify's audio features, no stream counts) and Internet Archive captures
# of kworb (top 200, stream counts, no features). Stacking them put the same track on the
# same day in the table twice — 5,717 collisions in US 2024 alone — which would double-count
# every one of them in every stream-weighted measure while leaving each copy half-blind.


def kworb_row() -> pl.DataFrame:
    from pipeline.transform.normalize import SCHEMA

    base = {
        "chart": ["spotify_daily"],
        "market": ["US"],
        "date": [dt.date(2024, 3, 18)],
        "rank": [1],
        "title": ["CARNIVAL"],
        "artist": ["¥$"],
        "streams": [2363656],
        "spotify_track_id": ["abc123abc123abc123abcd"],
    }
    return pl.DataFrame(base).select([pl.col(c).cast(SCHEMA[c]) for c in base])


def modern_row() -> pl.DataFrame:
    from pipeline.transform.normalize import SCHEMA

    base = {
        "chart": ["spotify_daily"],
        "market": ["US"],
        "date": [dt.date(2024, 3, 18)],
        "rank": [1],
        "title": ["CARNIVAL"],
        "artist": ["¥$"],
        "streams": [None],
        "spotify_track_id": ["abc123abc123abc123abcd"],
        "release_date": [dt.date(2024, 2, 9)],
        "valence": [0.311],
        "tempo": [102.0],
    }
    return pl.DataFrame(base).select([pl.col(c).cast(SCHEMA[c]) for c in base])


def test_one_row_per_track_per_market_day() -> None:
    merged = normalize.merge_sources(pl.concat([kworb_row(), modern_row()], how="diagonal"))
    assert merged.height == 1


def test_merged_row_keeps_both_halves() -> None:
    """Streams come from one source and valence from the other. The merged row must carry
    both, or the concentration component and the mood component can never be computed on
    the same observation."""
    merged = normalize.merge_sources(pl.concat([kworb_row(), modern_row()], how="diagonal"))
    row = merged.row(0, named=True)
    assert row["streams"] == 2363656
    assert row["valence"] == 0.311
    assert row["release_date"] == dt.date(2024, 2, 9)


def test_merge_is_order_independent() -> None:
    a = normalize.merge_sources(pl.concat([kworb_row(), modern_row()], how="diagonal"))
    b = normalize.merge_sources(pl.concat([modern_row(), kworb_row()], how="diagonal"))
    assert a.row(0, named=True)["streams"] == b.row(0, named=True)["streams"]
    assert a.row(0, named=True)["valence"] == b.row(0, named=True)["valence"]


def test_different_tracks_on_the_same_day_stay_separate() -> None:
    other = kworb_row().with_columns(
        pl.lit("zzz999zzz999zzz999zzzz").alias("spotify_track_id"),
        pl.lit(2).cast(pl.Int16).alias("rank"),
        pl.lit("Other Song").alias("title"),
    )
    merged = normalize.merge_sources(pl.concat([kworb_row(), other], how="diagonal"))
    assert merged.height == 2


def test_the_same_track_on_different_days_stays_separate() -> None:
    later = modern_row().with_columns(pl.lit(dt.date(2024, 3, 19)).cast(pl.Date).alias("date"))
    merged = normalize.merge_sources(pl.concat([modern_row(), later], how="diagonal"))
    assert merged.height == 2


def test_the_same_track_in_different_markets_stays_separate() -> None:
    gb = modern_row().with_columns(pl.lit("GB").alias("market"))
    merged = normalize.merge_sources(pl.concat([modern_row(), gb], how="diagonal"))
    assert merged.height == 2


def test_billboard_rows_merge_on_name_when_they_have_no_spotify_id() -> None:
    """The long spine has no ids at all. It must still deduplicate, and must never collapse
    into the streaming spine — a 1975 Hot 100 row and a 2024 Spotify row are different
    observations even if they were somehow the same song."""
    merged = normalize.merge_sources(
        pl.concat([normalize.add_track_key(billboard_rows()), kworb_row()], how="diagonal")
    )
    assert merged.height == 3


def test_two_recordings_of_one_song_on_the_same_chart_stay_separate() -> None:
    """Billboard, 1990: *Ghost* revived "Unchained Melody" and the Righteous Brothers'
    original 1965 recording and their 1990 re-recording charted simultaneously, under
    identical artist and title, at ranks 19 and 45.

    They are different recordings and different chart entries. A name-based key cannot tell
    them apart, so for a spine with no track ids the observation is the chart *position*, not
    the name. Thirteen such rows exist in the Hot 100; collapsing them would delete a real
    chart placement and misstate that week's concentration.
    """
    from pipeline.archive.sources.billboard import SCHEMA

    rows = pl.DataFrame(
        {
            "chart": ["billboard_hot100"] * 2,
            "market": ["US"] * 2,
            "date": [dt.date(1990, 10, 6)] * 2,
            "rank": [19, 45],
            "title": ["Unchained Melody"] * 2,
            "artist": ["The Righteous Brothers"] * 2,
            "last_week": [None, None],
            "peak": [19, 45],
            "weeks_on": [1, 1],
            "streams": [None, None],
        },
        schema=SCHEMA,
    )
    merged = normalize.merge_sources(normalize.add_track_key(rows))
    assert merged.height == 2
    assert sorted(merged["rank"].to_list()) == [19, 45]


def test_rank_comes_from_one_source_not_the_minimum_across_them() -> None:
    """Two sources cover the same day and order it slightly differently — different snapshot
    timing on a chart that moves hourly. Taking the minimum rank across them mixes two
    orderings and produces impossible charts: on 2024-03-18 in the US it put two different
    songs at rank 3.

    Rank must come from the same source as streams, because streams are what the ranking
    *is*. A rank borrowed from one source and a stream count from another describe a chart
    that never existed.
    """
    from pipeline.transform.normalize import SCHEMA

    def row(source: str, rank: int, streams: int | None, valence: float | None) -> pl.DataFrame:
        base = {
            "chart": ["spotify_daily"],
            "market": ["US"],
            "date": [dt.date(2024, 3, 18)],
            "rank": [rank],
            "title": ["Beautiful Things"],
            "artist": ["Benson Boone"],
            "streams": [streams],
            "spotify_track_id": ["6tNQ70jh4OwmPGpYy6R2o9"],
            "valence": [valence],
        }
        frame = pl.DataFrame(base).select([pl.col(c).cast(SCHEMA[c]) for c in base])
        return frame.with_columns(pl.lit(source).alias("source"))

    merged = normalize.merge_sources(
        pl.concat(
            [row("kaggle_modern", 3, None, 0.219), row("kworb", 4, 1645520, None)], how="diagonal"
        ),
        priority=["kworb", "kaggle_modern"],
    )
    assert merged.height == 1
    got = merged.row(0, named=True)
    assert got["rank"] == 4  # kworb's, matching its stream count
    assert got["streams"] == 1645520
    assert got["valence"] == 0.219  # still gathered from the other source

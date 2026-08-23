"""The two Kaggle chart archives.

Together they cover the years the Internet Archive cannot. ``charts.csv`` runs 2017-01-01 to
2021-12-31 across 70 regions — the window holding COVID, the best natural experiment
available to this project. ``universal_top_spotify_songs.csv`` runs from 2023-10-18 across 73
countries and carries Spotify's own audio features.

Neither requires credentials, which was worth establishing: Phase 0 recorded the 2017-2021
backfill as blocked pending a Kaggle token, and it never was. Both download unauthenticated.

The modern archive's audio features deserve a note on provenance, because they are the
canonical measure the published literature uses and Spotify withdrew the endpoint that
produces them on 2024-11-27. Tracks *first appearing* in this archive after that date carry
valence with mean 0.528, sd 0.230 and 1,003 distinct values across 7,189 tracks —
indistinguishable from the earlier cohort, and nothing like the constants or degenerate
spread a fallback would produce. The maintainer evidently retained a grandfathered quota
extension. These numbers are Spotify's, obtained through a third party, and the methodology
page should say so rather than implying we measured them.
"""

from __future__ import annotations

import datetime as dt

import polars as pl

LEGACY_SOURCE = "spotify_charts_2017_2021"
MODERN_SOURCE = "spotify_top_73"

#: Sentinel for the worldwide chart, which both archives carry and neither names with a
#: country code. Uppercase and non-ISO so it can never be mistaken for a real market.
GLOBAL = "GLOBAL"

#: The 2017-2021 archive names regions in English prose. Everything the charts are joined to
#: downstream — OECD unemployment, Eurostat confidence, FX series — is keyed by ISO 3166-1
#: alpha-2, so the mapping happens at the door rather than being discovered later as a
#: silently empty join.
REGION_TO_ISO = {
    "Andorra": "AD",
    "Argentina": "AR",
    "Australia": "AU",
    "Austria": "AT",
    "Belgium": "BE",
    "Bolivia": "BO",
    "Brazil": "BR",
    "Bulgaria": "BG",
    "Canada": "CA",
    "Chile": "CL",
    "Colombia": "CO",
    "Costa Rica": "CR",
    "Czech Republic": "CZ",
    "Denmark": "DK",
    "Dominican Republic": "DO",
    "Ecuador": "EC",
    "Egypt": "EG",
    "El Salvador": "SV",
    "Estonia": "EE",
    "Finland": "FI",
    "France": "FR",
    "Germany": "DE",
    "Global": GLOBAL,
    "Greece": "GR",
    "Guatemala": "GT",
    "Honduras": "HN",
    "Hong Kong": "HK",
    "Hungary": "HU",
    "Iceland": "IS",
    "India": "IN",
    "Indonesia": "ID",
    "Ireland": "IE",
    "Israel": "IL",
    "Italy": "IT",
    "Japan": "JP",
    "Latvia": "LV",
    "Lithuania": "LT",
    "Luxembourg": "LU",
    "Malaysia": "MY",
    "Mexico": "MX",
    "Morocco": "MA",
    "Netherlands": "NL",
    "New Zealand": "NZ",
    "Nicaragua": "NI",
    "Norway": "NO",
    "Panama": "PA",
    "Paraguay": "PY",
    "Peru": "PE",
    "Philippines": "PH",
    "Poland": "PL",
    "Portugal": "PT",
    "Romania": "RO",
    "Russia": "RU",
    "Saudi Arabia": "SA",
    "Singapore": "SG",
    "Slovakia": "SK",
    "South Africa": "ZA",
    "South Korea": "KR",
    "Spain": "ES",
    "Sweden": "SE",
    "Switzerland": "CH",
    "Taiwan": "TW",
    "Thailand": "TH",
    "Turkey": "TR",
    "Ukraine": "UA",
    "United Arab Emirates": "AE",
    "United Kingdom": "GB",
    "United States": "US",
    "Uruguay": "UY",
    "Vietnam": "VN",
}

_TRACK_URL = r"open\.spotify\.com/track/([A-Za-z0-9]{22})"


def parse_legacy(frame: pl.DataFrame) -> pl.DataFrame:
    """The 2017-2021 archive.

    Drops ``viral50``. It ranks sharing velocity rather than listening, so mixing it into a
    stream-ranked series would put rows measuring a different thing into the same index.

    Drops regions with no ISO mapping. Keeping them would leave rows that look usable and
    never match a macro series — a silent hole rather than a visible one.
    """
    return (
        frame.filter(pl.col("chart") == "top200")
        .with_columns(
            pl.col("region").replace_strict(REGION_TO_ISO, default=None).alias("market"),
            pl.col("url").str.extract(_TRACK_URL, 1).alias("spotify_track_id"),
            pl.col("date").str.to_date("%Y-%m-%d"),
            pl.col("rank").cast(pl.Int16),
            pl.col("streams").cast(pl.Int64),
            pl.lit("spotify_daily").alias("chart"),
        )
        .filter(pl.col("market").is_not_null())
        .select("chart", "market", "date", "rank", "title", "artist", "streams", "spotify_track_id")
    )


def _release_date(column: str) -> pl.Expr:
    """Spotify returns release dates at year, year-month or full precision.

    Padded to the first of the period rather than dropped. The catalog-share component asks
    whether a track is more than eighteen months old, and for a 1975 reissue that question is
    answerable from the year alone.
    """
    padded = (
        pl.when(pl.col(column).str.len_chars() == 4)
        .then(pl.col(column) + pl.lit("-01-01"))
        .when(pl.col(column).str.len_chars() == 7)
        .then(pl.col(column) + pl.lit("-01"))
        .otherwise(pl.col(column))
    )
    return padded.str.to_date("%Y-%m-%d", strict=False).alias("release_date")


def parse_modern(frame: pl.DataFrame) -> pl.DataFrame:
    """The 2023- archive, including Spotify's own audio features."""
    features = [
        c
        for c in (
            "valence",
            "tempo",
            "energy",
            "mode",
            "loudness",
            "danceability",
            "acousticness",
            "instrumentalness",
            "speechiness",
            "liveness",
        )
        if c in frame.columns
    ]
    return frame.with_columns(
        pl.when(pl.col("country").is_null() | (pl.col("country").str.strip_chars() == ""))
        .then(pl.lit(GLOBAL))
        .otherwise(pl.col("country"))
        .alias("market"),
        pl.col("snapshot_date").str.to_date("%Y-%m-%d").alias("date"),
        pl.col("daily_rank").cast(pl.Int16).alias("rank"),
        pl.col("name").alias("title"),
        pl.col("artists").alias("artist"),
        pl.col("spotify_id").alias("spotify_track_id"),
        pl.lit(None, dtype=pl.Int64).alias("streams"),
        pl.lit("spotify_daily").alias("chart"),
        _release_date("album_release_date"),
    ).select(
        "chart",
        "market",
        "date",
        "rank",
        "title",
        "artist",
        "streams",
        "spotify_track_id",
        "release_date",
        *features,
    )


def is_after_deprecation(date: dt.date) -> bool:
    """Whether a date falls after Spotify withdrew the audio-features endpoint."""
    return date >= dt.date(2024, 11, 27)

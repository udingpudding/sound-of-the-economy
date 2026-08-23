"""Loading the two Kaggle chart archives.

Together they cover what the Internet Archive cannot. `charts.csv` is 26.2M rows over
2017-01-01 to 2021-12-31 across 70 regions — the window containing COVID, which is the best
natural experiment this project has. `universal_top_spotify_songs.csv` covers 2023-10-18
onward across 73 countries and carries Spotify's own audio features.

Neither needs credentials. Both were verified to download unauthenticated.

Three shapes have to be reconciled with the rest of the pipeline: the 2017 archive names
regions in English prose ("United States") where everything else uses ISO codes, it hides the
Spotify id inside a URL, and it mixes two different charts in one file.
"""

from __future__ import annotations

import datetime as dt

import polars as pl

from pipeline.archive.sources import kaggle


def legacy_rows() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "title": ["Chantaje", "Vente Pa' Ca", "Viral Song"],
            "rank": [1, 2, 1],
            "date": ["2017-01-01", "2017-01-01", "2017-01-01"],
            "artist": ["Shakira", "Ricky Martin", "Nobody"],
            "url": [
                "https://open.spotify.com/track/6mICuAdrwEjh6Y6lroV2Kg",
                "https://open.spotify.com/track/7DM4BPaS7uofFul3ywMe46",
                "https://open.spotify.com/track/1111111111111111111111",
            ],
            "region": ["Argentina", "United States", "Argentina"],
            "chart": ["top200", "top200", "viral50"],
            "trend": ["SAME_POSITION", "MOVE_UP", "NEW_ENTRY"],
            "streams": [253019, 223988, None],
        }
    )


def test_maps_region_names_to_iso_codes() -> None:
    """Everything downstream — OECD unemployment, Eurostat confidence, FX series — is keyed
    by ISO code. Leaving 'United States' as the market would make the macro join silently
    match nothing."""
    frame = kaggle.parse_legacy(legacy_rows())
    assert sorted(frame["market"].unique().to_list()) == ["AR", "US"]


def test_extracts_the_spotify_id_from_the_url() -> None:
    frame = kaggle.parse_legacy(legacy_rows())
    top = frame.filter(pl.col("title") == "Chantaje")
    assert top["spotify_track_id"].item() == "6mICuAdrwEjh6Y6lroV2Kg"


def test_keeps_only_the_top200_chart() -> None:
    """viral50 measures something else entirely — sharing velocity, not listening. Mixing it
    into a stream-ranked series would put unrelated rows in the same index."""
    frame = kaggle.parse_legacy(legacy_rows())
    assert frame.height == 2
    assert "Viral Song" not in frame["title"].to_list()


def test_parses_dates_and_streams() -> None:
    frame = kaggle.parse_legacy(legacy_rows())
    assert frame["date"].unique().to_list() == [dt.date(2017, 1, 1)]
    assert frame.filter(pl.col("title") == "Chantaje")["streams"].item() == 253019


def test_unmapped_region_is_dropped_loudly_not_silently_kept() -> None:
    """A region name we have no ISO code for cannot join to macro data. Keeping it as-is
    would leave rows that look usable and quietly never match anything."""
    rows = legacy_rows().with_columns(
        pl.Series("region", ["Atlantis", "United States", "Atlantis"])
    )
    frame = kaggle.parse_legacy(rows)
    assert frame["market"].unique().to_list() == ["US"]


def test_global_gets_its_own_market_code() -> None:
    rows = legacy_rows().with_columns(pl.Series("region", ["Global", "Global", "Global"]))
    frame = kaggle.parse_legacy(rows)
    assert frame["market"].unique().to_list() == ["GLOBAL"]


def test_shares_the_unified_schema() -> None:
    from pipeline.transform.normalize import SCHEMA

    frame = kaggle.parse_legacy(legacy_rows())
    for column in ("chart", "market", "date", "rank", "title", "artist", "streams"):
        assert frame.schema[column] == SCHEMA[column], column


# -- The modern archive, which carries Spotify's own audio features ----------------


def modern_rows() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "spotify_id": ["2RkZ5LkEzeHGRsmDqKwmaJ", "42UBPzRMh5yyz0EDPr6fr1"],
            "name": ["Ordinary", "Manchild"],
            "artists": ["Alex Warren", "Sabrina Carpenter"],
            "daily_rank": [1, 2],
            "country": ["", "US"],
            "snapshot_date": ["2025-06-11", "2025-06-11"],
            "album_release_date": ["2024-09-26", "2025-06-05"],
            "valence": [0.368, 0.731],
            "tempo": [120.5, 98.2],
            "energy": [0.694, 0.685],
            "mode": [1, 1],
            "loudness": [-6.141, -5.087],
            "danceability": [0.5, 0.6],
        }
    )


def test_blank_country_means_the_global_chart() -> None:
    """An empty string is how this archive spells 'global'. Left alone it becomes a market
    with no name that joins to nothing."""
    frame = kaggle.parse_modern(modern_rows())
    assert sorted(frame["market"].unique().to_list()) == ["GLOBAL", "US"]


def test_carries_spotify_audio_features_through() -> None:
    frame = kaggle.parse_modern(modern_rows())
    row = frame.filter(pl.col("title") == "Ordinary")
    assert row["valence"].item() == 0.368
    assert row["tempo"].item() == 120.5


def test_keeps_album_release_date_for_the_catalog_component() -> None:
    """Component 5 is the share of chart streams from tracks over 18 months old. This column
    is the only place a release date arrives for free."""
    frame = kaggle.parse_modern(modern_rows())
    assert frame.filter(pl.col("title") == "Ordinary")["release_date"].item() == dt.date(
        2024, 9, 26
    )


def test_tolerates_a_partial_release_date() -> None:
    """Spotify returns year-only or year-month precision for older catalog."""
    rows = modern_rows().with_columns(pl.Series("album_release_date", ["1975", "1975-06"]))
    frame = kaggle.parse_modern(rows)
    assert frame["release_date"].to_list() == [dt.date(1975, 1, 1), dt.date(1975, 6, 1)]

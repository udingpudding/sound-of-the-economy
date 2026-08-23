"""The kworb streaming-chart parser.

The fixture is a real Internet Archive snapshot of the US daily chart, trimmed to its
header and four rows. It was chosen because the top row is the awkward case: an artist whose
own name contains " - ", sitting in a cell where artist and title are also joined by " - ".

One trap here is real and one turned out not to be.

Real: the page was captured on 2022-03-01 and contains the chart for **2022-02-27**. Capture
happens whenever a crawler passes, and kworb publishes with a lag. Trusting the snapshot
timestamp would shift every observation one to three days early — and in an event study
asking whether music moves *before* an economic shock, an error in that direction points
straight at the hypothesis. The date must come from the page.

Not real: the artist/title hyphen. The rendered text is ambiguous, but the markup is not —
each is its own anchor, and the href carries the Spotify id. That id is worth more than the
name: it resolves to an ISRC directly, so the streaming spine needs no fuzzy matching at all.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import polars as pl
import pytest

from pipeline.archive.sources import kworb

FIXTURE = Path(__file__).parent / "fixtures" / "kworb_us_daily.html"


def parsed() -> pl.DataFrame:
    return kworb.parse(FIXTURE.read_text(encoding="utf-8"), market="us")


def test_reads_the_chart_date_from_the_page_not_the_caller() -> None:
    assert parsed()["date"].unique().to_list() == [dt.date(2022, 2, 27)]


def test_refuses_a_page_with_no_chart_date() -> None:
    """A partial capture that lost its header must fail loudly. Silently falling back to the
    snapshot date is the exact error this parser exists to avoid."""
    with pytest.raises(kworb.ChartDateMissing):
        kworb.parse("<html><body><table></table></body></html>", market="us")


def test_keeps_an_artist_whose_name_contains_a_hyphen() -> None:
    top = parsed().filter(pl.col("rank") == 1)
    assert top["artist"].item() == "Carolina Gaitán - La Gaita"
    assert top["title"].item() == "We Don't Talk About Bruno"


def test_extracts_spotify_identifiers() -> None:
    """The whole reason to prefer this source over a rendered-text scrape."""
    top = parsed().filter(pl.col("rank") == 1)
    assert top["spotify_track_id"].item() == "52xJxFP6TqMuO4Yt0eOkMz"
    assert top["spotify_artist_id"].item() == "29PgYEggDV3cDP9QYTogwv"


def test_parses_stream_counts_as_numbers() -> None:
    """Streams arrive as '949,598'. The chart-concentration component is a stream-weighted
    measure, so a string here becomes a null there and the market silently drops out."""
    top = parsed().filter(pl.col("rank") == 1)
    assert top["streams"].item() == 949598
    assert top["streams_total"].item() == 75539137


def test_carries_market_and_chart_identity() -> None:
    frame = parsed()
    assert frame["market"].unique().to_list() == ["US"]
    assert frame["chart"].unique().to_list() == ["spotify_daily"]


def test_ranks_are_sequential_from_one() -> None:
    assert parsed()["rank"].to_list() == [1, 2, 3, 4]


def test_shares_the_schema_of_the_billboard_spine() -> None:
    """Both spines land in one table so a single index definition applies to both. The
    streaming spine adds columns; it must not rename or retype the shared ones."""
    from pipeline.archive.sources import billboard

    shared = ["chart", "market", "date", "rank", "title", "artist", "streams"]
    frame = parsed()
    for column in shared:
        assert frame.schema[column] == billboard.SCHEMA[column], column

"""Turning Internet Archive captures into one row per market-day.

Captures and chart days do not correspond one to one. A crawler may pass three times on a
Tuesday and not again until Friday, and kworb publishes with a lag, so several captures
routinely carry the same chart. Some captures are also partial — the Archive stores whatever
came back, including a page that was cut off mid-table.

So the backfill fetches captures and then reduces them to charts, preferring the most
complete capture of each chart date.
"""

from __future__ import annotations

import datetime as dt

import polars as pl

from pipeline.archive.sources import backfill


def capture(date: str, rank_count: int, timestamp: str) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "market": ["US"] * rank_count,
            "date": [dt.date.fromisoformat(date)] * rank_count,
            "rank": list(range(1, rank_count + 1)),
            "capture_timestamp": [timestamp] * rank_count,
        }
    )


def test_keeps_one_capture_per_chart_date() -> None:
    frames = [
        capture("2022-02-27", 200, "20220301164510"),
        capture("2022-02-27", 200, "20220302091326"),
    ]
    out = backfill.reduce_captures(frames)
    assert out["capture_timestamp"].unique().to_list() == ["20220301164510"]
    assert out.height == 200


def test_prefers_the_more_complete_capture() -> None:
    """A truncated page would otherwise silently become a 40-song chart, and the
    concentration component would read that market as extraordinarily top-heavy."""
    frames = [
        capture("2022-02-27", 40, "20220301164510"),
        capture("2022-02-27", 200, "20220302091326"),
    ]
    out = backfill.reduce_captures(frames)
    assert out["capture_timestamp"].unique().to_list() == ["20220302091326"]
    assert out.height == 200


def test_keeps_distinct_chart_dates_separately() -> None:
    frames = [
        capture("2022-02-27", 200, "20220301164510"),
        capture("2022-03-04", 200, "20220305010101"),
    ]
    out = backfill.reduce_captures(frames)
    assert sorted(out["date"].unique().to_list()) == [dt.date(2022, 2, 27), dt.date(2022, 3, 4)]
    assert out.height == 400


def test_separates_markets_that_share_a_chart_date() -> None:
    us = capture("2022-02-27", 200, "20220301164510")
    gb = us.with_columns(pl.lit("GB").alias("market"))
    out = backfill.reduce_captures([us, gb])
    assert sorted(out["market"].unique().to_list()) == ["GB", "US"]
    assert out.height == 400


def test_no_captures_is_an_empty_frame_not_an_error() -> None:
    """Sri Lanka has nothing archived. That market must yield nothing and move on, not
    abort a backfill covering fifteen others."""
    assert backfill.reduce_captures([]).height == 0


def test_snapshot_url_requests_the_original_bytes() -> None:
    """The `id_` suffix asks the Archive for the page as captured. Without it the Archive
    injects its own toolbar and rewrites every href, which breaks Spotify id extraction."""
    url = backfill.snapshot_url("us", "20220301164510")
    assert "20220301164510id_/" in url
    assert url.endswith("kworb.net/spotify/country/us_daily.html")


# -- CDX listing failures ----------------------------------------------------------
#
# Added after the first full run reported "us: 0 captures to fetch" and wrote an empty
# parquet over good data. The CDX API had rate-limited the second of two calls, and an
# empty body was read as "nothing archived". That is the same mistake the audit was written
# to prevent — an unreachable service answering a question it never actually answered.


def test_empty_listing_body_is_refused_not_read_as_zero() -> None:
    import pytest

    from pipeline.audit import wayback

    with pytest.raises(wayback.CdxUnavailable):
        wayback.parse_snapshot_listing("", status_code=200)


def test_non_200_listing_is_refused() -> None:
    import pytest

    from pipeline.audit import wayback

    with pytest.raises(wayback.CdxUnavailable):
        wayback.parse_snapshot_listing("[]", status_code=504)


def test_a_genuine_empty_result_is_distinguishable() -> None:
    """CDX answers a real 'nothing archived here' with a header row and no data rows. That
    is a fact (it is Sri Lanka's answer) and must be readable as an empty list, unlike a
    truncated or throttled response."""
    from pipeline.audit import wayback

    assert wayback.parse_snapshot_listing('[["timestamp"]]', status_code=200) == []


def test_reads_timestamps_from_a_listing() -> None:
    from pipeline.audit import wayback

    body = '[["timestamp"],["20220301164510"],["20220302091326"]]'
    assert wayback.parse_snapshot_listing(body, status_code=200) == [
        "20220301164510",
        "20220302091326",
    ]

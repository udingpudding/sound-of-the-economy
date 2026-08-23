"""Per-country daily Spotify charts, as republished by kworb.

kworb serves only today's page — no date parameter, no archive index — so historical
coverage comes from Internet Archive snapshots of that page. What makes this worth the
trouble is the markup: each row links the artist and the track by their **Spotify ids**,
which resolve to an ISRC directly. The streaming spine therefore needs none of the fuzzy
title matching the Billboard spine depends on.

The one thing that must not be got wrong is the date. See :class:`ChartDateMissing`.
"""

from __future__ import annotations

import datetime as dt
import re

import polars as pl
from selectolax.parser import HTMLParser

from pipeline.archive.sources.billboard import SCHEMA as BILLBOARD_SCHEMA

SOURCE = "spotify_daily"

#: "Spotify Daily Chart - United States - 2022/02/27 | Totals"
_TITLE_DATE_RE = re.compile(r"(\d{4})/(\d{2})/(\d{2})")

_SPOTIFY_ID_RE = re.compile(r"/(artist|track)/([A-Za-z0-9]{22})\.html")

#: Streaming rows carry everything the shared schema has, plus identifiers and the stream
#: detail the chart-concentration component needs.
SCHEMA = {
    **BILLBOARD_SCHEMA,
    "spotify_track_id": pl.String,
    "spotify_artist_id": pl.String,
    "streams_7day": pl.Int64,
    "streams_total": pl.Int64,
}


class ChartDateMissing(RuntimeError):
    """The page carries no chart date.

    Raised rather than defaulted, deliberately. The obvious fallback — use the snapshot
    timestamp — is wrong by one to three days, always in the same direction, and that
    direction is "music moved earlier than it did". An event study built on it would
    manufacture evidence for the hypothesis this project is trying to test.
    """


def chart_date(html: str) -> dt.date:
    """The date the chart is *for*, read from the page title."""
    tree = HTMLParser(html)
    node = tree.css_first("span.pagetitle")
    match = _TITLE_DATE_RE.search(node.text() if node else "")
    if match is None:
        raise ChartDateMissing("no chart date in page title")
    year, month, day = (int(part) for part in match.groups())
    return dt.date(year, month, day)


def _number(text: str | None) -> int | None:
    """'949,598' -> 949598. Blanks and dashes are missing, not zero."""
    if not text:
        return None
    cleaned = text.replace(",", "").replace("−", "-").strip()
    if not cleaned or cleaned in {"-", "--", "—"}:
        return None
    try:
        return int(cleaned)
    except ValueError:
        return None


def parse(html: str, *, market: str) -> pl.DataFrame:
    """One row per chart position."""
    date = chart_date(html)
    tree = HTMLParser(html)

    rows: list[dict[str, object]] = []
    for tr in tree.css("tr"):
        cells = tr.css("td")
        if len(cells) < 7:
            continue  # header, or a layout row

        rank = _number(cells[0].text(strip=True))
        if rank is None:
            continue

        links = cells[2].css("a")
        ids = {}
        for link in links:
            match = _SPOTIFY_ID_RE.search(link.attributes.get("href") or "")
            if match:
                ids[match.group(1)] = match.group(2)

        # Artist and title are separate anchors, so the " - " joining them in the rendered
        # text never has to be disambiguated from a hyphen inside an artist's own name.
        artist = links[0].text(strip=True) if len(links) > 0 else None
        title = links[1].text(strip=True) if len(links) > 1 else None

        rows.append(
            {
                "chart": SOURCE,
                "market": market.upper(),
                "date": date,
                "rank": rank,
                "title": title,
                "artist": artist,
                "last_week": None,
                "peak": _number(cells[4].text(strip=True)),
                "weeks_on": None,
                "streams": _number(cells[6].text(strip=True)),
                "spotify_track_id": ids.get("track"),
                "spotify_artist_id": ids.get("artist"),
                "streams_7day": _number(cells[8].text(strip=True)) if len(cells) > 8 else None,
                "streams_total": _number(cells[10].text(strip=True)) if len(cells) > 10 else None,
            }
        )

    build_schema = {**SCHEMA, "date": pl.String}
    frame = pl.DataFrame(
        [{**row, "date": row["date"].isoformat()} for row in rows], schema=build_schema
    )
    return frame.with_columns(pl.col("date").str.to_date("%Y-%m-%d"))

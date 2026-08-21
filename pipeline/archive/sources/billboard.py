"""The Billboard Hot 100, every week since 4 August 1958.

This is the project's long spine. It is the only chart series that reaches back far enough
to contain more than one recession — roughly ten of them — which is what makes any claim
about music *leading* the cycle testable at all. The cross-country streaming panel has far
better identification but only one macro event in it.

The source publishes the whole history as a single JSON array (``all.json``, ~44 MB) as well
as one file per week. We take the array: 3,551 individual requests to fetch what one request
already provides would be an unkind way to treat a free mirror.

What this module does not do: it does not clean artist strings. "Perez Prado And His
Orchestra", "Ricky Nelson" and "Drake Featuring 21 Savage" all need very different treatment
before they can be matched to a MusicBrainz recording, and that treatment is a resolution
concern with its own cache and its own failure modes. Parsing keeps the source's own words.
"""

from __future__ import annotations

import json

import polars as pl

SOURCE = "billboard_hot100"
MARKET = "US"

ALL_URL = "https://raw.githubusercontent.com/mhollingshead/billboard-hot-100/main/all.json"
DATES_URL = (
    "https://raw.githubusercontent.com/mhollingshead/billboard-hot-100/main/valid_dates.json"
)

#: The shared shape both chart spines normalise into. ``streams`` is nullable because
#: Billboard publishes a rank and never a stream count, while the streaming panel publishes
#: both — see :func:`parse_all` for why that column is null rather than zero here.
SCHEMA = {
    "chart": pl.String,
    "market": pl.String,
    "date": pl.Date,
    "rank": pl.Int16,
    "title": pl.String,
    "artist": pl.String,
    "last_week": pl.Int16,
    "peak": pl.Int16,
    "weeks_on": pl.Int16,
    "streams": pl.Int64,
}


def parse_all(content: bytes) -> pl.DataFrame:
    """Turn ``all.json`` into one row per chart entry.

    Two decisions worth stating, because both are places where a plausible shortcut would
    quietly corrupt the analysis:

    ``last_week`` stays null on a debut. The source uses null to mean "did not chart last
    week", and filling it with 0 would invent a song that was at position zero — which
    ranks *better* than number one under every comparison the analysis later makes.

    ``streams`` is null, not 0. Billboard has never published stream counts. A zero would
    make the United States look like a market where nobody listened to anything, and the
    chart-concentration component of the index is a stream-weighted measure that would
    happily divide by it.
    """
    weeks = json.loads(content)

    rows = [
        {
            "chart": SOURCE,
            "market": MARKET,
            "date": week["date"],
            "rank": entry["this_week"],
            "title": entry["song"],
            "artist": entry["artist"],
            "last_week": entry["last_week"],
            "peak": entry["peak_position"],
            "weeks_on": entry["weeks_on_chart"],
            "streams": None,
        }
        for week in weeks
        for entry in week["data"]
    ]

    # Dates arrive as ISO strings, so the frame is built with a string date column and cast
    # afterwards. Declaring pl.Date up front and handing polars a string is a silent
    # mismatch in some versions and a hard error in others.
    build_schema = {**SCHEMA, "date": pl.String}
    frame = pl.DataFrame(rows, schema=build_schema)
    return frame.with_columns(pl.col("date").str.to_date("%Y-%m-%d"))


def parse_dates(content: bytes) -> list[str]:
    """Every chart date the source knows about, from ``valid_dates.json``.

    Used by the audit to check the archive is complete rather than merely large: the Hot 100
    has skipped weeks (most famously the Christmas gaps of the early 1960s), so "3,551 dates"
    is a fact to verify against the publisher, not to infer from a date range.
    """
    return list(json.loads(content))

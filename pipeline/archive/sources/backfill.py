"""Reconstructing per-country streaming charts from Internet Archive captures.

kworb serves only today's page, so the years between the Kaggle backfill and this project
exist only as whatever the Archive happened to capture. The Phase 0 audit measured that:
140-760 captured days per market since 2021 — a weekly series for about ten markets, not a
daily one anywhere, and nothing at all for Sri Lanka.

This module turns captures into charts. The two are not the same thing, and the difference
is where the errors live: several captures often carry one chart, and some captures are
partial.
"""

from __future__ import annotations

import logging

import polars as pl

log = logging.getLogger(__name__)

WAYBACK = "https://web.archive.org/web"
KWORB = "kworb.net/spotify/country/{market}_daily.html"


def snapshot_url(market: str, timestamp: str) -> str:
    """URL for one capture, as originally served.

    The ``id_`` modifier is not optional. Without it the Archive returns the page wrapped in
    its own toolbar with every href rewritten to point back into the Archive, which destroys
    the ``/track/<id>.html`` pattern the Spotify identifiers are extracted from.
    """
    return f"{WAYBACK}/{timestamp}id_/https://{KWORB.format(market=market)}"


def reduce_captures(frames: list[pl.DataFrame]) -> pl.DataFrame:
    """Collapse many captures into one chart per market-day.

    Where several captures carry the same chart, the most complete one wins — a truncated
    page would otherwise become a short chart, and the concentration component would read
    that market as far more top-heavy than it was. Ties go to the earliest capture, so the
    result does not depend on the order captures happened to be fetched in.
    """
    if not frames:
        return pl.DataFrame(
            schema={
                "market": pl.String,
                "date": pl.Date,
                "rank": pl.Int64,
                "capture_timestamp": pl.String,
            }
        )

    combined = pl.concat(frames, how="vertical_relaxed")

    best = (
        combined.group_by("market", "date", "capture_timestamp")
        .agg(pl.len().alias("rows"))
        .sort(
            ["market", "date", "rows", "capture_timestamp"], descending=[False, False, True, False]
        )
        .group_by("market", "date", maintain_order=True)
        .first()
        .select("market", "date", "capture_timestamp")
    )

    return combined.join(best, on=["market", "date", "capture_timestamp"], how="inner").sort(
        "market", "date", "rank"
    )

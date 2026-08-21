"""One chart table, two very different sources.

Billboard is weekly, American, rank-only, and identifies songs by name. The streaming charts
are daily, multi-market, carry stream counts, and identify songs by Spotify id. The Greyscale
Index is one definition applied to both, so they have to share a table — without either being
coerced into the other's shape.

The governing rule is that absence stays absent. Billboard has never published a stream
count; that column is null for its rows, not zero, because zero is a measurement and would
make the United States look like a market where nobody listened to anything. The same goes
for Spotify ids on a 1975 chart and for weeks-on-chart in a daily series.
"""

from __future__ import annotations

import polars as pl

from pipeline.archive.sources.kworb import SCHEMA as WIDE_SCHEMA
from pipeline.resolve.crawl import track_key

#: The unified shape: the streaming schema, which is a superset, plus the name-based join
#: handle both spines share.
SCHEMA = {**WIDE_SCHEMA, "track_key": pl.String}


def _conform(frame: pl.DataFrame) -> pl.DataFrame:
    """Add whatever the unified schema has and this frame lacks, as nulls of the right type."""
    missing = [
        pl.lit(None, dtype=dtype).alias(column)
        for column, dtype in SCHEMA.items()
        if column not in frame.columns
    ]
    return frame.with_columns(missing).select(list(SCHEMA))


def add_track_key(frame: pl.DataFrame | pl.LazyFrame) -> pl.DataFrame | pl.LazyFrame:
    """Attach the normalised name-based identity used to join to the resolution table.

    Derived from artist and title rather than from a Spotify id on purpose: it is the only
    handle the Billboard spine has, and computing it for both spines is what lets the same
    song be recognised across them. Heat Waves charting in 1975 and in 2022 is the same key,
    which is the intent.

    Computed on distinct pairs and joined back, not per row. The normalisation is Python —
    a regex cascade that cannot be expressed as a single polars expression — and the unified
    table is 23M rows against roughly 150k distinct songs. Running the UDF per row would be
    two orders of magnitude of wasted work on a table where most songs appear on hundreds of
    chart days across dozens of markets.
    """
    lazy = isinstance(frame, pl.LazyFrame)
    pairs = (frame.lazy() if not lazy else frame).select("artist", "title").unique().collect()
    keyed = pairs.with_columns(
        pl.struct("artist", "title")
        .map_elements(lambda s: track_key(s["artist"], s["title"]), return_dtype=pl.String)
        .alias("track_key")
    )
    return frame.join(keyed.lazy() if lazy else keyed, on=["artist", "title"], how="left")


def unify(long_spine: pl.DataFrame, wide_spines: list[pl.DataFrame]) -> pl.DataFrame:
    """Combine the Billboard spine and any number of market frames into one table."""
    frames = [
        _conform(add_track_key(frame)) for frame in [long_spine, *wide_spines] if frame.height
    ]
    if not frames:
        return pl.DataFrame(schema=SCHEMA)
    return pl.concat(frames, how="vertical").sort("chart", "market", "date", "rank")


def unify_lazy(frames: list[pl.LazyFrame]) -> pl.LazyFrame:
    """Streaming form of :func:`unify`, for the full 23M-row table.

    Not sorted. Sorting 23M rows materialises the whole thing, which is the one operation
    this path exists to avoid; consumers that need order can sort the slice they care about.
    """
    if not frames:
        return pl.DataFrame(schema=SCHEMA).lazy()
    return pl.concat([_conform(add_track_key(f)) for f in frames], how="vertical")


def attach_identity(
    charts: pl.DataFrame,
    musicbrainz: pl.DataFrame | None = None,
    deezer: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Left-join resolved identifiers onto chart rows by track key.

    Left, always. A track that has not been resolved yet — and after an eleven-hour crawl
    there will still be some — keeps its chart row with a null identifier. Dropping it would
    silently shrink the denominator of every rate the index reports, and it would shrink it
    hardest in exactly the decades where resolution is worst.
    """
    out = charts
    if musicbrainz is not None and musicbrainz.height:
        out = out.join(
            musicbrainz.select("track_key", "mbid").unique(subset="track_key"),
            on="track_key",
            how="left",
        )
    if deezer is not None and deezer.height:
        out = out.join(
            deezer.select("track_key", "isrc", "has_preview").unique(subset="track_key"),
            on="track_key",
            how="left",
        )
    return out

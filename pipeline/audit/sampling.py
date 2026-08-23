"""Drawing the audit sample.

Network probing is the expensive part of the coverage audit — MusicBrainz allows one request
per second, so a thousand tracks is a twenty-minute run before Deezer, LRCLIB and
AcousticBrainz are even consulted. The sampler's job is to make that spend answer as much as
possible: stratified so every decade gets a verdict, deduplicated so no request is wasted,
weighted so both the catalog and chart-presence coverage figures fall out of one pass, and
seeded so the published number can be reproduced.
"""

from __future__ import annotations

import polars as pl


def stratify_by_decade(
    chart: pl.DataFrame,
    *,
    per_decade: int,
    seed: int,
) -> pl.DataFrame:
    """Draw up to ``per_decade`` distinct tracks from each decade of a chart frame.

    Args:
        chart: Chart entries with at least ``date``, ``title`` and ``artist``.
        per_decade: Cap per decade. Thin decades yield everything they have rather than
            erroring — the Hot 100 begins in August 1958 and the current decade is partial.
        seed: Fixes the draw so the audit is reproducible.

    Returns:
        One row per distinct ``(artist, title)``, carrying ``decade`` and ``chart_weeks``.
    """
    tracks = (
        chart.group_by("artist", "title")
        .agg(
            pl.len().alias("chart_weeks"),
            pl.col("date").min().alias("first_charted"),
        )
        # A song straddling a decade boundary belongs to the decade it entered in. Deriving
        # the decade after the group-by rather than before is what keeps it one row instead
        # of two.
        .with_columns((pl.col("first_charted").dt.year() // 10 * 10).alias("decade"))
    )

    # The draw is a seeded hash of the track identity rather than a shuffle. `group_by`
    # emits rows in nondeterministic order, so shuffling its output — even with a fixed
    # seed — produces a different sample on every run. Hashing the key instead makes the
    # ordering a pure function of (artist, title, seed), which is what "reproducible"
    # has to mean for a number we publish.
    return (
        tracks.with_columns(
            pl.concat_str(pl.col("artist"), pl.lit("\x1f"), pl.col("title"))
            .hash(seed=seed)
            .alias("_draw")
        )
        .sort("_draw")
        .group_by("decade", maintain_order=True)
        .head(per_decade)
        .drop("_draw")
        .sort("decade", "first_charted", "artist", "title")
    )

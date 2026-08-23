"""Index components 5 and 6, computed from chart metadata alone.

Neither needs audio, lyrics, or any external service. That is why they are built first: they
survive every deprecation and coverage gap in the feature stack, so if the rest of Phase 2
disappointed entirely these two would still constitute a result.

Both are computed per market-day on a chart already truncated to a common depth — see
``normalize.top_n`` for why depth normalisation is a correctness requirement rather than
tidiness.
"""

from __future__ import annotations

import polars as pl

#: Where "new release" ends and "catalog" begins. Eighteen months is the convention the
#: recorded-music industry uses to separate frontline from catalog, so the cut is borrowed
#: rather than chosen — one fewer parameter to be accused of having tuned.
CATALOG_THRESHOLD_DAYS = 548

_GRAIN = ["chart", "market", "date"]


def add_first_charted(
    chart: pl.DataFrame | pl.LazyFrame,
) -> pl.DataFrame | pl.LazyFrame:
    """Estimate each track's release date, falling back to its first chart appearance.

    Three sources, in order: the archive's own ``release_date``, a ``crawled_release_date``
    resolved from Deezer, then the chart-derived fallback below.

    Published dates arrive only with the 2023-2025 archive. For 2017-2021 the only dated
    tracks were the ones still charting years later — enduring hits — and a catalog share
    computed on that subsample tracked its own coverage rather than any behaviour. The
    fallback was built for that gap and is far worse than it looks: measured against 2.04M
    rows that carry a published date, it calls 96.9% of catalog rows new, because a catalog
    track re-entering the charts is precisely a track whose first panel appearance is recent.
    It is anti-correlated with what it estimates, not merely noisy. See
    ``docs/components.md``; the crawled source exists to retire it.

    A track's first appearance is a serviceable stand-in: anything entering the panel after
    it opened charts within days of release. The exception is a track already charting on the
    panel's first day, whose real release is before the window and unknowable from charts
    alone. Those are marked censored and excluded, never dated to the panel edge — that would
    date a 1975 record to 2017 and score the most catalog-ish song on the chart as brand new.

    The left edge is per market, because markets enter the panel at different times: one the
    Internet Archive only starts covering in 2022 has its own opening day, and using a single
    global edge would mark its entire back catalog as uncensored and date all of it to 2022.
    """
    columns = chart.collect_schema().names() if isinstance(chart, pl.LazyFrame) else chart.columns
    for column in ("release_date", "crawled_release_date"):
        if column not in columns:
            chart = chart.with_columns(pl.lit(None, dtype=pl.Date).alias(column))

    with_first = chart.with_columns(
        pl.col("date").min().over("spotify_track_id", "market").alias("first_charted"),
        pl.col("date").min().over("market").alias("_market_opens"),
    ).with_columns(
        (pl.col("first_charted") <= pl.col("_market_opens")).alias("first_charted_censored")
    )

    return with_first.with_columns(
        pl.when(pl.col("release_date").is_not_null())
        .then(pl.col("release_date"))
        .when(pl.col("crawled_release_date").is_not_null())
        .then(pl.col("crawled_release_date"))
        .when(~pl.col("first_charted_censored"))
        .then(pl.col("first_charted"))
        .otherwise(None)
        .alias("release_estimate"),
        pl.when(pl.col("release_date").is_not_null())
        .then(pl.lit("published"))
        .when(pl.col("crawled_release_date").is_not_null())
        .then(pl.lit("crawled"))
        .when(~pl.col("first_charted_censored"))
        .then(pl.lit("first_charted"))
        .otherwise(pl.lit("censored"))
        .alias("release_source"),
        # A chart-derived date cannot make a track eighteen months old until the panel is
        # eighteen months deep, so catalog share climbs from zero for that whole stretch no
        # matter what anyone played. A published date carries no such dependence.
        (
            pl.col("release_date").is_not_null()
            | pl.col("crawled_release_date").is_not_null()
            | ((pl.col("date") - pl.col("_market_opens")).dt.total_days() >= CATALOG_THRESHOLD_DAYS)
        ).alias("catalog_reliable"),
    ).drop("_market_opens")


def concentration(chart: pl.DataFrame | pl.LazyFrame) -> pl.DataFrame | pl.LazyFrame:
    """Component 6: how unevenly listening is spread across the chart.

    A Herfindahl-Hirschman index of stream shares. It ranges from ``1/n`` when every track is
    played equally to 1 when one track takes everything, and it is scale-invariant — doubling
    every stream count leaves it unchanged. That last property is load-bearing: Spotify's
    total streams grew monotonically across the entire study window, so any measure that
    moved with market size would be measuring Spotify's growth and calling it culture.

    Days with no stream counts produce no row rather than a zero. Zero HHI would read as
    perfectly even listening, which is the opposite of "we do not know".
    """
    with_streams = chart.filter(pl.col("streams").is_not_null() & (pl.col("streams") > 0))
    return (
        with_streams.group_by(_GRAIN)
        .agg(
            ((pl.col("streams") / pl.col("streams").sum()) ** 2).sum().alias("hhi"),
            pl.len().alias("hhi_depth"),
            pl.col("streams").sum().alias("total_streams"),
        )
        .sort(_GRAIN)
    )


def catalog_share(chart: pl.DataFrame | pl.LazyFrame) -> pl.DataFrame | pl.LazyFrame:
    """Component 5: the share of a chart's listening going to tracks over eighteen months old.

    Weighted by streams where they exist, because one old song taking ninety per cent of
    plays is a market listening to old music even if only one track in four is old. Where
    streams are missing — the Kaggle modern archive publishes release dates and no stream
    counts — every track is weighted equally and ``catalog_weighting`` records that, so the
    two regimes are never silently compared as though they were the same measurement.

    Tracks with no release date are excluded from both numerator and denominator rather than
    assumed new. Release dates are missing for most of the panel, and the gap is not random:
    it follows which source covered a market-day. Treating unknown as new would make coverage
    changes look like listening changes, and coverage changes cluster in time exactly the way
    a finding would.
    """
    columns = chart.collect_schema().names() if isinstance(chart, pl.LazyFrame) else chart.columns
    date_column = "release_estimate" if "release_estimate" in columns else "release_date"

    dated = chart.filter(pl.col(date_column).is_not_null())

    age = (pl.col("date") - pl.col(date_column)).dt.total_days()
    is_catalog = (age >= CATALOG_THRESHOLD_DAYS).cast(pl.Float64)
    weight = pl.when(pl.col("streams").is_not_null()).then(pl.col("streams")).otherwise(1.0)

    per_day = dated.group_by(_GRAIN).agg(
        ((is_catalog * weight).sum() / weight.sum()).alias("catalog_share"),
        pl.col("streams").is_not_null().any().alias("_has_streams"),
        pl.len().alias("catalog_n"),
        (
            pl.col("catalog_reliable").all()
            if "catalog_reliable" in columns
            # Without add_first_charted every date is a published one, which carries no
            # dependence on panel depth and is therefore reliable on its own terms.
            else pl.lit(True)
        ).alias("catalog_reliable"),
    )

    # Coverage is the share of the *original* chart carrying a release date. Published beside
    # the figure because a catalog share computed on 5% of a chart is not the same claim as
    # one computed on 95%, and the reader cannot tell them apart otherwise.
    coverage = chart.group_by(_GRAIN).agg(
        pl.col(date_column).is_not_null().mean().alias("catalog_coverage")
    )

    return (
        per_day.join(coverage, on=_GRAIN, how="left")
        .with_columns(
            pl.when(pl.col("_has_streams"))
            .then(pl.lit("streams"))
            .otherwise(pl.lit("equal"))
            .alias("catalog_weighting")
        )
        .drop("_has_streams")
        .sort(_GRAIN)
    )


def components(chart: pl.DataFrame | pl.LazyFrame) -> pl.DataFrame | pl.LazyFrame:
    """Both metadata components on one frame, joined per market-day."""
    return concentration(chart).join(catalog_share(chart), on=_GRAIN, how="full", coalesce=True)

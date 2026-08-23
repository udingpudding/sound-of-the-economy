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

#: Audio features as Spotify measured them, carried by the 2023-2025 Kaggle archive and by
#: nothing else. They survive Spotify's withdrawal of the endpoint on 2024-11-27 — see
#: docs/data-availability.md for the cohort test establishing they are real — and they are
#: the canonical measure the published literature is built on.
#:
#: Null everywhere else, and that has to stay null. Zero is a valence: it means relentlessly
#: bleak. Filling a 1975 chart row with zero would drag the index's central component toward
#: precisely the answer the hypothesis predicts, which is the most expensive possible place
#: to be wrong.
NATIVE_FEATURES = {
    "valence": pl.Float64,
    "tempo": pl.Float64,
    "energy": pl.Float64,
    "danceability": pl.Float64,
    "loudness": pl.Float64,
    "mode": pl.Int64,
    "acousticness": pl.Float64,
    "instrumentalness": pl.Float64,
    "speechiness": pl.Float64,
    "liveness": pl.Float64,
}

#: The unified shape: the streaming schema, which is a superset, plus the name-based join
#: handle both spines share, plus the release date and native features only one source has.
SCHEMA = {
    **WIDE_SCHEMA,
    "track_key": pl.String,
    "release_date": pl.Date,
    "source": pl.String,
    **NATIVE_FEATURES,
}

#: Which source wins when two describe the same observation. Stream-carrying sources come
#: first so that rank and streams are never taken from different snapshots of a chart that
#: moves hourly. Order among them is by authority: Spotify's own published archive, then a
#: republisher, then the top-50 archive that carries no streams at all.
SOURCE_PRIORITY = ["kaggle_legacy", "kworb", "kaggle_modern", "billboard"]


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


#: Identity of one observation. Everything else about a row is an attribute of it.
_GRAIN = ["chart", "market", "date", "_track"]


def merge_sources(
    frame: pl.DataFrame | pl.LazyFrame,
    priority: list[str] | None = None,
) -> pl.DataFrame | pl.LazyFrame:
    """Collapse rows describing the same track on the same market-day into one.

    From 2023-10 two sources cover the same days and each is half-blind: the Kaggle modern
    archive has Spotify's audio features and no stream counts, the Internet Archive captures
    of kworb have stream counts and no features. Left stacked, the same track appears twice —
    double-counted in every stream-weighted measure, and with neither copy carrying enough to
    compute the index on.

    Identity is the Spotify id where a source publishes one and the normalised name
    otherwise, so the long spine still deduplicates without ever colliding into the streaming
    spine: ``chart`` is part of the grain, and the two spines never share a value for it.

    Fields are coalesced by taking the first non-null in ``priority`` order. Where two sources
    genuinely disagree — both publish a rank, and their snapshots were taken hours apart on a
    chart that moves — the higher-priority source wins outright rather than being blended.
    Taking the minimum rank instead mixes two orderings and produces charts that never
    existed: on 2024-03-18 in the US it put two different songs at rank 3.

    Priority puts stream-carrying sources first, so rank and streams always come from the
    same observation. Streams are what the ranking *is*; a rank from one source beside a
    stream count from another describes no real chart.
    """
    columns = frame.collect_schema().names() if isinstance(frame, pl.LazyFrame) else frame.columns

    # Identity comes from whichever handles the frame actually carries. Preferring the
    # Spotify id matters: two sources can spell an artist differently ("¥$" vs "Kanye West,
    # Ty Dolla $ign") while agreeing exactly on the id, and merging on the name would leave
    # them as two rows.
    handles: list[pl.Expr] = []
    if "spotify_track_id" in columns:
        handles.append(pl.col("spotify_track_id"))
    if "track_key" in columns:
        # Rank is part of the fallback identity because a name cannot always tell two
        # recordings apart. Billboard 1990 carried the Righteous Brothers' 1965 "Unchained
        # Melody" and their 1990 re-recording on the same chart under identical credits;
        # without rank in the key those two placements collapse into one.
        handles.append(pl.col("track_key") + pl.lit("#") + pl.col("rank").cast(pl.String))
    if not handles:
        raise ValueError("frame carries no track identity column to merge on")
    keyed = frame.with_columns(pl.coalesce(handles).alias("_track"))

    if priority and "source" in columns:
        ordering = pl.col("source").replace_strict(
            {name: index for index, name in enumerate(priority)},
            default=len(priority),
            return_dtype=pl.Int32,
        )
        keyed = keyed.with_columns(ordering.alias("_priority")).sort("_priority")

    aggregations = [
        pl.col(name).drop_nulls().first().alias(name) for name in columns if name not in _GRAIN
    ]
    merged = keyed.group_by(_GRAIN, maintain_order=bool(priority)).agg(aggregations)
    return merged.drop("_track").select(columns)


def unify(long_spine: pl.DataFrame, wide_spines: list[pl.DataFrame]) -> pl.DataFrame:
    """Combine the Billboard spine and any number of market frames into one table."""
    frames = [
        _conform(add_track_key(frame)) for frame in [long_spine, *wide_spines] if frame.height
    ]
    if not frames:
        return pl.DataFrame(schema=SCHEMA)
    combined = pl.concat(frames, how="vertical")
    return merge_sources(combined).sort("chart", "market", "date", "rank")


def unify_lazy(frames: list[pl.LazyFrame]) -> pl.LazyFrame:
    """Streaming form of :func:`unify`, for the full 23M-row table.

    Not sorted. Sorting 23M rows materialises the whole thing, which is the one operation
    this path exists to avoid; consumers that need order can sort the slice they care about.
    """
    if not frames:
        return pl.DataFrame(schema=SCHEMA).lazy()
    # Deliberately not merged. The star split does that job better: chart rows come from
    # one source per market-day via select_chart_rows, track attributes are gathered once
    # per track via extract_track_features. Merging row-by-row first would mix two chart
    # orderings before either of those got a chance to keep them apart.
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


# -- The star split ----------------------------------------------------------------
#
# Merging sources row-by-row gathers what each knows, but it also mixes two chart orderings,
# and no priority rule fixes that because the conflict is structural. A rank belongs to one
# source's snapshot on one day. A valence belongs to the song and is the same whoever reports
# it. Modelling both as properties of a chart row forces a choice that should never arise.

#: Attributes of a song, true regardless of which chart it appeared on or when.
TRACK_ATTRIBUTES = ["release_date", *NATIVE_FEATURES]

#: Identity columns carried into the track table so it can be joined back.
TRACK_IDENTITY = ["spotify_track_id", "track_key", "title", "artist", "isrc", "mbid"]


def select_chart_rows(
    frame: pl.DataFrame | pl.LazyFrame,
    priority: list[str] | None = None,
) -> pl.DataFrame | pl.LazyFrame:
    """Keep one source's rows per market-day, so each day has one coherent ordering.

    Preference goes to a source that publishes stream counts, because streams are what the
    ranking *is* — a source without them cannot define the order. Where no source on a given
    day has streams the deepest one wins, which keeps days the Internet Archive never
    captured rather than discarding them.
    """
    priority = priority or SOURCE_PRIORITY
    rank_of = {name: index for index, name in enumerate(priority)}

    scored = frame.with_columns(
        pl.col("streams")
        .is_not_null()
        .any()
        .over("chart", "market", "date", "source")
        .alias("_has_streams"),
        pl.len().over("chart", "market", "date", "source").alias("_depth"),
        pl.col("source")
        .replace_strict(rank_of, default=len(priority), return_dtype=pl.Int32)
        .alias("_priority"),
    )
    best = (
        scored.group_by("chart", "market", "date", "source")
        .agg(pl.first("_has_streams"), pl.first("_depth"), pl.first("_priority"))
        .sort(["_has_streams", "_depth", "_priority"], descending=[True, True, False])
        .group_by("chart", "market", "date", maintain_order=True)
        .first()
        .select("chart", "market", "date", "source")
    )
    return frame.join(best, on=["chart", "market", "date", "source"], how="inner")


def extract_track_features(
    frame: pl.DataFrame | pl.LazyFrame,
) -> pl.DataFrame | pl.LazyFrame:
    """One row per track, gathering attributes from whichever source published them.

    Deliberately carries no chart column. A rank or stream count here would be meaningless —
    which day's? Those live in the chart table, where they belong.
    """
    columns = frame.collect_schema().names() if isinstance(frame, pl.LazyFrame) else frame.columns
    identity = [name for name in TRACK_IDENTITY if name in columns]
    attributes = [name for name in TRACK_ATTRIBUTES if name in columns]

    handles = []
    if "spotify_track_id" in columns:
        handles.append(pl.col("spotify_track_id"))
    if "track_key" in columns:
        handles.append(pl.col("track_key"))
    if not handles:
        raise ValueError("frame carries no track identity column")

    keyed = frame.with_columns(pl.coalesce(handles).alias("_track"))
    return (
        keyed.group_by("_track")
        .agg([pl.col(name).drop_nulls().first().alias(name) for name in identity + attributes])
        .drop("_track")
    )


#: Common chart depth. The sources publish 200 (Kaggle legacy, kworb), 50 (Kaggle modern)
#: and 100 (Billboard); 50 is the deepest cut every source can supply.
#:
#: Fixing it is not tidiness. Concentration over 200 rows is mechanically lower than over 50,
#: so a market whose source changed would show a concentration jump that is purely an
#: artefact of the change — and source changes cluster in time, which is exactly how a
#: spurious "the music got more homogeneous in 2023" finding gets manufactured.
COMMON_DEPTH = 50


def top_n(
    frame: pl.DataFrame | pl.LazyFrame,
    n: int = COMMON_DEPTH,
) -> pl.DataFrame | pl.LazyFrame:
    """Truncate every market-day to its top ``n`` rows by rank.

    Ordered-and-take rather than ``rank <= n``, because ranks are not always unique: the
    Kaggle modern archive blends two intra-day snapshots on some days, putting two songs at
    rank 3 and none at rank 4. A filter would return 54 rows for a top-50 chart; taking the
    first 50 of an ordering returns a chart.

    Ties break on track identity so two runs over the same day agree.
    """
    columns = frame.collect_schema().names() if isinstance(frame, pl.LazyFrame) else frame.columns
    tiebreak = "spotify_track_id" if "spotify_track_id" in columns else "track_key"
    return (
        frame.sort(["chart", "market", "date", "rank", tiebreak])
        .group_by(["chart", "market", "date"], maintain_order=True)
        .head(n)
    )

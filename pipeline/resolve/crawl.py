"""Planning and resuming the identity crawl.

See ``pipeline/tests/test_crawl.py`` for why ordering by chart presence matters as much as
resumability: it is what makes a partial crawl a usable crawl.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import polars as pl

from pipeline.resolve import names


def track_key(artist: str | None, title: str | None) -> str | None:
    """Stable identity for one song, tolerant of spelling noise between chart sources.

    Built from the normalised forms so that the same record arriving from Billboard and from
    a streaming chart with different capitalisation is not paid for twice. Uses the full
    artist credit rather than the lead act, because "Drake" and "Drake Featuring 21 Savage"
    are different songs even though they resolve through the same lead.
    """
    left = names.normalize_for_match(artist)
    right = names.normalize_for_match(title)
    if not left or not right:
        # Unidentifiable. Null rather than a key of empty strings, which would collide every
        # such row in the archive into a single "song" holding all of their chart weight.
        return None
    return f"{left}\x1f{right}"


def distinct_tracks(chart: pl.DataFrame) -> pl.DataFrame:
    """One row per distinct track, carrying how many chart rows it accounts for."""
    return (
        chart.group_by("artist", "title")
        .agg(pl.len().alias("chart_weeks"))
        .with_columns(
            pl.struct("artist", "title")
            .map_elements(lambda s: track_key(s["artist"], s["title"]), return_dtype=pl.String)
            .alias("track_key")
        )
    )


def pending(chart: pl.DataFrame, *, already_done: set[str]) -> pl.DataFrame:
    """Tracks still to resolve, most-charted first.

    Ties are broken on artist then title so that two runs over the same input visit tracks
    in the same order — otherwise "resume" and "restart" would disagree about progress.
    """
    return (
        distinct_tracks(chart)
        .filter(~pl.col("track_key").is_in(list(already_done)))
        .sort(["chart_weeks", "artist", "title"], descending=[True, False, False])
    )


@dataclass(frozen=True, slots=True)
class Progress:
    tracks_done: int
    tracks_total: int
    weeks_done: int
    weeks_total: int

    @property
    def track_fraction(self) -> float:
        return self.tracks_done / self.tracks_total if self.tracks_total else 0.0

    @property
    def week_fraction(self) -> float:
        """The number that actually matters: the share of chart rows the index will be able
        to use. It runs well ahead of the track count, because the crawl takes the
        most-charted songs first."""
        return self.weeks_done / self.weeks_total if self.weeks_total else 0.0


def progress(chart: pl.DataFrame, *, already_done: set[str]) -> Progress:
    tracks = distinct_tracks(chart)
    done = tracks.filter(pl.col("track_key").is_in(list(already_done)))
    return Progress(
        tracks_done=done.height,
        tracks_total=tracks.height,
        weeks_done=int(done["chart_weeks"].sum()),
        weeks_total=int(tracks["chart_weeks"].sum()),
    )


# -- Execution ---------------------------------------------------------------------

SERVICES = ("musicbrainz", "deezer")

#: Rows buffered before writing a checkpoint. Small enough that a crash costs minutes, not
#: hours; large enough that an eleven-hour run is not dominated by parquet writes.
CHECKPOINT_EVERY = 100


def checkpoint_path(service: str, root: Path) -> Path:
    return Path(root) / f"resolution_{service}.parquet"


def load_done(path: Path) -> set[str]:
    """Track keys already resolved, from a previous run's checkpoint."""
    path = Path(path)
    if not path.exists():
        return set()
    return set(pl.read_parquet(path)["track_key"].to_list())


def _resolve_musicbrainz(client, artist: str, title: str) -> dict:
    from pipeline.audit import probes

    candidates = probes.mb_candidates(
        client.musicbrainz_search(artist, title), artist=artist, title=title
    )
    return {"mbid": candidates[0] if candidates else None, "mb_candidates": len(candidates)}


def _resolve_deezer(client, artist: str, title: str) -> dict:
    from pipeline.audit import probes

    hit = probes.deezer_pick(client.deezer_search(artist, title), artist=artist, title=title)
    return {
        "isrc": hit.isrc if hit else None,
        "has_preview": bool(hit and hit.preview_url),
    }


RESOLVERS = {"musicbrainz": _resolve_musicbrainz, "deezer": _resolve_deezer}

_SCHEMAS = {
    "musicbrainz": {
        "track_key": pl.String,
        "artist": pl.String,
        "title": pl.String,
        "chart_weeks": pl.UInt32,
        "mbid": pl.String,
        "mb_candidates": pl.Int64,
        "error": pl.String,
    },
    "deezer": {
        "track_key": pl.String,
        "artist": pl.String,
        "title": pl.String,
        "chart_weeks": pl.UInt32,
        "isrc": pl.String,
        "has_preview": pl.Boolean,
        "error": pl.String,
    },
}


def run(
    chart: pl.DataFrame,
    client,
    *,
    service: str,
    path: Path,
    limit: int | None = None,
    log=None,
) -> pl.DataFrame:
    """Resolve pending tracks against one service, checkpointing as it goes.

    Failures are recorded per track and never abort the run. At eleven hours, an exception
    that ends the process is far more expensive than a null in one row.
    """
    path = Path(path)
    done = load_done(path)
    todo = pending(chart, already_done=done)
    if limit is not None:
        todo = todo.head(limit)

    resolve = RESOLVERS[service]
    schema = _SCHEMAS[service]
    buffered: list[dict] = []

    def flush() -> None:
        if not buffered:
            return
        frame = pl.DataFrame(buffered, schema=schema)
        if path.exists():
            frame = pl.concat([pl.read_parquet(path), frame], how="vertical")
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.write_parquet(path)
        buffered.clear()

    for index, row in enumerate(todo.iter_rows(named=True), start=1):
        record = {
            "track_key": row["track_key"],
            "artist": row["artist"],
            "title": row["title"],
            "chart_weeks": row["chart_weeks"],
            "error": None,
        }
        try:
            record.update(resolve(client, row["artist"], row["title"]))
        except Exception as exc:
            record["error"] = f"{type(exc).__name__}: {exc}"
        for column in schema:
            record.setdefault(column, None)
        buffered.append(record)

        if index % CHECKPOINT_EVERY == 0:
            flush()
            if log is not None:
                log(f"{service}: {index}/{todo.height} this run")

    flush()
    return pl.read_parquet(path) if path.exists() else pl.DataFrame(schema=schema)

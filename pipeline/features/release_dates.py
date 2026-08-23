"""Resolve release dates for tracks the chart archives never dated.

Catalog share (component 5) needs a release date per track. The 2023-2025 archive publishes
them; nothing before it does, and the chart-derived fallback that stood in for them is not a
noisy estimator but an anti-correlated one — measured at 96.9% of catalog rows called new,
because a catalog track re-entering the charts is exactly a track whose first appearance in
the panel is recent. See ``docs/components.md``.

This is the audio crawl's identity path with the audio removed: search, resolve an ISRC,
fetch track detail, keep the date. Skipping the preview download and decode makes it roughly
three times faster per track, which is what makes dating a six-year back catalogue a few
hours rather than a day.

Ordered most-charted-first, because catalog share is a share of chart ROWS: the top 20,000
tracks carry 92.6% of 2017-2022 rows, so a partial crawl is a usable crawl long before it is
a complete one.
"""

from __future__ import annotations

import logging
import time
from typing import Any

import polars as pl

from pipeline import atomic
from pipeline.audit import probes
from pipeline.features import deezer

log = logging.getLogger(__name__)

CHECKPOINT_EVERY = 100

#: Deezer documents roughly 50 requests per five seconds. Two calls per track (search, then
#: detail) at this spacing stays well inside it.
API_INTERVAL = 0.25

SCHEMA = {
    "track_key": pl.String,
    "artist": pl.String,
    "title": pl.String,
    "isrc": pl.String,
    "deezer_id": pl.Int64,
    "release_date": pl.Date,
    "status": pl.String,
}


def pending(tracks: pl.DataFrame, done: set[str]) -> pl.DataFrame:
    """Tracks still to date, most-charted first."""
    return tracks.filter(
        ~pl.col("track_key").is_in(list(done)) & pl.col("track_key").is_not_null()
    ).sort(["chart_weight", "artist", "title"], descending=[True, False, False])


def probe_one(client, http, row: dict[str, Any]) -> dict[str, Any]:
    """Resolve one track to an ISRC and a release date.

    Each failure keeps its own status rather than collapsing to a null: a track Deezer has
    never heard of, one it knows but will not describe, and one it describes without a date
    are three different facts, and a coverage figure that merged them would be unreadable.
    """
    record = {name: None for name in SCHEMA}
    record.update(track_key=row["track_key"], artist=row["artist"], title=row["title"])

    hit = probes.deezer_pick(
        client.deezer_search(row["artist"], row["title"]), artist=row["artist"], title=row["title"]
    )
    if hit is None or not hit.isrc:
        record["status"] = "unresolved"
        return record

    record["isrc"] = hit.isrc
    detail = deezer.parse_track(http.get(deezer.API.format(isrc=hit.isrc)))
    if detail is None:
        record["status"] = "no_detail"
        return record

    record["deezer_id"] = detail.deezer_id
    record["release_date"] = detail.release_date
    record["status"] = "ok" if detail.release_date is not None else "no_date"
    return record


def run(tracks: pl.DataFrame, client, http, *, path, limit: int | None = None) -> None:
    """Crawl pending tracks, checkpointing as it goes."""
    from pathlib import Path

    path = Path(path)
    done = set(pl.read_parquet(path)["track_key"].to_list()) if path.exists() else set()
    todo = pending(tracks, done)
    if limit is not None:
        todo = todo.head(limit)
    log.info("%s already dated, %s to go", f"{len(done):,}", f"{todo.height:,}")

    buffered: list[dict[str, Any]] = []

    def flush() -> None:
        if not buffered:
            return
        frame = pl.DataFrame(buffered, schema=SCHEMA)
        if path.exists():
            frame = pl.concat([pl.read_parquet(path), frame], how="vertical")
        atomic.write_parquet(frame, path)
        buffered.clear()

    try:
        for index, row in enumerate(todo.iter_rows(named=True), 1):
            try:
                buffered.append(probe_one(client, http, row))
            except Exception as exc:  # one bad track must not end a multi-hour crawl
                log.warning("%s - %s: %s", row["artist"], row["title"], exc)
                blank = {name: None for name in SCHEMA}
                blank.update(
                    track_key=row["track_key"],
                    artist=row["artist"],
                    title=row["title"],
                    status=f"error:{type(exc).__name__}",
                )
                buffered.append(blank)
            if index % CHECKPOINT_EVERY == 0:
                flush()
                log.info("%s/%s", f"{index:,}", f"{todo.height:,}")
            time.sleep(API_INTERVAL)
    finally:
        flush()

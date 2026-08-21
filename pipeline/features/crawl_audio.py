"""One pass that collects release dates and audio features together.

Both come from Deezer and they are fetched together for a reason beyond efficiency: preview
URLs are time-signed and expire within hours, so a design that recorded the release date now
and returned for audio later would ask a free service for everything twice.

Per track: resolve to an ISRC through search (cached, and stable), then fetch track detail
for a live preview URL and the release date, then download and decode the preview in memory
and reduce it to a feature vector. The audio is discarded. What persists is the vector, the
ISRC, and the Deezer id — enough for anyone to re-derive it.

Ordered most-charted-first, checkpointed, and resumable, for the same reason the identity
crawl is: partial results have to be useful results.
"""

from __future__ import annotations

import logging
import time
from typing import Any

import polars as pl

from pipeline import atomic
from pipeline.audit import probes
from pipeline.features import audio as audio_features
from pipeline.features import deezer

log = logging.getLogger(__name__)

CHECKPOINT_EVERY = 50

#: Deezer's documented ceiling is roughly 50 requests per five seconds. This stays well
#: under it; the CDN that serves previews is a different host and is not counted here.
API_INTERVAL = 0.30

SCHEMA = {
    "track_key": pl.String,
    "spotify_track_id": pl.String,
    "artist": pl.String,
    "title": pl.String,
    "chart_weight": pl.UInt32,
    "isrc": pl.String,
    "deezer_id": pl.Int64,
    "release_date": pl.Date,
    "tempo_bpm": pl.Float64,
    "rms_energy": pl.Float64,
    "loudness_db": pl.Float64,
    "spectral_centroid_hz": pl.Float64,
    "key": pl.Int64,
    "mode": pl.String,
    "key_confidence": pl.Float64,
    "duration_seconds": pl.Float64,
    "status": pl.String,
}


def pending(tracks: pl.DataFrame, done: set[str]) -> pl.DataFrame:
    """Tracks still to fetch, most-charted first."""
    key = "track_key"
    return tracks.filter(~pl.col(key).is_in(list(done)) & pl.col(key).is_not_null()).sort(
        ["chart_weight", "artist", "title"], descending=[True, False, False]
    )


def _blank(row: dict[str, Any], status: str) -> dict[str, Any]:
    record = {name: None for name in SCHEMA}
    record.update(
        track_key=row["track_key"],
        spotify_track_id=row.get("spotify_track_id"),
        artist=row["artist"],
        title=row["title"],
        chart_weight=row["chart_weight"],
        status=status,
    )
    return record


def probe_one(client, http, row: dict[str, Any]) -> dict[str, Any]:
    """Resolve one track to an ISRC, a release date and an audio feature vector.

    Every failure mode gets its own status rather than a null: a track Deezer has never heard
    of, one it has but cannot stream here, and one whose preview would not decode are three
    different facts, and collapsing them would make the coverage figure unreadable.
    """
    artist, title = row["artist"], row["title"]
    record = _blank(row, "unresolved")

    hit = probes.deezer_pick(client.deezer_search(artist, title), artist=artist, title=title)
    if hit is None or not hit.isrc:
        return record

    record["isrc"] = hit.isrc
    record["status"] = "no_detail"

    payload = http.get(deezer.API.format(isrc=hit.isrc))
    detail = deezer.parse_track(payload)
    if detail is None:
        return record

    record["deezer_id"] = detail.deezer_id
    record["release_date"] = detail.release_date
    record["status"] = "no_preview"
    if detail.preview_url is None:
        return record

    data = http.download(detail.preview_url)
    if not data:
        record["status"] = "preview_failed"
        return record

    decoded = deezer.decode_preview(data)
    if decoded is None:
        record["status"] = "undecodable"
        return record

    signal, rate = decoded
    features = audio_features.extract(signal, sr=rate)
    if features is None:
        record["status"] = "too_short"
        return record

    record.update(
        tempo_bpm=features.tempo_bpm,
        rms_energy=features.rms_energy,
        loudness_db=features.loudness_db,
        spectral_centroid_hz=features.spectral_centroid_hz,
        key=features.key,
        mode=features.mode,
        key_confidence=features.key_confidence,
        duration_seconds=features.duration_seconds,
        status="ok",
    )
    return record


def run(tracks: pl.DataFrame, client, http, *, path, limit: int | None = None) -> None:
    """Crawl pending tracks, checkpointing as it goes."""
    from pathlib import Path

    path = Path(path)
    done = set(pl.read_parquet(path)["track_key"].to_list()) if path.exists() else set()
    todo = pending(tracks, done)
    if limit is not None:
        todo = todo.head(limit)

    buffered: list[dict[str, Any]] = []

    def flush() -> None:
        if not buffered:
            return
        frame = pl.DataFrame(buffered, schema=SCHEMA)
        if path.exists():
            frame = pl.concat([pl.read_parquet(path), frame], how="vertical")
        atomic.write_parquet(frame, path)
        buffered.clear()

    for index, row in enumerate(todo.iter_rows(named=True), start=1):
        try:
            buffered.append(probe_one(client, http, row))
        except Exception as exc:
            log.warning("%s - %s: %s", row["artist"], row["title"], exc)
            buffered.append(_blank(row, f"error: {type(exc).__name__}"))
        if index % CHECKPOINT_EVERY == 0:
            flush()
            log.info("audio: %d/%d this run", index, todo.height)
        time.sleep(API_INTERVAL)

    flush()

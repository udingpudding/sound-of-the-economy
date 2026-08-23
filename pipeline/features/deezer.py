"""Deezer track detail: release dates and preview audio, in one call.

``/track/isrc:{ISRC}`` returns the release date component 5 needs and the preview URL
components 1-3 need. Fetching them together is not merely efficient — preview URLs are
time-signed and expire, so getting the date now and coming back for audio later means asking
a free service for everything twice.

Audio is decoded in memory and never written to disk. That is possible only because of a
detail worth recording: libsndfile refuses a Deezer preview handed to it as a byte stream,
reporting "Format not recognised", because the ID3v2 tag defeats its format detection. The
same bytes decode fine from a file. Stripping the tag first makes the byte stream work, which
is what keeps the project's rule about copyrighted audio intact rather than forcing a
temporary file.
"""

from __future__ import annotations

import datetime as dt
import io
import logging
from dataclasses import dataclass

import numpy as np

log = logging.getLogger(__name__)

API = "https://api.deezer.com/track/isrc:{isrc}"


@dataclass(frozen=True, slots=True)
class TrackDetail:
    """Identity and where to find the audio. Never the audio itself."""

    isrc: str | None
    release_date: dt.date | None
    preview_url: str | None
    duration_seconds: int | None
    deezer_id: int | None


def strip_id3(data: bytes) -> bytes:
    """Remove a leading ID3v2 tag, leaving the MPEG frames.

    The tag length is stored synchsafe — seven bits per byte, the high bit always clear, so
    the length can never contain a false frame sync. Reading it as ordinary big-endian
    under-counts the tag and leaves garbage in front of the first frame.
    """
    if len(data) < 10 or data[:3] != b"ID3":
        return data
    size = 0
    for byte in data[6:10]:
        size = (size << 7) | (byte & 0x7F)
    return data[10 + size :]


def decode_preview(data: bytes) -> tuple[np.ndarray, int] | None:
    """Decode audio bytes to ``(samples, sample_rate)``, or ``None`` if they are not audio.

    Returns rather than raises. A truncated download or an error page served in place of
    audio is an ordinary event across tens of thousands of requests and must not end a crawl.
    """
    if not data:
        return None
    import soundfile as sf

    try:
        signal, rate = sf.read(io.BytesIO(strip_id3(data)), dtype="float32", always_2d=False)
    except Exception as exc:
        log.debug("undecodable preview (%d bytes): %s", len(data), exc)
        return None
    return signal, int(rate)


def _parse_date(value: object) -> dt.date | None:
    """Deezer writes an unknown release date as ``0000-00-00``.

    Parsed naively that becomes a date so old that every track carrying it counts as catalog,
    inflating precisely the component it feeds.
    """
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        return dt.date.fromisoformat(value)
    except ValueError:
        return None


def parse_track(payload: dict) -> TrackDetail | None:
    """Read a track-detail response. ``None`` when Deezer reports it has no such track."""
    if not payload or "error" in payload:
        return None

    preview = (payload.get("preview") or "").strip()
    duration = payload.get("duration")
    return TrackDetail(
        isrc=payload.get("isrc") or None,
        release_date=_parse_date(payload.get("release_date")),
        # Identity and audio fail independently — a track can be catalogued with no
        # streamable preview in this region — so they are reported independently.
        preview_url=preview or None,
        duration_seconds=int(duration) if isinstance(duration, int) else None,
        deezer_id=payload.get("id"),
    )

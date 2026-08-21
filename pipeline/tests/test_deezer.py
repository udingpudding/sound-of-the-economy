"""Deezer track detail: release dates and preview audio.

One call to ``/track/isrc:{ISRC}`` returns both the release date component 5 needs and the
preview URL components 1-3 need. Doing them in one pass is not just efficiency — preview URLs
are time-signed and expire, so fetching the date now and returning for audio later means
asking a free service for everything twice.

Decoding happens in memory. libsndfile refuses a Deezer preview handed to it as a byte
stream because the ID3v2 tag confuses format detection, but strips cleanly: the payload
underneath is ordinary MPEG frames. That detail is what lets this project keep its rule that
copyrighted audio is never written to disk.
"""

from __future__ import annotations

import io

import numpy as np
import pytest
import soundfile as sf

from pipeline.features import deezer


def id3_wrapped(payload: bytes, tag_size: int = 100) -> bytes:
    """An ID3v2 header whose length is stored synchsafe — seven bits per byte."""
    synchsafe = bytes(((tag_size >> shift) & 0x7F) for shift in (21, 14, 7, 0))
    return b"ID3\x04\x00\x00" + synchsafe + (b"\x00" * tag_size) + payload


def test_strips_an_id3_tag() -> None:
    assert deezer.strip_id3(id3_wrapped(b"\xff\xfbAUDIO")) == b"\xff\xfbAUDIO"


def test_reads_the_tag_length_as_synchsafe_not_plain() -> None:
    """Synchsafe integers use seven bits per byte. Reading them as ordinary big-endian
    under-counts the tag and leaves garbage in front of the first frame."""
    assert deezer.strip_id3(id3_wrapped(b"\xff\xfbAUDIO", tag_size=200)) == b"\xff\xfbAUDIO"


def test_leaves_untagged_audio_alone() -> None:
    assert deezer.strip_id3(b"\xff\xfbAUDIO") == b"\xff\xfbAUDIO"


def test_handles_bytes_too_short_to_hold_a_tag() -> None:
    assert deezer.strip_id3(b"ID3") == b"ID3"


def test_decodes_audio_from_memory() -> None:
    buffer = io.BytesIO()
    tone = np.sin(2 * np.pi * 440 * np.arange(22050) / 22050).astype(np.float32)
    sf.write(buffer, tone, 22050, format="WAV")
    decoded = deezer.decode_preview(buffer.getvalue())
    assert decoded is not None
    signal, rate = decoded
    assert rate == 22050
    assert signal.shape[0] == 22050


def test_undecodable_bytes_yield_nothing_rather_than_raising() -> None:
    """A truncated download or an error page in place of audio must not end a crawl."""
    assert deezer.decode_preview(b"not audio at all") is None


def test_empty_bytes_yield_nothing() -> None:
    assert deezer.decode_preview(b"") is None


# -- Track detail payload ----------------------------------------------------------


def track_payload(**overrides: object) -> dict:
    payload = {
        "id": 908604612,
        "isrc": "USUG11904206",
        "release_date": "2020-03-20",
        "duration": 200,
        "preview": "https://cdnt-preview.dzcdn.net/api/1/1/x.mp3?hdnea=exp=123",
    }
    payload.update(overrides)
    return payload


def test_extracts_release_date_and_preview() -> None:
    detail = deezer.parse_track(track_payload())
    assert detail is not None
    assert str(detail.release_date) == "2020-03-20"
    assert detail.preview_url is not None
    assert detail.duration_seconds == 200


def test_an_error_payload_yields_nothing() -> None:
    """Deezer answers an unknown ISRC with an error object rather than a 404."""
    assert deezer.parse_track({"error": {"type": "DataException", "message": "no data"}}) is None


def test_a_zero_release_date_is_missing_not_a_date() -> None:
    """Deezer uses 0000-00-00 for unknown. Parsed naively it becomes a date so old that
    every track carrying it counts as catalog — inflating exactly the component it feeds."""
    detail = deezer.parse_track(track_payload(release_date="0000-00-00"))
    assert detail is not None
    assert detail.release_date is None


def test_a_missing_preview_still_yields_the_release_date() -> None:
    """Identity and audio fail independently, so they are reported independently."""
    detail = deezer.parse_track(track_payload(preview=""))
    assert detail is not None
    assert detail.preview_url is None
    assert str(detail.release_date) == "2020-03-20"


@pytest.mark.parametrize("value", ["", None, "not-a-date"])
def test_unparseable_release_dates_are_missing(value: object) -> None:
    detail = deezer.parse_track(track_payload(release_date=value))
    assert detail is not None
    assert detail.release_date is None

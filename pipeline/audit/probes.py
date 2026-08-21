"""Asking each service whether it has this song, and believing the answer only when earned.

Every function here is pure — decoded JSON in, a verdict out. The HTTP that produced the
JSON lives in :mod:`pipeline.audit.runner`. That split exists because these are the
judgements the whole audit rests on, and a judgement that can only be exercised by hitting
four rate-limited services is a judgement nobody will ever test.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from pipeline.resolve import names

#: MusicBrainz search scores are 0-100 and drop off fast once the match stops being real.
#: The artist/title check does the real work; this only trims obvious noise before it.
MIN_SCORE = 90

#: How many recordings of one song to carry forward. AcousticBrainz coverage is per
#: recording, so a song with eight release-specific recordings has eight chances to have
#: been analysed — but each one costs a request.
MAX_CANDIDATES = 5


@dataclass(frozen=True, slots=True)
class DeezerHit:
    isrc: str | None
    preview_url: str | None


def mb_candidates(
    payload: dict[str, Any],
    *,
    artist: str,
    title: str,
    limit: int = MAX_CANDIDATES,
) -> list[str]:
    """Recording MBIDs from a MusicBrainz search that are plausibly the record we asked for.

    Returns several rather than one. MusicBrainz models a recording per release, so a hit
    from 1958 routinely has a dozen sibling MBIDs; AcousticBrainz may hold features for any
    one of them. Taking only the top-scored id would report the song as uncovered while its
    features sat under the second.
    """
    out: list[str] = []
    for recording in payload.get("recordings") or []:
        if len(out) >= limit:
            break
        if (recording.get("score") or 0) < MIN_SCORE:
            continue

        credits = recording.get("artist-credit") or []
        if not credits:
            # Crowd-edited data is sometimes incomplete. Skip the row rather than abort.
            continue

        if not names.matches(title, recording.get("title") or ""):
            continue
        if not names.artist_matches(artist, credits[0].get("name") or ""):
            continue

        out.append(recording["id"])
    return out


def deezer_pick(payload: dict[str, Any], *, artist: str, title: str) -> DeezerHit | None:
    """The first Deezer result that is genuinely this song.

    Deezer orders results by its own popularity rank, which knows nothing about which
    version we want — for older catalog a karaoke or re-recording frequently outranks the
    original. Scanning for a verified match instead of taking ``data[0]`` is the difference
    between measuring the hit record and measuring a session band.
    """
    for track in payload.get("data") or []:
        if not names.matches(title, track.get("title") or ""):
            continue
        if not names.artist_matches(artist, (track.get("artist") or {}).get("name") or ""):
            continue

        # An ISRC establishes identity; a preview is what audio features are computed from.
        # They fail independently, so they are reported independently.
        preview = (track.get("preview") or "").strip()
        return DeezerHit(isrc=track.get("isrc") or None, preview_url=preview or None)
    return None


def lrclib_has_lyrics(payload: list[dict[str, Any]], *, artist: str, title: str) -> bool:
    """Whether LRCLIB holds usable lyric text for this song.

    Three ways this is false while a row still exists: the row is for a different song, the
    track is instrumental, or the entry has synced timings but no plain text. The sentiment
    component needs words, so only the third case counts as coverage.
    """
    for entry in payload or []:
        if not names.matches(title, entry.get("trackName") or ""):
            continue
        if not names.artist_matches(artist, entry.get("artistName") or ""):
            continue
        if entry.get("instrumental"):
            return False
        return bool((entry.get("plainLyrics") or "").strip())
    return False


def ab_has_features(payload: dict[str, Any]) -> bool:
    """Whether an AcousticBrainz high-level response actually carries classifier output."""
    return bool(payload.get("highlevel"))

"""Deciding whether a search result is actually the song we asked for.

This is the single most dangerous piece of code in the audit. Deezer and LRCLIB both run
fuzzy search and both return *something* for almost any query — ask Deezer for a 1962 B-side
it has never heard of and it will happily hand back a karaoke cover, a tribute-band version,
or an unrelated track sharing one word of the title.

If the probe counts any non-empty response as a hit, the audit reports coverage near 100%,
Phase 2 gets built on that number, and the failure only surfaces much later as inexplicably
noisy features. A coverage audit that cannot say no is worse than no audit, because it
produces a confident wrong number instead of an uncertain right one.

So: normalise hard, then demand the normalised strings actually agree.
"""

from __future__ import annotations

import pytest

from pipeline.resolve import names


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ("Splish Splash", "splish splash"),
        ("Splish Splash", "Splish Splash (Remastered)"),
        ("Splish Splash", "Splish Splash - 2018 Remaster"),
        ("Blinding Lights", "Blinding  Lights"),
        ("Ain't That A Shame", "Aint That a Shame"),
        ("The Twist", "Twist"),
        ("Say Say Say", "Say, Say, Say"),
    ],
)
def test_accepts_the_same_song_written_differently(left: str, right: str) -> None:
    assert names.matches(left, right)


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ("Splish Splash", "Splash"),
        ("Blinding Lights", "Blinding Lights (Karaoke Version)"),
        ("Blinding Lights", "Blinding Lights (Made Popular By The Weeknd)"),
        ("Hey Jude", "Hey Joe"),
        ("Yesterday", "Yesterday Once More"),
        ("Stay", "Stay With Me"),
        ("", "Anything"),
    ],
)
def test_rejects_a_different_song(left: str, right: str) -> None:
    """Karaoke and 'made popular by' covers are the specific failure mode that would
    corrupt audio features while looking like a successful match."""
    assert not names.matches(left, right)


def test_rejects_covers_even_when_the_title_is_identical() -> None:
    """A karaoke rendition has the right title and the wrong everything else. Its tempo and
    energy would enter the index as if they were the hit record's."""
    assert not names.matches("Hey Jude", "Hey Jude (Karaoke Version)")
    assert not names.matches("Hey Jude", "Hey Jude [Originally Performed by The Beatles]")
    assert not names.matches("Hey Jude", "Hey Jude (Tribute to The Beatles)")


def test_artist_matching_tolerates_the_definite_article() -> None:
    assert names.matches("The Weeknd", "Weeknd")
    assert names.matches("The Beatles", "Beatles")


def test_artist_matching_still_rejects_a_different_act() -> None:
    assert not names.matches("The Beatles", "The Beach Boys")
    assert not names.matches("Drake", "Drake Bell")

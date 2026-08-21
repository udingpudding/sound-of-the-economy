"""Artist-string normalisation for chart-row lookup.

Billboard credits an act the way a radio announcer would say it, not the way a database
stores it: "Drake Featuring 21 Savage", "Elton John Duet With Kiki Dee", "Perez Prado And
His Orchestra". MusicBrainz stores the *recording* under a primary artist, so a search for
the full credit string frequently misses.

The risk runs both ways, and that shapes the design. Split too eagerly and "Simon &
Garfunkel" becomes "Simon", which resolves to a different act entirely and quietly poisons
the feature vector for every one of their chart entries. Split too timidly and every
collaboration in the streaming era fails to resolve, which would show up as an era-shaped
hole in coverage and could be mistaken for a finding about music rather than about matching.

So the rule is: only split on markers that are unambiguously credit syntax and never appear
inside a real act's name. "&" and "And" are deliberately NOT such markers.
"""

from __future__ import annotations

import pytest

from pipeline.resolve import names


@pytest.mark.parametrize(
    ("credit", "expected"),
    [
        ("Drake Featuring 21 Savage", "Drake"),
        ("Post Malone Featuring Swae Lee", "Post Malone"),
        ("Mariah Carey feat. Boyz II Men", "Mariah Carey"),
        ("Jay-Z Ft. Alicia Keys", "Jay-Z"),
        ("Elton John Duet With Kiki Dee", "Elton John"),
        ("Santana With Rob Thomas", "Santana"),
    ],
)
def test_strips_featured_artists(credit: str, expected: str) -> None:
    assert names.primary_artist(credit) == expected


@pytest.mark.parametrize(
    "credit",
    [
        "Simon & Garfunkel",
        "Hall & Oates",
        "Ike & Tina Turner",
        "Perez Prado And His Orchestra",
        "Earth, Wind & Fire",
        "Lil Nas X",
        "The Weeknd",
        "Bobby Darin",
    ],
)
def test_leaves_single_acts_intact(credit: str) -> None:
    """These are one act each. Splitting any of them produces a different artist, and the
    damage is silent — the lookup still succeeds, just against the wrong recording."""
    assert names.primary_artist(credit) == credit


def test_is_case_insensitive_about_the_marker() -> None:
    assert names.primary_artist("Nelly FEATURING Kelly Rowland") == "Nelly"


def test_requires_the_marker_to_be_a_whole_word() -> None:
    """'Featuring' inside a word is not credit syntax. Without a word-boundary check a band
    called 'Featurings' or a title-cased fragment would be truncated to nothing."""
    assert names.primary_artist("Featherstone") == "Featherstone"


def test_collapses_whitespace() -> None:
    assert names.primary_artist("  Drake   Featuring  Future  ") == "Drake"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Ain't That A Shame", "Ain\\'t That A Shame"),
        ("What's Love Got To Do With It", "What\\'s Love Got To Do With It"),
        ("Hello: Goodbye", "Hello\\: Goodbye"),
        ("Who? What!", "Who\\? What\\!"),
        ("(Sittin' On) The Dock Of The Bay", "\\(Sittin\\' On\\) The Dock Of The Bay"),
    ],
)
def test_escapes_lucene_syntax_in_queries(raw: str, expected: str) -> None:
    """MusicBrainz search is Lucene. An unescaped apostrophe or bracket in a song title is
    not a typo, it is a syntax error that returns zero results — which would look exactly
    like 'this song is not in the database'."""
    assert names.escape_lucene(raw) == expected

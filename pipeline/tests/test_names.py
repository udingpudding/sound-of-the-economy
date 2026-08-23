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


@pytest.mark.parametrize(
    ("credit", "candidate"),
    [
        ("Olly, JVLI", "Olly"),
        ("JóiPé, Króli, USSEL", "JóiPé"),
        ("5MIINUST, villemdrillem", "5MIINUST"),
        ("Guilherme & Benuto, Wesley Safadão", "Guilherme & Benuto"),
    ],
)
def test_comma_separated_collaborations_match_their_lead_act(credit: str, candidate: str) -> None:
    """The Spotify spine credits collaborations with commas, where Billboard writes
    "Featuring". Both name a lead act and its guests, so both must reduce to the lead.

    Untreated this silently dropped 23.9% of the panel — and not randomly: comma credits run
    at 7.8% in the US against 52.8% in India, and near zero before 2023 against ~39% after,
    so the missingness imitated exactly the country and time variation the study measures.
    """
    assert names.artist_matches(credit, candidate)


@pytest.mark.parametrize(
    "name", ["Tyler, The Creator", "Earth, Wind & Fire", "Emerson, Lake & Palmer"]
)
def test_single_acts_whose_names_contain_commas_still_match_themselves(name: str) -> None:
    """The reason `primary_artist` is not simply taught to split on commas.

    These are one act each, not a lead plus guests. The full credit is compared first and
    matches here, so the comma rule never runs for them.
    """
    assert names.artist_matches(name, name)


def test_a_guest_artist_still_does_not_match_the_record() -> None:
    """The lead-act guarantee, which the comma rule must not weaken: a featured artist's
    credit is not their record, however it is punctuated."""
    assert not names.artist_matches("Bad Bunny, Drake", "Drake")
    assert not names.artist_matches("Lil Wayne Featuring Drake", "Drake")


def test_a_solo_credit_does_not_match_a_collaboration() -> None:
    """The comma is cut on the chart side only. Deezer returns the primary artist alone, so
    a two-sided cut would buy nothing and would let a solo chart entry match a different,
    collaborative recording."""
    assert not names.artist_matches("Drake", "Drake, Bad Bunny")

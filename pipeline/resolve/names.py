"""Turning a chart credit into something a database will recognise.

See ``pipeline/tests/test_names.py`` for why the splitting rules are as conservative as
they are. In short: an over-eager split fails silently against the wrong artist, which is
far worse than a failed lookup we can count.
"""

from __future__ import annotations

import re

#: Credit syntax that unambiguously introduces a *featured* artist. Ordered longest-first
#: so "Duet With" is consumed before the bare "With" inside it.
#:
#: Conspicuously absent: "&" and "And". Both appear inside real act names — Simon &
#: Garfunkel, Perez Prado And His Orchestra — and there is no reliable way to tell a
#: collaboration from a name without an artist database, which is the very thing we are
#: trying to query. Leaving them alone costs a few unresolved collaborations; splitting
#: them would corrupt the feature vectors of some of the most-charted acts in the series.
_FEATURE_MARKERS = (
    "duet with",
    "featuring",
    "feat.",
    "feat",
    "with",
    "ft.",
    "ft",
    "f/",
)

_MARKER_RE = re.compile(
    r"\s+(?:" + "|".join(re.escape(m) for m in _FEATURE_MARKERS) + r")(?:\s+|$)",
    re.IGNORECASE,
)

#: Lucene reserved characters. MusicBrainz's search endpoint is a Lucene index, so an
#: apostrophe or bracket in a song title is syntax, not text, unless escaped.
_LUCENE_SPECIAL = r'+-&|!(){}[]^"~*?:\\/' + "'"


def primary_artist(credit: str | None) -> str:
    """The lead act from a chart credit string.

    ``"Drake Featuring 21 Savage"`` becomes ``"Drake"``; ``"Simon & Garfunkel"`` is returned
    unchanged, because it is one act rather than two.
    """
    if not credit:
        return ""
    collapsed = " ".join(credit.split())
    match = _MARKER_RE.search(collapsed)
    if match is None:
        return collapsed
    return collapsed[: match.start()].strip()


def escape_lucene(value: str) -> str:
    """Escape Lucene reserved characters so a title is matched as text.

    Without this, ``(Sittin' On) The Dock Of The Bay`` is a malformed query rather than a
    song, and MusicBrainz answers with zero results — indistinguishable, from the caller's
    side, from the recording genuinely being absent. That failure mode would land hardest
    on 1960s titles, exactly where coverage is already most in doubt.
    """
    return "".join("\\" + ch if ch in _LUCENE_SPECIAL else ch for ch in value)


#: Phrases that mark a recording as *not* the record that charted. These are the audit's
#: most important guard: a karaoke or tribute version carries the right title and entirely
#: the wrong audio, so it passes a naive title check and then contributes a session
#: musician's tempo and energy to the index as though it were the hit.
_IMPOSTOR_MARKERS = (
    "karaoke",
    "made popular by",
    "made famous by",
    "originally performed by",
    "in the style of",
    "tribute to",
    "tribute version",
    "cover version",
    "as made famous by",
    "backing track",
    "instrumental version",
)

#: Phrases that mark a *reissue of the same recording*. These are safe to ignore: a 2018
#: remaster of "Splish Splash" is the same performance, so its features are the ones we want.
_EDITION_MARKERS = (
    "remaster",
    "remastered",
    "mono",
    "stereo",
    "single version",
    "album version",
    "radio edit",
    "original mix",
    "bonus track",
    "deluxe",
    "expanded",
    "anniversary edition",
    "digitally remastered",
    "reissue",
)

_EDITION_SUFFIX_RE = re.compile(
    r"""(?:
          \s*[\(\[][^)\]]*[\)\]]\s*$    # trailing (…) or […]
        | \s+-\s+[^-]*$                 # trailing " - …"
        )""",
    re.VERBOSE,
)

#: A trailing "(feat. X)" / "[featuring X]" / "(with X)" on a *title*. The featured artist
#: migrates between the artist field and the title depending on which service you ask, so
#: for matching purposes it belongs to neither.
_TITLE_FEATURE_RE = re.compile(
    r"\s*[\(\[]\s*(?:feat\.?|featuring|ft\.?|with)\s[^)\]]*[\)\]]\s*$",
    re.IGNORECASE,
)

_PUNCT_RE = re.compile(r"[^\w\s]", re.UNICODE)
#: Apostrophes are deleted rather than replaced with a space. "Ain't" must normalise to
#: "aint" so it agrees with a source that dropped the apostrophe; turning it into "ain t"
#: would make the two spellings disagree, and 1950s titles are full of contractions.
_APOSTROPHE_RE = re.compile(r"[\u0027\u2018\u2019\u00b4`]")
_LEADING_ARTICLE_RE = re.compile(r"^(?:the|a|an)\s+", re.IGNORECASE)


def _strip_edition_suffixes(value: str) -> str:
    """Drop trailing edition markers, and only those.

    Deliberately anchored to the *end* of the string. Stripping every parenthetical would
    turn "(Sittin' On) The Dock Of The Bay" into "The Dock Of The Bay", inventing a title
    mismatch for one of the most-charted records in the series.
    """
    previous = None
    current = value
    while current != previous:
        previous = current
        match = _EDITION_SUFFIX_RE.search(current)
        if match is None:
            break
        tail = match.group(0).lower()
        if any(marker in tail for marker in _EDITION_MARKERS) or re.fullmatch(
            r"[\s\-\(\[]*\d{4}[\s\-\)\]]*", match.group(0)
        ):
            current = current[: match.start()].strip()
    return current


def normalize_for_match(value: str | None) -> str:
    """Reduce a title or artist to a comparable core. A missing value reduces to nothing."""
    if not value:
        return ""
    without_feature = _TITLE_FEATURE_RE.sub("", value).strip()
    without_edition = _strip_edition_suffixes(without_feature)
    deapostrophised = _APOSTROPHE_RE.sub("", without_edition)
    folded = _PUNCT_RE.sub(" ", deapostrophised.casefold())
    collapsed = " ".join(folded.split())
    return _LEADING_ARTICLE_RE.sub("", collapsed).strip()


def matches(expected: str | None, candidate: str | None) -> bool:
    """Whether ``candidate`` from a fuzzy search is really ``expected``.

    Exact agreement after normalisation, never a similarity ratio. A ratio threshold looks
    more sophisticated and behaves worse here: "Stay" and "Stay With Me" are 62% similar,
    "Hey Jude" and "Hey Joe" are 87% similar, and every threshold that admits the genuine
    variants also admits those. Since the whole point is to be able to answer *no*, the
    comparison stays strict and the audit reports the resulting misses honestly.
    """
    if not expected or not candidate or not expected.strip() or not candidate.strip():
        return False

    lowered = candidate.casefold()
    if any(marker in lowered for marker in _IMPOSTOR_MARKERS):
        return False

    return normalize_for_match(expected) == normalize_for_match(candidate)


def lead_act(credit: str | None) -> str:
    """The lead act, treating a comma as a credit separator as well as a feature marker.

    ``"Olly, JVLI"`` becomes ``"Olly"``. Only ever used as ``artist_matches``' second stage,
    after a full-credit comparison has already failed — never on its own, because on its own
    it would turn "Tyler, The Creator" into "Tyler".
    """
    head, _, _ = primary_artist(credit).partition(",")
    return head.strip()


def artist_matches(expected: str | None, candidate: str | None) -> bool:
    """Whether two artist credits describe the same act, ignoring how features are spelled.

    Billboard says "Lil Wayne Featuring Drake"; MusicBrainz says "Lil Wayne feat. Drake";
    Deezer frequently says "Lil Wayne". Comparing full credit strings treats those as three
    different artists, which is what made the first audit run report modern coverage
    collapsing — collaborations are rare in 1965 and everywhere by 2015, so the mismatch
    imitated a historical trend.

    Comparing lead acts is a genuine relaxation, so the guard rails still apply: "Lil Wayne
    Featuring Drake" and "Drake" remain different, because Drake is not the lead act on that
    record and its features are not his.

    The comparison runs in two stages because the two spines punctuate collaborations
    differently. Billboard writes "Featuring", which ``primary_artist`` already strips; the
    Spotify spine writes a comma — "Olly, JVLI" — which it deliberately does not, for the
    same reason "&" and "And" are left alone: "Tyler, The Creator" and "Earth, Wind & Fire"
    are one act each, and splitting them would corrupt the feature vectors of some of the
    most-charted names in the series.

    So the full credits are compared first, which is where a comma-containing NAME matches
    itself, and only a failure there falls through to ``lead_act``, which does cut at the
    comma. Untreated, this dropped 23.9% of the panel — and the missingness was structured:
    7.8% of US rows carry comma credits against 52.8% of Indian ones, and near zero before
    2023 against ~39% after, so it imitated precisely the country and time variation the
    study exists to measure.
    """
    if matches(primary_artist(expected), primary_artist(candidate)):
        return True
    return matches(lead_act(expected), primary_artist(candidate))

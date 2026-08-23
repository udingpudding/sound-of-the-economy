"""Component 4: lyric sentiment.

The most literal reading of the hypothesis — that the words turn darker when times do.

Two disciplines govern this module.

**Nothing writes lyric text to disk.** Lyrics are someone's copyrighted work. They pass
through memory, become a handful of numbers, and are discarded. What is stored is the score
and the LRCLIB id that lets anyone re-derive it. This is the exception to the project's
usual "every figure traces to a stored original" rule, and it is stated in
docs/methodology.md rather than buried here.

**English only, declared rather than hidden.** VADER is an English lexicon and this panel
covers 73 markets, many of them overwhelmingly Spanish- or Portuguese-speaking. Running an
English lexicon over Spanish lyrics does not fail — it returns a number. That number is
noise, and it is noise that varies by market in a way correlated with which markets are
poorer, which is exactly how this project would manufacture a result out of nothing. So the
language is detected, English is scored, everything else is recorded as unscored, and
coverage is published per market.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

from pipeline.resolve import names

#: Detection is unreliable on very short text — a two-word hook could be any language.
#: Below this many characters the language is recorded as unknown rather than guessed.
MIN_CHARS_FOR_DETECTION = 40


@dataclass(frozen=True, slots=True)
class Sentiment:
    """Derived scores only. Deliberately carries no text — a field holding the lyric would
    put it into every parquet downstream of here."""

    compound: float
    positive: float
    negative: float
    neutral: float
    word_count: int
    language: str


@functools.lru_cache(maxsize=1)
def _analyzer():
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

    return SentimentIntensityAnalyzer()


def language(text: str | None) -> str | None:
    """Detect the language of a lyric, or ``None`` if it cannot be told.

    Seeded so detection is deterministic: langdetect samples internally and will otherwise
    return different answers for the same input across runs, which would make a published
    coverage figure unreproducible.
    """
    if not text or len(text.strip()) < MIN_CHARS_FOR_DETECTION:
        return None
    from langdetect import DetectorFactory, LangDetectException, detect

    DetectorFactory.seed = 0
    try:
        return detect(text)
    except LangDetectException:
        return None


def score(text: str | None) -> Sentiment | None:
    """Score a lyric with VADER, without checking its language.

    Returns ``None`` for empty input rather than a neutral score. A missing lyric is not a
    balanced one, and letting absence enter an average as balance would pull every market
    toward the middle in proportion to how badly LRCLIB covers it.
    """
    if not text or not text.strip():
        return None

    scores = _analyzer().polarity_scores(text)
    return Sentiment(
        compound=scores["compound"],
        positive=scores["pos"],
        negative=scores["neg"],
        neutral=scores["neu"],
        word_count=len(text.split()),
        language=language(text) or "unknown",
    )


def score_if_english(text: str | None) -> Sentiment | None:
    """Score only if the lyric is English. The guard the whole component rests on."""
    if not text or not text.strip():
        return None
    if language(text) != "en":
        return None
    return score(text)


def from_payload(
    payload: list[dict],
    *,
    artist: str,
    title: str,
) -> Sentiment | None:
    """Score the matching entry in an LRCLIB search response.

    Match verification is the same strict comparison the audit uses. LRCLIB answers fuzzy
    queries generously, and scoring the wrong song's lyrics is worse than scoring none.
    """
    for entry in payload or []:
        if not names.matches(title, entry.get("trackName") or ""):
            continue
        if not names.artist_matches(artist, entry.get("artistName") or ""):
            continue
        if entry.get("instrumental"):
            return None
        return score_if_english(entry.get("plainLyrics"))
    return None

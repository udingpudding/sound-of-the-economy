"""Component 4: lyric sentiment.

The hypothesis in its most literal form — that words turn darker when times do. It is also
the component with the sharpest limitation, and one that has to be stated in the data rather
than discovered later.

VADER is an English lexicon. This panel covers 73 markets, and Latin American charts are
overwhelmingly Spanish and Portuguese. Running an English lexicon over Spanish lyrics does
not fail; it returns a number. That number is noise, and noise that varies by market in a
way that correlates with which markets are poorer is precisely the kind of artefact that
would manufacture a result here.

So: detect the language, score English, and record everything else as unscored. Component 4
is anglophone-only in this version, and its coverage is published per market so nobody can
mistake a language gap for a mood finding.

Nothing in this module ever writes lyric text to disk. See docs/methodology.md.
"""

from __future__ import annotations

import pytest

from pipeline.features import lyrics


def test_scores_a_bleak_lyric_below_a_cheerful_one() -> None:
    bleak = lyrics.score("I hate everything, this is awful, terrible, miserable pain")
    cheerful = lyrics.score("I love everything, this is wonderful, beautiful, pure joy")
    assert bleak.compound < cheerful.compound


def test_compound_is_bounded() -> None:
    for text in ("awful terrible horrible", "great wonderful lovely", "the a an of"):
        assert -1.0 <= lyrics.score(text).compound <= 1.0


def test_reports_the_proportion_of_negative_and_positive_language() -> None:
    result = lyrics.score("I love this beautiful wonderful day")
    assert result.positive > result.negative


def test_empty_lyrics_score_nothing_rather_than_neutral() -> None:
    """A missing lyric is not a neutral lyric. Zero is a sentiment — it means balanced — and
    letting absence enter the average as balance would pull every market toward the middle
    in proportion to how badly LRCLIB covers it."""
    assert lyrics.score("") is None
    assert lyrics.score("   \n  ") is None


def test_detects_english() -> None:
    assert lyrics.language("I woke up this morning and the sky was falling down on me") == "en"


@pytest.mark.parametrize(
    "text",
    [
        "Yo quiero bailar contigo toda la noche bajo las estrellas del cielo",
        "Eu quero dançar com você a noite toda sob as estrelas do céu",
    ],
)
def test_detects_non_english(text: str) -> None:
    assert lyrics.language(text) != "en"


def test_scoring_refuses_non_english_lyrics() -> None:
    """The central guard. An English lexicon over Spanish returns a number, and that number
    would enter the index as though it meant something."""
    spanish = "Yo quiero bailar contigo toda la noche bajo las estrellas del cielo"
    assert lyrics.score_if_english(spanish) is None


def test_scoring_accepts_english_lyrics() -> None:
    english = "I woke up this morning and the sky was falling down on me again"
    assert lyrics.score_if_english(english) is not None


def test_result_carries_no_lyric_text() -> None:
    """The whole discipline of this module: derived numbers are stored, words are not. A
    result object that carried the text would put it into every parquet downstream."""
    result = lyrics.score("I love this beautiful wonderful day")
    assert "day" not in repr(result)
    for value in vars(result).values() if hasattr(result, "__dict__") else []:
        assert not isinstance(value, str) or len(value) < 10


def test_extracts_scores_from_an_lrclib_payload() -> None:
    payload = [
        {
            "trackName": "Test Song",
            "artistName": "Test Artist",
            "instrumental": False,
            "plainLyrics": "I woke up this morning and the sky was falling down on me",
        }
    ]
    result = lyrics.from_payload(payload, artist="Test Artist", title="Test Song")
    assert result is not None
    assert result.language == "en"


def test_an_instrumental_yields_nothing() -> None:
    payload = [
        {
            "trackName": "Test Song",
            "artistName": "Test Artist",
            "instrumental": True,
            "plainLyrics": None,
        }
    ]
    assert lyrics.from_payload(payload, artist="Test Artist", title="Test Song") is None


def test_a_payload_for_a_different_song_yields_nothing() -> None:
    payload = [
        {
            "trackName": "Other Song",
            "artistName": "Someone Else",
            "instrumental": False,
            "plainLyrics": "words words words",
        }
    ]
    assert lyrics.from_payload(payload, artist="Test Artist", title="Test Song") is None

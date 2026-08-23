"""Reading the probe responses.

Each parser is pure: it takes already-decoded JSON and decides what the response proves.
Keeping the decision out of the HTTP layer is what makes the audit's most consequential
judgements — is this a match, does this count as coverage — testable without a network.
"""

from __future__ import annotations

from pipeline.audit import probes


def mb_payload() -> dict:
    """MusicBrainz search shape, as observed live. Several recordings of one song score
    identically because each release carries its own recording entry."""
    return {
        "count": 4,
        "recordings": [
            {
                "id": "aaaa1111-0000-0000-0000-000000000001",
                "score": 100,
                "title": "Splish Splash",
                "artist-credit": [{"name": "Bobby Darin"}],
            },
            {
                "id": "aaaa1111-0000-0000-0000-000000000002",
                "score": 100,
                "title": "Splish Splash",
                "artist-credit": [{"name": "Bobby Darin"}],
            },
            {
                "id": "bbbb2222-0000-0000-0000-000000000003",
                "score": 96,
                "title": "Splish Splash (Karaoke Version)",
                "artist-credit": [{"name": "Bobby Darin"}],
            },
            {
                "id": "cccc3333-0000-0000-0000-000000000004",
                "score": 61,
                "title": "Splash",
                "artist-credit": [{"name": "Someone Else"}],
            },
        ],
    }


def test_returns_every_plausible_recording_not_just_the_best() -> None:
    """AcousticBrainz is keyed per recording, and only some recordings of a song were ever
    analysed. Checking only the top hit would report a song as uncovered when a sibling
    recording has features sitting right there."""
    ids = probes.mb_candidates(mb_payload(), artist="Bobby Darin", title="Splish Splash")
    assert ids == [
        "aaaa1111-0000-0000-0000-000000000001",
        "aaaa1111-0000-0000-0000-000000000002",
    ]


def test_drops_karaoke_recordings() -> None:
    ids = probes.mb_candidates(mb_payload(), artist="Bobby Darin", title="Splish Splash")
    assert not any(i.startswith("bbbb") for i in ids)


def test_drops_low_scoring_and_mismatched_recordings() -> None:
    ids = probes.mb_candidates(mb_payload(), artist="Bobby Darin", title="Splish Splash")
    assert not any(i.startswith("cccc") for i in ids)


def test_caps_the_candidate_list() -> None:
    """Each candidate costs an AcousticBrainz request. Five is enough to catch the common
    duplicate-recording case without turning one track into forty requests."""
    payload = {
        "recordings": [
            {
                "id": f"dddd4444-0000-0000-0000-{i:012d}",
                "score": 100,
                "title": "Splish Splash",
                "artist-credit": [{"name": "Bobby Darin"}],
            }
            for i in range(40)
        ]
    }
    ids = probes.mb_candidates(payload, artist="Bobby Darin", title="Splish Splash", limit=5)
    assert len(ids) == 5


def test_handles_a_recording_with_no_artist_credit() -> None:
    """MusicBrainz data is crowd-edited and occasionally incomplete. A missing credit is a
    reason to skip the row, not to crash a twenty-minute audit run."""
    payload = {"recordings": [{"id": "e", "score": 100, "title": "Splish Splash"}]}
    assert probes.mb_candidates(payload, artist="Bobby Darin", title="Splish Splash") == []


def test_empty_search_result_is_not_an_error() -> None:
    assert probes.mb_candidates({"count": 0, "recordings": []}, artist="A", title="B") == []


# -- Deezer ------------------------------------------------------------------------


def deezer_payload() -> dict:
    return {
        "total": 2,
        "data": [
            {
                "title": "Splish Splash (Karaoke Version)",
                "artist": {"name": "Bobby Darin"},
                "isrc": "XXKAR0000001",
                "preview": "https://cdn.example/karaoke.mp3",
            },
            {
                "title": "Splish Splash",
                "artist": {"name": "Bobby Darin"},
                "isrc": "USRC15803210",
                "preview": "https://cdn.example/real.mp3",
            },
        ],
    }


def test_picks_the_genuine_recording_over_a_higher_ranked_karaoke() -> None:
    """Deezer orders by its own popularity rank, which has no idea we want the original.
    Taking data[0] blindly is how a karaoke track's tempo ends up in the index."""
    hit = probes.deezer_pick(deezer_payload(), artist="Bobby Darin", title="Splish Splash")
    assert hit is not None
    assert hit.isrc == "USRC15803210"
    assert hit.preview_url == "https://cdn.example/real.mp3"


def test_returns_nothing_when_deezer_only_has_a_different_song() -> None:
    payload = {
        "data": [
            {
                "title": "Splash",
                "artist": {"name": "Someone Else"},
                "isrc": "AAA",
                "preview": "https://cdn.example/x.mp3",
            }
        ]
    }
    assert probes.deezer_pick(payload, artist="Bobby Darin", title="Splish Splash") is None


def test_a_match_without_a_preview_is_not_audio_coverage() -> None:
    """Deezer returns an empty preview string for tracks it cannot stream in this region.
    The ISRC is still useful for identity, but there is no audio to extract features from,
    and conflating the two would overstate what components 1-3 can be computed on."""
    payload = {
        "data": [
            {
                "title": "Splish Splash",
                "artist": {"name": "Bobby Darin"},
                "isrc": "USRC15803210",
                "preview": "",
            }
        ]
    }
    hit = probes.deezer_pick(payload, artist="Bobby Darin", title="Splish Splash")
    assert hit is not None
    assert hit.isrc == "USRC15803210"
    assert hit.preview_url is None


# -- LRCLIB ------------------------------------------------------------------------


def test_finds_lyrics_for_a_matching_track() -> None:
    payload = [
        {
            "trackName": "Splish Splash",
            "artistName": "Bobby Darin",
            "instrumental": False,
            "plainLyrics": "One Saturday night...",
        }
    ]
    assert probes.lrclib_has_lyrics(payload, artist="Bobby Darin", title="Splish Splash")


def test_an_instrumental_is_not_lyric_coverage() -> None:
    payload = [
        {
            "trackName": "Splish Splash",
            "artistName": "Bobby Darin",
            "instrumental": True,
            "plainLyrics": None,
        }
    ]
    assert not probes.lrclib_has_lyrics(payload, artist="Bobby Darin", title="Splish Splash")


def test_an_empty_lyric_body_is_not_lyric_coverage() -> None:
    """LRCLIB rows sometimes exist with synced timings but no plain text. The sentiment
    model needs words, so a row's existence is not the thing being measured."""
    payload = [
        {
            "trackName": "Splish Splash",
            "artistName": "Bobby Darin",
            "instrumental": False,
            "plainLyrics": "   ",
        }
    ]
    assert not probes.lrclib_has_lyrics(payload, artist="Bobby Darin", title="Splish Splash")


def test_ignores_lyrics_filed_under_a_different_song() -> None:
    payload = [
        {
            "trackName": "Splash",
            "artistName": "Someone Else",
            "instrumental": False,
            "plainLyrics": "Words",
        }
    ]
    assert not probes.lrclib_has_lyrics(payload, artist="Bobby Darin", title="Splish Splash")


# -- AcousticBrainz ----------------------------------------------------------------


def test_highlevel_payload_counts_as_feature_coverage() -> None:
    payload = {"highlevel": {"danceability": {"value": "danceable", "probability": 0.99}}}
    assert probes.ab_has_features(payload)


def test_an_empty_highlevel_block_is_not_coverage() -> None:
    assert not probes.ab_has_features({"highlevel": {}})
    assert not probes.ab_has_features({})

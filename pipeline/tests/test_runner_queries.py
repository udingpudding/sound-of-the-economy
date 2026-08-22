"""The queries sent to each probe service must name the lead act, not the whole credit.

`artist_matches` verifying a result is worthless if the search never returns that result.
The Spotify spine credits collaborations with commas — "Olly, JVLI" — and asking Deezer,
MusicBrainz or LRCLIB for an artist by that whole string finds nothing, which is
indistinguishable from the track genuinely being absent.
"""

from __future__ import annotations

from typing import Any

import pytest

from pipeline.audit import runner


class _Recorder:
    """Captures the query each service is asked for, and answers nothing."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def get(self, url: str, params: dict[str, Any] | None = None) -> Any:
        self.calls.append({"url": url, "params": params or {}})

        class _Response:
            status_code = 200

            @staticmethod
            def json() -> dict[str, Any]:
                return {}

        return _Response()


class _NoCache:
    def has(self, *_: object, **__: object) -> bool:
        return False

    def get(self, *_: object, **__: object) -> None:
        return None

    def put(self, *_: object, **__: object) -> None:
        return None

    def path_for(self, *_: object, **__: object) -> None:
        return None


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> tuple[runner.Client, _Recorder]:
    made = runner.Client.__new__(runner.Client)
    recorder = _Recorder()
    made._store = _NoCache()  # type: ignore[attr-defined]
    made._http = recorder  # type: ignore[attr-defined]
    made._last = {}  # type: ignore[attr-defined]
    return made, recorder


CREDIT = "Olly, JVLI"


def test_deezer_is_asked_for_the_lead_act(client: tuple[runner.Client, _Recorder]) -> None:
    made, recorder = client
    made.deezer_search(CREDIT, "Devastante")
    query = recorder.calls[-1]["params"]["q"]
    assert 'artist:"Olly"' in query
    assert "JVLI" not in query


def test_musicbrainz_is_asked_for_the_lead_act(client: tuple[runner.Client, _Recorder]) -> None:
    made, recorder = client
    made.musicbrainz_search(CREDIT, "Devastante")
    query = recorder.calls[-1]["params"]["query"]
    assert 'artist:"Olly"' in query
    assert "JVLI" not in query


def test_lrclib_is_asked_for_the_lead_act(client: tuple[runner.Client, _Recorder]) -> None:
    made, recorder = client
    made.lrclib_search(CREDIT, "Devastante")
    assert recorder.calls[-1]["params"]["artist_name"] == "Olly"


def test_an_act_whose_name_contains_a_comma_is_not_truncated_in_search(
    client: tuple[runner.Client, _Recorder],
) -> None:
    """The cost of the rule, made visible. "Tyler" alone is a wider search than we would
    like, but Deezer's own result is still verified by ``artist_matches``, which compares
    the full credit first — so a wrong Tyler cannot be accepted, only asked about."""
    made, recorder = client
    made.deezer_search("Tyler, The Creator", "EARFQUAKE")
    assert 'artist:"Tyler"' in recorder.calls[-1]["params"]["q"]

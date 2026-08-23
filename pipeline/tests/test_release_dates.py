"""The release-date crawl: ordering, resumption, and how each failure is recorded."""

from __future__ import annotations

import datetime as dt
from typing import Any

import polars as pl

from pipeline.features import release_dates


def tracks(rows: list[tuple[str, str, str, int]]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "track_key": [r[0] for r in rows],
            "artist": [r[1] for r in rows],
            "title": [r[2] for r in rows],
            "chart_weight": [r[3] for r in rows],
        },
        schema_overrides={"chart_weight": pl.UInt32},
    )


class _Client:
    def __init__(self, payload: dict[str, Any]) -> None:
        self.payload = payload

    def deezer_search(self, artist: str, title: str) -> dict[str, Any]:
        return self.payload


class _Http:
    def __init__(self, payload: dict[str, Any] | None) -> None:
        self.payload = payload

    def get(self, url: str) -> dict[str, Any] | None:
        return self.payload


def _search(isrc: str = "GB1234567890") -> dict[str, Any]:
    return {"data": [{"title": "Song", "artist": {"name": "Act"}, "isrc": isrc, "preview": ""}]}


ROW = {"track_key": "act|song", "artist": "Act", "title": "Song"}


def test_the_most_charted_tracks_are_dated_first() -> None:
    """Catalog share is a share of chart rows, so a partial crawl is usable long before it
    is complete — but only if it spends its requests on the rows that carry the weight."""
    frame = tracks([("a", "A", "x", 5), ("b", "B", "y", 900), ("c", "C", "z", 40)])
    assert release_dates.pending(frame, done=set())["track_key"].to_list() == ["b", "c", "a"]


def test_tracks_already_dated_are_not_asked_for_again() -> None:
    frame = tracks([("a", "A", "x", 5), ("b", "B", "y", 900)])
    assert release_dates.pending(frame, done={"b"})["track_key"].to_list() == ["a"]


def test_a_resolved_track_keeps_its_date_and_identity() -> None:
    detail = {"id": 42, "isrc": "GB1234567890", "release_date": "2015-03-01", "preview": ""}
    got = release_dates.probe_one(_Client(_search()), _Http(detail), ROW)
    assert got["release_date"] == dt.date(2015, 3, 1)
    assert got["isrc"] == "GB1234567890"
    assert got["deezer_id"] == 42
    assert got["status"] == "ok"


def test_a_track_deezer_describes_without_a_date_is_not_an_unresolved_track() -> None:
    """Deezer writes an unknown date as 0000-00-00. Merging that with "never heard of it"
    would make the coverage figure unreadable, and the two need different remedies."""
    detail = {"id": 42, "isrc": "GB1234567890", "release_date": "0000-00-00", "preview": ""}
    got = release_dates.probe_one(_Client(_search()), _Http(detail), ROW)
    assert got["status"] == "no_date"
    assert got["release_date"] is None
    assert got["isrc"] == "GB1234567890"


def test_a_track_deezer_does_not_have_is_unresolved() -> None:
    got = release_dates.probe_one(_Client({"data": []}), _Http(None), ROW)
    assert got["status"] == "unresolved"
    assert got["release_date"] is None

"""Ordering and resuming the identity crawl.

MusicBrainz permits one request per second, so resolving the Hot 100's 32,683 distinct
tracks is an eleven-hour run. Two consequences shape this module.

It must be resumable, because eleven hours is longer than any single sitting and a crash at
hour ten cannot mean starting over.

It must be ordered by chart presence, descending. A crawl that stops early should have
covered the songs that matter most, not an arbitrary alphabetical prefix. A track with 40
chart weeks contributes 40 rows to the index; a one-week entry contributes one. Ordering
this way means partial results are usable results, and the coverage the index actually sees
climbs far faster than the fraction of tracks completed.
"""

from __future__ import annotations

import datetime as dt

import polars as pl

from pipeline.resolve import crawl


def chart() -> pl.DataFrame:
    rows = [
        ("1962-01-06", "Act A", "Long Runner"),
        ("1962-01-13", "Act A", "Long Runner"),
        ("1962-01-20", "Act A", "Long Runner"),
        ("1963-05-04", "Act B", "Middling"),
        ("1963-05-11", "Act B", "Middling"),
        ("1965-07-10", "Act C", "One Week"),
    ]
    return pl.DataFrame(
        {
            "date": [dt.date.fromisoformat(r[0]) for r in rows],
            "artist": [r[1] for r in rows],
            "title": [r[2] for r in rows],
        }
    )


def test_orders_by_chart_weeks_descending() -> None:
    pending = crawl.pending(chart(), already_done=set())
    assert pending["title"].to_list() == ["Long Runner", "Middling", "One Week"]
    assert pending["chart_weeks"].to_list() == [3, 2, 1]


def test_one_row_per_distinct_track() -> None:
    assert crawl.pending(chart(), already_done=set()).height == 3


def test_skips_tracks_already_resolved() -> None:
    """Resuming must not re-request anything. At one request per second, re-doing an hour
    of work is an hour, and it is an hour of someone else's donated capacity."""
    done = {crawl.track_key("Act A", "Long Runner")}
    pending = crawl.pending(chart(), already_done=done)
    assert pending["title"].to_list() == ["Middling", "One Week"]


def test_track_key_is_stable_across_spelling_noise() -> None:
    """The key has to survive the same track arriving from two chart sources with different
    capitalisation or spacing, or the crawl will pay twice for one lookup."""
    assert crawl.track_key("The Beatles", "Hey Jude") == crawl.track_key("the beatles", "hey  jude")


def test_track_key_still_separates_different_tracks() -> None:
    assert crawl.track_key("Act A", "Song") != crawl.track_key("Act B", "Song")
    assert crawl.track_key("Act A", "Song One") != crawl.track_key("Act A", "Song Two")


def test_ties_are_broken_deterministically() -> None:
    """Equal chart weeks must not produce a different order on each run, or 'resume' and
    'restart' would visit tracks in different sequences and the progress figure would jump
    around."""
    first = crawl.pending(chart(), already_done=set())
    second = crawl.pending(chart(), already_done=set())
    assert first.equals(second)


def test_reports_weighted_progress_not_just_track_count() -> None:
    """5% of tracks done can be 30% of the chart rows the index is computed over. Reporting
    only the track count would badly understate how usable a partial crawl is."""
    done = {crawl.track_key("Act A", "Long Runner")}
    progress = crawl.progress(chart(), already_done=done)
    assert progress.tracks_done == 1
    assert progress.tracks_total == 3
    assert progress.weeks_done == 3
    assert progress.weeks_total == 6


def test_track_key_is_null_when_identity_is_missing() -> None:
    """A row with no artist cannot be identified. Its key must be null, not a key built from
    empty strings — that would collide every unidentifiable row in the archive into one
    "song" and hand it the pooled chart weight of all of them."""
    assert crawl.track_key(None, "Some Title") is None
    assert crawl.track_key("Some Artist", None) is None
    assert crawl.track_key("", "") is None

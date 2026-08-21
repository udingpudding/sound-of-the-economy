"""Stratified sampling for the coverage audit.

The audit has to answer "can we get features for this music?" — but there are two different
right answers and they diverge sharply.

Sample unique songs and you measure *catalog* coverage: what share of distinct titles can be
resolved. Weight by weeks on chart and you measure *chart-presence* coverage: what share of
the rows the index will actually be computed over. A song that charted for forty weeks
contributes forty times as much to a weekly index as a one-week entry, and one-week entries
are precisely the obscure records least likely to be in MusicBrainz.

Reporting only the unweighted number would understate usable data, possibly by a lot, and
could kill index components that are in fact viable. The sampler therefore carries the
weight so both numbers come out of one pass of network probing.
"""

from __future__ import annotations

import datetime as dt

import polars as pl

from pipeline.audit import sampling


def chart_frame() -> pl.DataFrame:
    """Two decades. 'Long Runner' charts three weeks in the 1960s; everything else once."""
    rows = [
        ("1962-01-06", 1, "Long Runner", "Act A"),
        ("1962-01-13", 2, "Long Runner", "Act A"),
        ("1962-01-20", 3, "Long Runner", "Act A"),
        ("1963-05-04", 5, "One Week", "Act B"),
        ("1965-07-10", 9, "Another", "Act C"),
        ("1971-02-06", 4, "Seventies Song", "Act D"),
        ("1975-02-06", 7, "Seventies Two", "Act E"),
    ]
    return pl.DataFrame(
        {
            "date": [dt.date.fromisoformat(r[0]) for r in rows],
            "rank": [r[1] for r in rows],
            "title": [r[2] for r in rows],
            "artist": [r[3] for r in rows],
        }
    )


def test_one_row_per_distinct_track() -> None:
    """'Long Runner' charted three weeks but is one song to resolve. Probing it three times
    would waste three MusicBrainz requests and triple-count it in the coverage figure."""
    sample = sampling.stratify_by_decade(chart_frame(), per_decade=10, seed=1)
    titles = sorted(sample["title"].to_list())
    assert titles == ["Another", "Long Runner", "One Week", "Seventies Song", "Seventies Two"]


def test_carries_chart_weeks_as_a_weight() -> None:
    sample = sampling.stratify_by_decade(chart_frame(), per_decade=10, seed=1)
    weights = dict(zip(sample["title"].to_list(), sample["chart_weeks"].to_list(), strict=True))
    assert weights["Long Runner"] == 3
    assert weights["One Week"] == 1


def test_labels_each_track_with_its_decade() -> None:
    sample = sampling.stratify_by_decade(chart_frame(), per_decade=10, seed=1)
    decades = dict(zip(sample["title"].to_list(), sample["decade"].to_list(), strict=True))
    assert decades["Long Runner"] == 1960
    assert decades["Seventies Song"] == 1970


def test_uses_a_tracks_first_appearance_for_its_decade() -> None:
    """A song that charts across a decade boundary belongs to the decade it entered in.
    Assigning it twice would double-count it; assigning it by last appearance would drift
    hits toward the later decade."""
    frame = pl.DataFrame(
        {
            "date": [dt.date(1969, 12, 20), dt.date(1970, 1, 10)],
            "rank": [1, 2],
            "title": ["Straddler", "Straddler"],
            "artist": ["Act X", "Act X"],
        }
    )
    sample = sampling.stratify_by_decade(frame, per_decade=10, seed=1)
    assert sample.height == 1
    assert sample["decade"].item() == 1960


def test_caps_each_decade_independently() -> None:
    sample = sampling.stratify_by_decade(chart_frame(), per_decade=2, seed=7)
    counts = dict(sample.group_by("decade").len().iter_rows())
    assert counts[1960] == 2
    assert counts[1970] == 2


def test_takes_everything_when_a_decade_is_thin() -> None:
    """Early and current decades are partial — the Hot 100 starts in August 1958 and 2026 is
    in progress. Asking for more than exists must not error or silently pad."""
    sample = sampling.stratify_by_decade(chart_frame(), per_decade=99, seed=1)
    assert sample.height == 5


def test_is_reproducible_for_a_given_seed() -> None:
    """The audit is a published figure. It has to be re-runnable to the same sample, or the
    coverage number cannot be checked by anyone including us."""
    first = sampling.stratify_by_decade(chart_frame(), per_decade=2, seed=42)
    second = sampling.stratify_by_decade(chart_frame(), per_decade=2, seed=42)
    assert first.equals(second)


def test_different_seeds_can_give_different_samples() -> None:
    frame = chart_frame()
    samples = {
        tuple(sorted(sampling.stratify_by_decade(frame, per_decade=1, seed=s)["title"].to_list()))
        for s in range(12)
    }
    assert len(samples) > 1

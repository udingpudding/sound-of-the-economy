"""Turning probe verdicts into the coverage figures the audit publishes.

Two summary numbers per decade, and the gap between them is the point.

The unweighted rate treats every distinct song equally, so a one-week entry from 1963 counts
as much as a song that held the chart for a year. The weighted rate counts each song by its
weeks on chart, which is what the index is actually computed over. Obscure entries are both
the hardest to resolve and the least important, so the unweighted number is systematically
the pessimistic one. Publishing only it could retire index components that are perfectly
viable in practice.
"""

from __future__ import annotations

import polars as pl

from pipeline.audit import report


def verdicts() -> pl.DataFrame:
    """One decade. Two songs resolve, one does not — but the failure is a one-week entry
    while the successes charted 20 and 9 weeks."""
    return pl.DataFrame(
        {
            "decade": [1960, 1960, 1960],
            "artist": ["A", "B", "C"],
            "title": ["x", "y", "z"],
            "chart_weeks": [20, 9, 1],
            "mbid": ["mb-1", "mb-2", None],
            "has_ab_features": [True, False, False],
            "has_preview": [True, True, False],
            "has_lyrics": [True, True, False],
            "error": [None, None, None],
        },
        # Declared explicitly: an all-null column infers as Null dtype, which will not
        # vstack against the String column a real errored verdict produces.
        schema_overrides={"error": pl.String},
    )


def test_unweighted_rate_counts_songs_equally() -> None:
    row = report.summarise(verdicts()).row(by_predicate=pl.col("decade") == 1960, named=True)
    assert row["n"] == 3
    assert row["resolved"] == 2 / 3


def test_weighted_rate_counts_chart_presence() -> None:
    """29 of 30 chart-weeks are covered even though only 2 of 3 songs are."""
    row = report.summarise(verdicts()).row(by_predicate=pl.col("decade") == 1960, named=True)
    assert row["resolved_weighted"] == 29 / 30


def test_reports_each_feature_source_separately() -> None:
    """The index components fail independently: audio needs a preview, sentiment needs
    lyrics, and the AcousticBrainz models need a recording someone once analysed. A single
    blended 'coverage' number would hide which components are actually viable."""
    row = report.summarise(verdicts()).row(by_predicate=pl.col("decade") == 1960, named=True)
    assert row["ab_features"] == 1 / 3
    assert row["preview"] == 2 / 3
    assert row["lyrics"] == 2 / 3


def test_errored_probes_are_excluded_from_rates_not_counted_as_failures() -> None:
    """A timeout says nothing about whether the song is available. Counting it as a miss
    would let a flaky network quietly depress a published coverage figure."""
    frame = verdicts().vstack(
        pl.DataFrame(
            {
                "decade": [1960],
                "artist": ["D"],
                "title": ["w"],
                "chart_weeks": [50],
                "mbid": [None],
                "has_ab_features": [False],
                "has_preview": [False],
                "has_lyrics": [False],
                "error": ["RuntimeError: timeout"],
            }
        )
    )
    row = report.summarise(frame).row(by_predicate=pl.col("decade") == 1960, named=True)
    assert row["errors"] == 1
    assert row["n"] == 3
    assert row["resolved"] == 2 / 3


def test_adds_an_overall_row() -> None:
    frame = verdicts().vstack(verdicts().with_columns(pl.lit(1970).alias("decade").cast(pl.Int64)))
    summary = report.summarise(frame)
    assert summary["decade"].to_list() == [1960, 1970, -1]
    overall = summary.row(by_predicate=pl.col("decade") == -1, named=True)
    assert overall["n"] == 6


def test_a_decade_with_only_errors_reports_null_not_zero() -> None:
    """Zero would read as 'nothing is available in the 1950s'. Null reads as 'we did not
    find out', which is the truth and prevents the reader drawing a conclusion from it."""
    frame = pl.DataFrame(
        {
            "decade": [1950],
            "artist": ["A"],
            "title": ["x"],
            "chart_weeks": [4],
            "mbid": [None],
            "has_ab_features": [False],
            "has_preview": [False],
            "has_lyrics": [False],
            "error": ["RuntimeError: boom"],
        }
    )
    row = report.summarise(frame).row(by_predicate=pl.col("decade") == 1950, named=True)
    assert row["n"] == 0
    assert row["resolved"] is None

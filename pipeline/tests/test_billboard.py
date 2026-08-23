"""The Hot 100 parser.

The source is one 44 MB JSON array covering every weekly chart since 1958-08-04. It is the
only spine that reaches back far enough to see more than one recession, so the parser's job
is narrow and its correctness matters: turn the array into tidy rows without losing the
distinction between "did not chart last week" and "charted at position zero", which is a
distinction the null in ``last_week`` is carrying.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import polars as pl

from pipeline.archive.sources import billboard

FIXTURE = Path(__file__).parent / "fixtures" / "billboard_all_sample.json"


def sample() -> pl.DataFrame:
    return billboard.parse_all(FIXTURE.read_bytes())


def test_parses_one_row_per_chart_entry() -> None:
    frame = sample()
    assert frame.height == 6  # two weeks in the fixture, three entries each


def test_carries_chart_and_market_identity() -> None:
    frame = sample()
    assert frame["chart"].unique().to_list() == ["billboard_hot100"]
    assert frame["market"].unique().to_list() == ["US"]


def test_parses_dates_as_dates_not_strings() -> None:
    frame = sample()
    assert frame.schema["date"] == pl.Date
    assert frame["date"].min() == dt.date(1958, 8, 4)


def test_preserves_null_last_week_for_a_debut() -> None:
    """A debut has no previous position. Coercing that null to 0 would invent a song that
    was number zero last week, and weeks-on-chart analysis would silently inherit it."""
    frame = sample()
    debut = frame.filter(pl.col("title") == "Poor Little Fool")
    assert debut["last_week"].item() is None
    assert debut["weeks_on"].item() == 1


def test_keeps_rank_order_within_a_week() -> None:
    frame = sample().filter(pl.col("date") == dt.date(2020, 4, 11))
    assert frame["rank"].to_list() == [1, 2, 3]


def test_has_no_stream_counts() -> None:
    """Billboard publishes a rank, never a stream count. The column exists so the two
    spines share one schema, but it must be null rather than zero here — a zero would make
    the US spine look like a market where nobody listened to anything."""
    frame = sample()
    assert frame["streams"].null_count() == frame.height

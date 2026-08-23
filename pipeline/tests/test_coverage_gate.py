"""Cross-source agreement: does a component measure the same thing whoever supplied the chart?"""

from __future__ import annotations

import datetime as dt

import polars as pl
import pytest

from pipeline.analysis import coverage


def frame(rows: list[tuple[str, dt.date, float]]) -> pl.DataFrame:
    return pl.DataFrame(
        {"market": [r[0] for r in rows], "date": [r[1] for r in rows], "hhi": [r[2] for r in rows]}
    )


D1, D2, D3 = dt.date(2021, 1, 7), dt.date(2021, 1, 8), dt.date(2021, 1, 9)


def test_two_sources_reporting_the_same_numbers_agree_exactly() -> None:
    left = frame([("US", D1, 0.024), ("GB", D2, 0.031)])
    right = frame([("US", D1, 0.024), ("GB", D2, 0.031)])
    got = coverage.source_agreement(left, right, value="hhi")
    assert got.n == 2
    assert got.max_relative_difference == pytest.approx(0.0)
    assert got.within_one_percent == pytest.approx(1.0)


def test_only_the_same_market_on_the_same_day_is_compared() -> None:
    """Comparing a market's Monday against another market's Tuesday would manufacture a
    disagreement out of nothing, or hide one."""
    left = frame([("US", D1, 0.024), ("GB", D2, 0.031)])
    right = frame([("US", D1, 0.024), ("GB", D3, 0.099)])
    assert coverage.source_agreement(left, right, value="hhi").n == 1


def test_no_overlap_is_reported_as_no_overlap_rather_than_as_agreement() -> None:
    """The failure this guards against is real: an empty comparison yields a NaN correlation
    and a zero mean difference, which reads exactly like perfect agreement in a printed
    table. A gate that cannot tell 'identical' from 'never compared' is not a gate.
    """
    left = frame([("US", D1, 0.024)])
    right = frame([("GB", D2, 0.031)])
    got = coverage.source_agreement(left, right, value="hhi")
    assert got.n == 0
    assert got.correlation is None
    assert got.max_relative_difference is None
    assert not got.agrees


def test_a_real_disagreement_is_measured_relative_to_the_level() -> None:
    """HHI sits around 0.024, so an absolute difference of 0.001 is 4% — small as a number
    and large as a measurement."""
    left = frame([("US", D1, 0.025)])
    right = frame([("US", D1, 0.026)])
    got = coverage.source_agreement(left, right, value="hhi")
    assert got.max_relative_difference == pytest.approx(0.04)
    assert got.within_one_percent == pytest.approx(0.0)
    assert not got.agrees


def test_agreement_requires_every_compared_day_to_agree_not_just_the_average() -> None:
    """Two errors of opposite sign average to zero. A mean-difference test would pass this
    and a per-day test will not, which is the whole point of comparing days rather than
    means."""
    left = frame([("US", D1, 0.025), ("US", D2, 0.025)])
    right = frame([("US", D1, 0.030), ("US", D2, 0.020)])
    got = coverage.source_agreement(left, right, value="hhi")
    assert got.mean_relative_difference == pytest.approx(0.0)
    assert not got.agrees


def test_correlation_is_undefined_rather_than_nan_when_a_source_never_varies() -> None:
    """A constant series has no correlation, and numpy says so by returning NaN with a
    warning. NaN printed in a table reads as a number; None reads as what it is."""
    left = frame([("US", D1, 0.025), ("US", D2, 0.025)])
    right = frame([("US", D1, 0.025), ("US", D2, 0.025)])
    got = coverage.source_agreement(left, right, value="hhi")
    assert got.correlation is None
    assert got.agrees  # identical values still agree; only the correlation is undefined

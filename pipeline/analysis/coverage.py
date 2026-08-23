"""Does a component measure the same thing whoever supplied the chart?

This project's recurring failure mode is a discontinuity at a source boundary that imitates
a real trend, and it has produced four defects already: a matcher that dropped 24% of tracks
unevenly by country, a chart fallback anti-correlated with what it estimated, an archive that
stopped publishing stream counts, and a throttled API read as an empty market.
``docs/methodology.md`` therefore makes it a gate — a discontinuity at a source boundary is
the default explanation for any discontinuity until it is ruled out.

Ruling it out by eye is what this module replaces. Where two archives cover the same
market-day, a component computed from each is directly comparable, and agreement there is far
stronger evidence than the usual fallback of checking that the mean does not jump at the
boundary — that test cannot separate a measurement change from a real change that happens to
be gradual.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

#: A day counts as agreeing when the two sources are within this fraction of each other.
#: One per cent of an HHI around 0.024 is 2.4e-4, well below the 4.1e-3 within-market
#: standard deviation the panel identifies from, so a series passing this cannot carry a
#: source artefact large enough to matter.
TOLERANCE = 0.01


@dataclass(frozen=True, slots=True)
class Agreement:
    """How two sources compare on the days they both cover."""

    n: int
    markets: int
    correlation: float | None
    mean_relative_difference: float | None
    median_relative_difference: float | None
    max_relative_difference: float | None
    within_one_percent: float | None

    @property
    def agrees(self) -> bool:
        """Every compared day within tolerance, and there were days to compare.

        Both halves matter. An empty comparison produces a NaN correlation and a zero mean
        difference, which in a printed table is indistinguishable from perfect agreement —
        so "never compared" must never be able to report itself as "identical". And the test
        is per-day rather than on the average, because two errors of opposite sign average
        to zero.
        """
        return self.n > 0 and self.within_one_percent == 1.0


def source_agreement(left: pl.DataFrame, right: pl.DataFrame, *, value: str) -> Agreement:
    """Compare one component between two sources on the market-days both cover.

    The join is on market and date together: comparing one market's Monday against another's
    Tuesday would manufacture a disagreement out of nothing, or hide one.

    Differences are relative to the level, because these components are small numbers whose
    absolute differences are unreadable — HHI sits around 0.024, so an absolute gap of 0.001
    is a 4% measurement disagreement while looking like a rounding error.
    """
    keys = ["market", "date"]
    paired = (
        left.select([*keys, pl.col(value).alias("_left")])
        .join(right.select([*keys, pl.col(value).alias("_right")]), on=keys, how="inner")
        .drop_nulls(["_left", "_right"])
        .filter(pl.col("_left") != 0)
    )
    if paired.height == 0:
        return Agreement(0, 0, None, None, None, None, None)

    a = paired["_left"].to_numpy()
    b = paired["_right"].to_numpy()
    relative = (b - a) / a
    # A single pair, or a side that never moves, has no correlation to speak of; numpy would
    # return NaN with a warning, and NaN printed in a table reads as a number.
    varies = paired.height > 1 and a.std() > 0 and b.std() > 0
    correlation = float(np.corrcoef(a, b)[0, 1]) if varies else None
    return Agreement(
        n=paired.height,
        markets=paired["market"].n_unique(),
        correlation=correlation,
        mean_relative_difference=float(relative.mean()),
        median_relative_difference=float(np.median(relative)),
        max_relative_difference=float(np.abs(relative).max()),
        within_one_percent=float(np.mean(np.abs(relative) < TOLERANCE)),
    )

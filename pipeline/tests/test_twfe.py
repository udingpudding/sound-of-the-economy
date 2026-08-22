"""The two-way fixed-effects estimator, checked against panels with a known answer."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from pipeline.analysis import twfe


def synthetic(beta: float, n_markets: int = 20, n_weeks: int = 60, seed: int = 0) -> pl.DataFrame:
    """A panel built to a known coefficient, with real country and week effects in it."""
    rng = np.random.default_rng(seed)
    market_effect = rng.normal(0, 2.0, n_markets)
    week_effect = rng.normal(0, 1.5, n_weeks)
    rows = []
    for m in range(n_markets):
        for w in range(n_weeks):
            x = rng.normal(0, 1)
            y = market_effect[m] + week_effect[w] + beta * x + rng.normal(0, 0.5)
            rows.append({"market": f"M{m}", "week": w, "y": y, "x": x})
    return pl.DataFrame(rows)


def test_recovers_a_known_coefficient() -> None:
    result = twfe.estimate(synthetic(beta=0.75), outcome="y", covariate="x")
    assert result.coefficient == pytest.approx(0.75, abs=0.05)


def test_recovers_a_zero_coefficient_as_zero() -> None:
    """The null case matters more than the positive one here: this project expects a null,
    and an estimator that cannot return zero would manufacture a finding."""
    result = twfe.estimate(synthetic(beta=0.0), outcome="y", covariate="x")
    assert result.coefficient == pytest.approx(0.0, abs=0.05)
    assert result.confidence_interval[0] < 0 < result.confidence_interval[1]


def test_country_effects_are_absorbed_not_estimated() -> None:
    """Adding a constant to one market's outcome must not move the slope. Without country
    fixed effects "Brazilians like happier music" would load onto the covariate."""
    frame = synthetic(beta=0.5)
    shifted = frame.with_columns(
        pl.when(pl.col("market") == "M3").then(pl.col("y") + 100).otherwise(pl.col("y")).alias("y")
    )
    plain = twfe.estimate(frame, outcome="y", covariate="x").coefficient
    assert twfe.estimate(shifted, outcome="y", covariate="x").coefficient == pytest.approx(
        plain, abs=1e-8
    )


def test_week_effects_are_absorbed_not_estimated() -> None:
    """A worldwide hit lifts every market in the same week. Date effects absorb it; without
    them it would look like a common shock the covariate explains."""
    frame = synthetic(beta=0.5)
    shifted = frame.with_columns(
        pl.when(pl.col("week") == 7).then(pl.col("y") + 50).otherwise(pl.col("y")).alias("y")
    )
    plain = twfe.estimate(frame, outcome="y", covariate="x").coefficient
    assert twfe.estimate(shifted, outcome="y", covariate="x").coefficient == pytest.approx(
        plain, abs=1e-8
    )


def test_clustering_widens_the_interval_when_errors_are_correlated_within_country() -> None:
    """The reason SEs are clustered by country at all. If clustering did not widen this, it
    would not be doing anything, and the p-values would be too small."""
    rng = np.random.default_rng(3)
    rows = []
    for m in range(15):
        shock = rng.normal(0, 3.0)  # one persistent shock per country
        for w in range(50):
            x = rng.normal(0, 1)
            rows.append({"market": f"M{m}", "week": w, "y": shock + 0.4 * x, "x": x})
    frame = pl.DataFrame(rows)
    clustered = twfe.estimate(frame, outcome="y", covariate="x").standard_error
    naive = twfe.estimate(frame, outcome="y", covariate="x", cluster=False).standard_error
    assert clustered > naive


def test_rows_missing_the_covariate_are_dropped_not_imputed() -> None:
    frame = synthetic(beta=0.5).with_columns(
        pl.when(pl.col("week") < 3).then(None).otherwise(pl.col("x")).alias("x")
    )
    result = twfe.estimate(frame, outcome="y", covariate="x")
    assert result.n_observations == frame.filter(pl.col("x").is_not_null()).height


def test_a_permutation_of_the_covariate_estimates_near_zero() -> None:
    """The placebo gate from docs/methodology.md, in miniature: shuffle the covariate across
    markets and the effect must vanish. If it does not, the specification is wrong."""
    frame = synthetic(beta=0.8)
    placebo = twfe.permutation_test(frame, outcome="y", covariate="x", draws=200, seed=1)
    assert abs(placebo.mean_placebo_coefficient) < 0.05
    assert placebo.p_value < 0.05

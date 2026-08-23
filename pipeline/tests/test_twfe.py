"""The two-way fixed-effects estimator, checked against panels with a known answer."""

from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl
import pytest

from pipeline.analysis import twfe


def synthetic(
    beta: float,
    n_markets: int = 20,
    n_weeks: int = 60,
    seed: int = 0,
    stagger: bool = False,
    drop_frac: float = 0.0,
) -> pl.DataFrame:
    """A panel built to a known coefficient, with real country and week effects in it.

    `stagger` and `drop_frac` make it unbalanced, which is the shape that matters: alternating
    projections converge in a single pass on a balanced panel, so a balanced test cannot tell
    a correct implementation from a truncated one. The real panel runs from 44 usable weeks
    in one market to 475 in another.
    """
    rng = np.random.default_rng(seed)
    market_effect = rng.normal(0, 2.0, n_markets)
    week_effect = rng.normal(0, 1.5, n_weeks)
    rows = []
    for m in range(n_markets):
        first = (m * n_weeks // (2 * n_markets)) if stagger else 0
        for w in range(first, n_weeks):
            if drop_frac and rng.random() < drop_frac:
                continue
            x = rng.normal(0, 1)
            y = market_effect[m] + week_effect[w] + beta * x + rng.normal(0, 0.5)
            rows.append({"market": f"M{m}", "week": w, "y": y, "x": x})
    return pl.DataFrame(rows)


def dummy_reference(frame: pl.DataFrame) -> tuple[float, float]:
    """Brute-force two-way FE by explicit dummies, with a full cluster sandwich.

    Deliberately independent of the implementation: an explicit design matrix and a pinv,
    so that a bug in the alternating projections or in the degrees-of-freedom bookkeeping
    shows up as a disagreement rather than as two copies of the same mistake.
    """
    markets = sorted(frame["market"].unique().to_list())
    weeks = sorted(frame["week"].unique().to_list())
    market_index = {m: i for i, m in enumerate(markets)}
    week_index = {w: i for i, w in enumerate(weeks)}
    n = frame.height
    design = np.zeros((n, 1 + len(markets) + len(weeks) - 1))
    y = frame["y"].to_numpy().astype(float)
    for row, record in enumerate(frame.iter_rows(named=True)):
        design[row, 0] = record["x"]
        design[row, 1 + market_index[record["market"]]] = 1.0
        position = week_index[record["week"]]
        if position > 0:  # drop one week dummy for the collinearity
            design[row, 1 + len(markets) + position - 1] = 1.0
    inverse = np.linalg.pinv(design.T @ design)
    coefficients = inverse @ design.T @ y
    residuals = y - design @ coefficients
    rank = np.linalg.matrix_rank(design)

    codes = np.array([market_index[m] for m in frame["market"].to_list()])
    meat = np.zeros((design.shape[1], design.shape[1]))
    for cluster in range(len(markets)):
        rows_in = codes == cluster
        score = design[rows_in].T @ residuals[rows_in]
        meat += np.outer(score, score)
    correction = (len(markets) / (len(markets) - 1)) * ((n - 1) / (n - rank))
    covariance = correction * inverse @ meat @ inverse
    return float(coefficients[0]), float(np.sqrt(covariance[0, 0]))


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
    """The reason SEs are clustered by country at all.

    The error term is load-bearing and was once missing. Without it the country shock is
    absorbed exactly by the country fixed effect, the model fits perfectly, and both standard
    errors are pure rounding noise around 1e-17 — so the assertion passed by arithmetic
    accident and would have passed with clustering removed entirely.
    """
    rng = np.random.default_rng(3)
    rows = []
    for m in range(15):
        level = rng.normal(0, 3.0)
        error = 0.0
        x = rng.normal(0, 1)
        for w in range(50):
            # BOTH sides persistent within country. Clustering inflates the variance only
            # when the covariate is correlated within cluster as well as the error — with an
            # i.i.d. covariate the cluster scores barely differ from the naive ones. Real
            # unemployment is highly persistent within a country, so this is the honest DGP.
            x = 0.9 * x + rng.normal(0, 0.4)
            error = 0.8 * error + rng.normal(0, 1.0)
            rows.append({"market": f"M{m}", "week": w, "y": level + 0.4 * x + error, "x": x})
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


@pytest.mark.parametrize(
    ("stagger", "drop_frac"),
    [(False, 0.0), (True, 0.0), (False, 0.3), (True, 0.3)],
)
def test_matches_a_dummy_variable_reference(stagger: bool, drop_frac: float) -> None:
    """Both the coefficient AND the standard error, against an independent implementation.

    This is the test that has teeth. Without it, dropping the cluster correction, dropping
    the degrees-of-freedom collinearity term, using the wrong t distribution, or replacing
    the cluster sandwich with plain heteroskedasticity-robust errors all pass unnoticed.
    """
    frame = synthetic(beta=0.6, seed=11, stagger=stagger, drop_frac=drop_frac)
    result = twfe.estimate(frame, outcome="y", covariate="x")
    beta, error = dummy_reference(frame)
    assert result.coefficient == pytest.approx(beta, rel=1e-9)
    assert result.standard_error == pytest.approx(error, rel=1e-9)


def test_recovers_a_known_coefficient_on_an_unbalanced_panel() -> None:
    frame = synthetic(beta=0.75, stagger=True, drop_frac=0.25, seed=5)
    assert twfe.estimate(frame, outcome="y", covariate="x").coefficient == pytest.approx(
        0.75, abs=0.05
    )


def test_the_bootstrap_widens_the_interval_when_leverage_concentrates() -> None:
    """The reason the preregistration asks for it.

    Not an unconditional widening — on a tidy panel with even leverage the bootstrap
    critical value sits near the t one, and asserting otherwise would be asserting a
    superstition. It widens where the covariate's variance concentrates in a few clusters,
    which is exactly this study's panel: national unemployment swings ten points in Greece
    and one in Japan, so the nominal cluster count badly overstates the effective one.
    """
    rng = np.random.default_rng(7)
    rows = []
    for m in range(12):
        scale = 8.0 if m < 2 else 0.4  # two countries carry most of the variation
        for w in range(40):
            x = rng.normal(0, scale)
            rows.append({"market": f"M{m}", "week": w, "y": 0.3 * x + rng.normal(0, 1), "x": x})
    frame = pl.DataFrame(rows)
    result = twfe.estimate(frame, outcome="y", covariate="x", bootstrap=True, replications=999)
    width = result.confidence_interval[1] - result.confidence_interval[0]
    bootstrap_width = result.bootstrap_interval[1] - result.bootstrap_interval[0]
    assert bootstrap_width > width


def test_the_bootstrap_does_not_reject_when_there_is_nothing_to_find() -> None:
    frame = synthetic(beta=0.0, n_markets=12, n_weeks=40, seed=9)
    result = twfe.estimate(frame, outcome="y", covariate="x", bootstrap=True, replications=999)
    assert result.bootstrap_p_value > 0.10


def test_a_disconnected_panel_is_counted_as_two_components() -> None:
    """Two-way fixed effects lose one degree of freedom per component, not one overall."""
    rng = np.random.default_rng(2)
    rows = []
    for m in range(4):
        weeks = range(0, 20) if m < 2 else range(20, 40)
        for w in weeks:
            rows.append({"market": f"M{m}", "week": w, "y": rng.normal(), "x": rng.normal()})
    assert twfe.estimate(pl.DataFrame(rows), outcome="y", covariate="x").components == 2


def test_fixed_effects_that_cannot_absorb_raise_rather_than_returning_silently() -> None:
    """A half-swept vector returned quietly is a wrong answer with no warning attached."""
    rng = np.random.default_rng(4)
    rows = []
    for m in range(6):
        weeks = range(0, 22) if m < 3 else range(18, 40)  # two blocs sharing four weeks
        for w in weeks:
            rows.append({"market": f"M{m}", "week": w, "y": rng.normal(), "x": rng.normal()})
    frame = pl.DataFrame(rows)
    with pytest.raises(ValueError, match="did not absorb"):
        twfe.estimate(frame, outcome="y", covariate="x", _max_passes=3)


def test_benjamini_hochberg_leaves_a_single_p_value_alone() -> None:
    assert twfe.benjamini_hochberg([0.03]) == pytest.approx([0.03])


def test_the_smallest_p_value_is_scaled_by_the_number_of_tests() -> None:
    """The point of the correction: running three tests makes a 0.02 less impressive."""
    got = twfe.benjamini_hochberg([0.02, 0.50, 0.90])
    assert got[0] == pytest.approx(0.06)


def test_adjusted_p_values_never_decrease_with_the_raw_ones() -> None:
    """Step-up enforces monotonicity: a larger raw p can never adjust to a smaller one, which
    the naive per-rank formula does not guarantee on its own."""
    raw = [0.01, 0.04, 0.045, 0.9]
    got = twfe.benjamini_hochberg(raw)
    assert got == sorted(got)


def test_a_grid_of_nulls_stays_null_after_correction() -> None:
    got = twfe.benjamini_hochberg([0.68, 0.41, 0.77])
    assert min(got) > 0.05


def test_adjustment_never_exceeds_one() -> None:
    """p * n / rank can exceed 1 for a large p in a large grid; a p-value cannot."""
    assert max(twfe.benjamini_hochberg([0.9, 0.95, 0.99])) <= 1.0


def test_order_of_the_input_does_not_change_any_cell_s_answer() -> None:
    """Adjusted values are attached to cells, so a reordering that permuted them would
    silently mislabel which analysis was significant."""
    raw = [0.02, 0.50, 0.90]
    straight = twfe.benjamini_hochberg(raw)
    reversed_ = twfe.benjamini_hochberg(list(reversed(raw)))
    assert straight == pytest.approx(list(reversed(reversed_)))


def _panel_with_two_regressors(seed: int = 7) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    markets = [f"M{i}" for i in range(12)]
    weeks = [dt.date(2020, 1, 6) + dt.timedelta(weeks=w) for w in range(30)]
    rows = []
    for m_index, market in enumerate(markets):
        error = 0.0
        for w_index, week in enumerate(weeks):
            error = 0.6 * error + rng.normal(0, 0.5)
            a = rng.normal(0, 1) + 0.3 * m_index
            b = rng.normal(0, 1) - 0.2 * w_index
            y = 2.0 + 1.5 * a - 0.75 * b + 0.1 * m_index + 0.05 * w_index + error
            rows.append({"market": market, "week": week, "y": y, "a": a, "b": b})
    return pl.DataFrame(rows)


def test_multivariate_recovers_both_coefficients() -> None:
    got = twfe.estimate_many(_panel_with_two_regressors(), outcome="y", covariates=["a", "b"])
    assert got.coefficients["a"] == pytest.approx(1.5, abs=0.1)
    assert got.coefficients["b"] == pytest.approx(-0.75, abs=0.1)


def test_multivariate_with_one_covariate_matches_the_scalar_estimator() -> None:
    """The scalar path is the one with tests behind it, so the matrix path has to reproduce
    it exactly -- coefficient, standard error and cluster count -- or one of them is wrong."""
    frame = _panel_with_two_regressors()
    scalar = twfe.estimate(frame, outcome="y", covariate="a")
    matrix = twfe.estimate_many(frame, outcome="y", covariates=["a"])
    assert matrix.coefficients["a"] == pytest.approx(scalar.coefficient, rel=1e-9)
    assert matrix.standard_errors["a"] == pytest.approx(scalar.standard_error, rel=1e-9)
    assert matrix.n_clusters == scalar.n_clusters
    assert matrix.n_observations == scalar.n_observations


def test_a_collinear_regressor_is_refused_rather_than_silently_absorbed() -> None:
    """Event-time dummies are collinear with the fixed effects unless one is omitted. A
    pseudo-inverse would return an arbitrary split of the effect across the collinear columns
    and look perfectly healthy."""
    frame = _panel_with_two_regressors().with_columns((pl.col("a") * 2.0).alias("a_twice"))
    with pytest.raises(ValueError, match=r"collinear|rank"):
        twfe.estimate_many(frame, outcome="y", covariates=["a", "a_twice"])

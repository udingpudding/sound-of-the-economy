"""Two-way fixed-effects estimation, with cluster-robust and permutation inference.

The estimator behind the primary specification in `docs/methodology.md`:

    index[c,t] = alpha[c] + delta[t] + beta * X[c,t] + error

Country effects absorb "Brazilians like happier music". Week effects absorb worldwide hits
and global trends, which is what distinguishes this from the existing single-country
literature. Standard errors are clustered by country, because a country's weeks are not
independent draws.

Implemented on numpy rather than an econometrics package. The fixed effects are absorbed by
alternating projections (iterated demeaning), which is exact for this model and keeps the
dependency surface to what the rest of the pipeline already carries. The alternative was a
design matrix with several hundred dummy columns, which is also exact but wastes memory and
obscures what is being computed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

#: Alternating projections converge geometrically; this many passes puts the residual
#: dependence on the fixed effects far below any decimal place that gets reported.
DEMEAN_PASSES = 200
DEMEAN_TOLERANCE = 1e-12


@dataclass(frozen=True, slots=True)
class Estimate:
    """One coefficient and everything needed to judge it."""

    coefficient: float
    standard_error: float
    t_statistic: float
    p_value: float
    confidence_interval: tuple[float, float]
    n_observations: int
    n_clusters: int


@dataclass(frozen=True, slots=True)
class Placebo:
    """The permutation gate: what the estimator returns when the covariate cannot matter."""

    observed_coefficient: float
    mean_placebo_coefficient: float
    p_value: float
    draws: int


def _demean(values: np.ndarray, groups: list[np.ndarray]) -> np.ndarray:
    """Sweep out several sets of group means by alternating projections."""
    out = values.astype(np.float64).copy()
    for _ in range(DEMEAN_PASSES):
        before = out.copy()
        for codes in groups:
            counts = np.bincount(codes, minlength=codes.max() + 1)
            sums = np.bincount(codes, weights=out, minlength=codes.max() + 1)
            out -= np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)[codes]
        if np.max(np.abs(out - before)) < DEMEAN_TOLERANCE:
            break
    return out


def _codes(column: pl.Series) -> np.ndarray:
    return column.cast(pl.String).cast(pl.Categorical).to_physical().to_numpy().astype(np.int64)


def estimate(
    frame: pl.DataFrame,
    *,
    outcome: str,
    covariate: str,
    unit: str = "market",
    period: str = "week",
    cluster: bool = True,
) -> Estimate:
    """Fit the two-way fixed-effects model and return beta with cluster-robust inference.

    Rows missing the outcome or the covariate are dropped rather than imputed. An imputed
    macro rate is a fabricated observation, and in a panel this small a handful of them would
    move the coefficient.
    """
    usable = frame.filter(pl.col(outcome).is_not_null() & pl.col(covariate).is_not_null())
    if usable.height < 3:
        raise ValueError(f"only {usable.height} usable rows for {outcome} ~ {covariate}")

    unit_codes = _codes(usable[unit])
    period_codes = _codes(usable[period])
    groups = [unit_codes, period_codes]

    y = _demean(usable[outcome].to_numpy(), groups)
    x = _demean(usable[covariate].to_numpy(), groups)

    denominator = float(x @ x)
    if denominator <= 0:
        raise ValueError(f"{covariate} has no variation left after absorbing fixed effects")
    beta = float(x @ y) / denominator
    residuals = y - beta * x

    n = usable.height
    n_units = int(unit_codes.max()) + 1
    n_periods = int(period_codes.max()) + 1
    # One parameter for beta, plus the absorbed effects, minus one for the shared intercept.
    lost = 1 + n_units + n_periods - 1

    if cluster:
        n_clusters = n_units
        scores = np.bincount(unit_codes, weights=x * residuals, minlength=n_units)
        meat = float(scores @ scores)
        correction = (n_clusters / max(n_clusters - 1, 1)) * ((n - 1) / max(n - lost, 1))
        variance = correction * meat / (denominator**2)
        degrees_of_freedom = max(n_clusters - 1, 1)
    else:
        n_clusters = n_units
        sigma_squared = float(residuals @ residuals) / max(n - lost, 1)
        variance = sigma_squared / denominator
        degrees_of_freedom = max(n - lost, 1)

    standard_error = float(np.sqrt(max(variance, 0.0)))
    t_statistic = beta / standard_error if standard_error > 0 else float("inf")

    from scipy import stats

    p_value = float(2 * stats.t.sf(abs(t_statistic), degrees_of_freedom))
    critical = float(stats.t.ppf(0.975, degrees_of_freedom))
    interval = (beta - critical * standard_error, beta + critical * standard_error)

    return Estimate(
        coefficient=beta,
        standard_error=standard_error,
        t_statistic=t_statistic,
        p_value=p_value,
        confidence_interval=interval,
        n_observations=n,
        n_clusters=n_clusters,
    )


def permutation_test(
    frame: pl.DataFrame,
    *,
    outcome: str,
    covariate: str,
    unit: str = "market",
    period: str = "week",
    draws: int = 1000,
    seed: int = 20260822,
) -> Placebo:
    """Reassign each country's covariate series to another country, and re-estimate.

    Permuting whole country series rather than individual rows is deliberate: the covariate
    is strongly autocorrelated within a country, and shuffling rows would destroy that
    structure and produce a placebo distribution far too tight — which would make almost
    anything look significant.

    Two things are checked by this, and the second matters as much as the first. Whether the
    observed estimate is extreme against the distribution, and whether the distribution is
    centred near zero. A placebo distribution that is not centred near zero means the
    specification itself is producing an effect, and no result from it can be trusted.
    """
    usable = frame.filter(pl.col(outcome).is_not_null() & pl.col(covariate).is_not_null())
    observed = estimate(
        usable, outcome=outcome, covariate=covariate, unit=unit, period=period
    ).coefficient

    units = usable[unit].unique().sort().to_list()
    rng = np.random.default_rng(seed)
    placebos: list[float] = []
    for _ in range(draws):
        shuffled = list(units)
        rng.shuffle(shuffled)
        mapping = dict(zip(units, shuffled, strict=True))
        # Relabel which country each covariate series belongs to, keeping the outcome fixed.
        swapped = usable.with_columns(
            pl.col(unit).replace_strict(mapping, default=None).alias("_donor")
        )
        donor = usable.select(
            pl.col(unit).alias("_donor"), pl.col(period), pl.col(covariate).alias("_placebo")
        )
        joined = swapped.join(donor, on=["_donor", period], how="inner")
        if joined.height < 3:
            continue
        try:
            placebos.append(
                estimate(
                    joined, outcome=outcome, covariate="_placebo", unit=unit, period=period
                ).coefficient
            )
        except ValueError:
            continue

    array = np.array(placebos, dtype=np.float64)
    extreme = int(np.sum(np.abs(array) >= abs(observed)))
    p_value = (extreme + 1) / (array.size + 1) if array.size else float("nan")
    return Placebo(
        observed_coefficient=observed,
        mean_placebo_coefficient=float(array.mean()) if array.size else float("nan"),
        p_value=float(p_value),
        draws=int(array.size),
    )

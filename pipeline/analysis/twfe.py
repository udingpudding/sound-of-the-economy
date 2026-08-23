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
DEMEAN_PASSES = 5000
DEMEAN_TOLERANCE = 1e-12


#: Webb's six-point distribution. Preferred to Rademacher below about a dozen clusters,
#: where Rademacher's two points give only 2^G distinct bootstrap samples and the p-value
#: becomes coarse. This panel's effective cluster count is far below its nominal 37.
WEBB_WEIGHTS = np.array([-(1.5**0.5), -1.0, -(0.5**0.5), 0.5**0.5, 1.0, 1.5**0.5])

#: Replications for the wild cluster bootstrap, as preregistered.
BOOTSTRAP_REPLICATIONS = 9999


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
    components: int = 1
    bootstrap_p_value: float | None = None
    bootstrap_critical_value: float | None = None
    bootstrap_interval: tuple[float, float] | None = None
    bootstrap_replications: int = 0


@dataclass(frozen=True, slots=True)
class Placebo:
    """The permutation gate: what the estimator returns when the covariate cannot matter."""

    observed_coefficient: float
    mean_placebo_coefficient: float
    p_value: float
    draws: int


def _residual_dependence(values: np.ndarray, groups: list[np.ndarray]) -> float:
    """How much group structure is left — the quantity convergence actually cares about.

    The increment between passes is a proxy for this and a bad one: alternating projections
    can crawl, making successive passes nearly identical while the answer is still wrong.
    """
    worst = 0.0
    for codes in groups:
        counts = np.bincount(codes, minlength=codes.max() + 1)
        sums = np.bincount(codes, weights=values, minlength=codes.max() + 1)
        means = np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)
        worst = max(worst, float(np.max(np.abs(means))))
    return worst


def _demean(
    values: np.ndarray, groups: list[np.ndarray], max_passes: int = DEMEAN_PASSES
) -> np.ndarray:
    """Sweep out several sets of group means by alternating projections.

    Raises rather than returning a half-swept vector. Convergence speed depends on how well
    connected the unit-by-period graph is, and a panel of two market blocs sharing four weeks
    needs over a thousand passes — so exhausting the cap is a real possibility on some
    rebuild of this panel, and it must not be indistinguishable from success.
    """
    out = values.astype(np.float64).copy()
    for _ in range(max_passes):
        for codes in groups:
            counts = np.bincount(codes, minlength=codes.max() + 1)
            sums = np.bincount(codes, weights=out, minlength=codes.max() + 1)
            out -= np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)[codes]
        if _residual_dependence(out, groups) < DEMEAN_TOLERANCE:
            return out
    raise ValueError(
        f"fixed effects did not absorb in {max_passes} passes "
        f"(residual dependence {_residual_dependence(out, groups):.2e}). "
        "The panel is probably weakly connected across units and periods."
    )


def _components(unit_codes: np.ndarray, period_codes: np.ndarray) -> int:
    """Connected components of the unit-by-period graph.

    Two-way fixed effects lose one degree of freedom to collinearity per component, not one
    overall. Today's panel is a single component, so `1 + C + T - 1` is right — but a rebuild
    that splits it would make that formula wrong by exactly the number of extra components,
    and nothing would say so. A disconnected panel is also a fact about identification worth
    knowing: the coefficient is then identified only within blocs.
    """
    n_units = int(unit_codes.max()) + 1
    parent = list(range(n_units + int(period_codes.max()) + 1))

    def find(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for unit, period in zip(unit_codes, period_codes, strict=True):
        a, b = find(int(unit)), find(n_units + int(period))
        if a != b:
            parent[a] = b
    return len({find(node) for node in range(len(parent))})


def _codes(column: pl.Series) -> np.ndarray:
    return column.cast(pl.String).cast(pl.Categorical).to_physical().to_numpy().astype(np.int64)


def _cluster_variance(
    x: np.ndarray,
    residuals: np.ndarray,
    unit_codes: np.ndarray,
    n_units: int,
    denominator: float,
    n: int,
    lost: int,
) -> float:
    """CR1 cluster-robust variance of the slope, via the Frisch-Waugh scores."""
    scores = np.bincount(unit_codes, weights=x * residuals, minlength=n_units)
    meat = float(scores @ scores)
    correction = (n_units / max(n_units - 1, 1)) * ((n - 1) / max(n - lost, 1))
    return correction * meat / (denominator**2)


def _wild_cluster_bootstrap(
    x: np.ndarray,
    y: np.ndarray,
    unit_codes: np.ndarray,
    n_units: int,
    denominator: float,
    n: int,
    lost: int,
    observed_t: float,
    replications: int,
    seed: int,
) -> tuple[float, float]:
    """Restricted wild cluster bootstrap: the p-value and the critical value of |t|.

    Preregistered because cluster-robust t is unreliable at this cluster count — and the
    nominal count overstates the real one badly here. National unemployment swings ten points
    in Greece and one or two in Japan, so post-fixed-effect covariate variance concentrates:
    the top three countries carry well over half of it, leaving roughly seven effective
    clusters out of thirty-seven. Measured on this panel's own structure, cluster-t at a
    nominal 5% rejects about 9% of the time and its interval is some 17% too narrow. That is
    the difference between reporting a null and reporting a finding.

    Null-imposed ("restricted"): residuals are taken under beta = 0, which is the variant
    with the better size properties. Weights are drawn once per cluster, so the resampling
    respects the same dependence the clustering assumes.
    """
    rng = np.random.default_rng(seed)
    null_residuals = y  # restricted: y - 0 * x
    statistics = np.empty(replications, dtype=np.float64)
    for replication in range(replications):
        weights = rng.choice(WEBB_WEIGHTS, size=n_units)[unit_codes]
        y_star = null_residuals * weights
        beta_star = float(x @ y_star) / denominator
        residuals_star = y_star - beta_star * x
        variance_star = _cluster_variance(
            x, residuals_star, unit_codes, n_units, denominator, n, lost
        )
        error_star = float(np.sqrt(max(variance_star, 0.0)))
        statistics[replication] = beta_star / error_star if error_star > 0 else 0.0

    extreme = int(np.sum(np.abs(statistics) >= abs(observed_t)))
    p_value = (extreme + 1) / (replications + 1)
    critical = float(np.quantile(np.abs(statistics), 0.95))
    return float(p_value), critical


def estimate(
    frame: pl.DataFrame,
    *,
    outcome: str,
    covariate: str,
    unit: str = "market",
    period: str = "week",
    cluster: bool = True,
    bootstrap: bool = False,
    replications: int = BOOTSTRAP_REPLICATIONS,
    seed: int = 20260822,
    _max_passes: int = DEMEAN_PASSES,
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

    y = _demean(usable[outcome].to_numpy(), groups, _max_passes)
    x = _demean(usable[covariate].to_numpy(), groups, _max_passes)

    denominator = float(x @ x)
    if denominator <= 0:
        raise ValueError(f"{covariate} has no variation left after absorbing fixed effects")
    beta = float(x @ y) / denominator
    residuals = y - beta * x

    n = usable.height
    n_units = int(unit_codes.max()) + 1
    n_periods = int(period_codes.max()) + 1
    # One parameter for beta, plus the absorbed effects, minus one collinearity per connected
    # component of the unit-by-period graph.
    components = _components(unit_codes, period_codes)
    lost = 1 + n_units + n_periods - components

    if cluster:
        n_clusters = n_units
        variance = _cluster_variance(x, residuals, unit_codes, n_units, denominator, n, lost)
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

    bootstrap_p = bootstrap_critical = None
    bootstrap_interval = None
    if bootstrap and cluster:
        bootstrap_p, bootstrap_critical = _wild_cluster_bootstrap(
            x, y, unit_codes, n_units, denominator, n, lost, t_statistic, replications, seed
        )
        bootstrap_interval = (
            beta - bootstrap_critical * standard_error,
            beta + bootstrap_critical * standard_error,
        )

    return Estimate(
        coefficient=beta,
        standard_error=standard_error,
        t_statistic=t_statistic,
        p_value=p_value,
        confidence_interval=interval,
        n_observations=n,
        n_clusters=n_clusters,
        components=components,
        bootstrap_p_value=bootstrap_p,
        bootstrap_critical_value=bootstrap_critical,
        bootstrap_interval=bootstrap_interval,
        bootstrap_replications=replications if bootstrap and cluster else 0,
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


def benjamini_hochberg(p_values: list[float]) -> list[float]:
    """Step-up adjusted p-values for a grid of tests, in the input's own order.

    ``docs/methodology.md`` requires the secondary grid to be corrected across the whole grid.
    Adjusted p-values are returned rather than a reject/keep flag so the correction stays
    visible: on a small grid it is a small adjustment, and hiding it behind a boolean would
    make it look more decisive than it is.

    Two details the naive per-rank formula gets wrong. The running minimum enforces
    monotonicity — without it a larger raw p-value can adjust to a smaller one. And the cap at
    one matters because ``p * n / rank`` exceeds one routinely for large p-values in a grid of
    any size, and a p-value cannot.

    Order is preserved because each adjusted value is attached to the analysis it came from;
    returning them sorted would silently mislabel which cell was significant.
    """
    order = np.argsort(p_values)
    n = len(p_values)
    adjusted = [0.0] * n
    running = 1.0
    for rank in range(n - 1, -1, -1):
        index = int(order[rank])
        running = min(running, p_values[index] * n / (rank + 1))
        adjusted[index] = min(running, 1.0)
    return adjusted


@dataclass(frozen=True, slots=True)
class MultiEstimate:
    """Several coefficients from one fit, with cluster-robust standard errors."""

    coefficients: dict[str, float]
    standard_errors: dict[str, float]
    n_observations: int
    n_clusters: int
    components: int


def estimate_many(
    frame: pl.DataFrame,
    *,
    outcome: str,
    covariates: list[str],
    unit: str = "market",
    period: str = "week",
    _max_passes: int = DEMEAN_PASSES,
) -> MultiEstimate:
    """Two-way fixed effects with several regressors at once, CR1 clustered by unit.

    The event study needs this: its coefficients are a set of event-time dummies that must be
    fitted jointly, because they are not orthogonal to each other and fitting them one at a
    time would attribute each one's neighbours' effect to it.

    Rank is checked rather than worked around. Event-time dummies are collinear with the
    fixed effects unless the reference week is omitted, and a pseudo-inverse would answer
    anyway -- splitting the effect arbitrarily across the collinear columns and looking
    perfectly healthy while doing it.
    """
    columns = [outcome, *covariates]
    usable = frame
    for column in columns:
        usable = usable.filter(pl.col(column).is_not_null())
    if usable.height <= len(covariates) + 2:
        raise ValueError(f"only {usable.height} usable rows for {outcome} on {len(covariates)}")

    unit_codes = _codes(usable[unit])
    period_codes = _codes(usable[period])
    groups = [unit_codes, period_codes]

    y = _demean(usable[outcome].to_numpy(), groups, _max_passes)
    x = np.column_stack(
        [_demean(usable[name].to_numpy().astype(float), groups, _max_passes) for name in covariates]
    )

    gram = x.T @ x
    if np.linalg.matrix_rank(gram) < x.shape[1]:
        raise ValueError("regressors are collinear after absorbing the fixed effects")
    inverse = np.linalg.inv(gram)
    beta = inverse @ (x.T @ y)
    residuals = y - x @ beta

    n = usable.height
    n_units = int(unit_codes.max()) + 1
    n_periods = int(period_codes.max()) + 1
    components = _components(unit_codes, period_codes)
    lost = x.shape[1] + n_units + n_periods - components

    meat = np.zeros_like(gram)
    for cluster_index in range(n_units):
        rows = unit_codes == cluster_index
        if not np.any(rows):
            continue
        score = x[rows].T @ residuals[rows]
        meat += np.outer(score, score)
    scale = (n_units / max(n_units - 1, 1)) * ((n - 1) / max(n - lost, 1))
    covariance = inverse @ meat @ inverse * scale
    errors = np.sqrt(np.maximum(np.diag(covariance), 0.0))

    return MultiEstimate(
        coefficients={name: float(b) for name, b in zip(covariates, beta, strict=True)},
        standard_errors={name: float(e) for name, e in zip(covariates, errors, strict=True)},
        n_observations=n,
        n_clusters=n_units,
        components=components,
    )

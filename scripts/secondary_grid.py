"""The preregistered secondary grid, with Benjamini-Hochberg across the whole grid.

    uv run python scripts/secondary_grid.py

`docs/methodology.md` specifies a grid of secondary analyses, corrected across the whole
grid, and says in terms that **the grid maximum is never the headline**. This runs the cells
the current data can support honestly and reports every one of them.

What is not here, and why:

- **Component 1 (tempo) as an outcome.** Needs the audio crawl at panel scale — 156k tracks,
  deferred. Nothing in the panel carries tempo.
- **Consumer confidence as a covariate.** Not wired to any source.
- **The long US spine and the event studies.** Both are their own analyses, not cells of this
  grid; the spine needs Newey-West and two-directional Granger, the event study needs OxCGRT.

Component 5 (catalog share) enters only from 2023 and only on equal-weighted market-days.
Both restrictions are the coverage gate, not taste. Before 2023 the release date is supplied
by a fallback that calls 96.9% of catalog rows new — anti-correlated with what it estimates —
and `catalog_reliable` does not separate that case, because its third clause fires eighteen
months after a market opens regardless of where the dates came from. And the weighting
switches with the source: 15 markets carry both regimes in 2023+, whose mean catalog shares
differ by 23%, so mixing them inside one market would be a change of instrument wearing the
clothes of a change in listening.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import polars as pl

from pipeline.analysis import panel as analysis_panel
from pipeline.analysis import twfe

ROOT = Path(__file__).resolve().parent.parent
PUBLIC = ROOT / "data" / "public"
NORMALIZED = ROOT / "data" / "normalized"
OUT = ROOT / "docs" / "secondary.md"

CATALOG_FROM = 2023
PLACEBO_DRAWS = 1000


@dataclass(frozen=True, slots=True)
class Cell:
    label: str
    outcome: str
    covariate: str
    note: str
    estimate: twfe.Estimate
    placebo_mean: float
    placebo_p: float


def catalog_panel(full: pl.DataFrame) -> pl.DataFrame:
    """The preregistered panel, with catalog share restricted to the days it can be trusted on.

    The restriction is applied to the *component*, not to the panel. The preregistration
    defines the panel as markets with at least 104 weeks of **chart** coverage, and rebuilding
    it from the trustworthy catalog days alone would redefine that — the trustworthy window is
    at most 83 weeks long, so every market would drop out and the cell would be unrunnable for
    a reason that has nothing to do with the hypothesis. Instead the panel stands as
    preregistered and catalog share is null wherever gate 2 disqualifies it.
    """
    components = pl.read_parquet(PUBLIC / "components.parquet").filter(
        (pl.col("date").dt.year() >= CATALOG_FROM) & (pl.col("catalog_weighting") == "equal")
    )
    weekly = analysis_panel.require_days(
        analysis_panel.apply_window(
            analysis_panel.to_weekly(components), last_complete=components["date"].max()
        )
    ).select("market", "week", pl.col("catalog_share").alias("_trusted"))
    return (
        full.drop("catalog_share")
        .join(weekly, on=["market", "week"], how="left")
        .rename({"_trusted": "catalog_share"})
    )


def run(label: str, frame: pl.DataFrame, outcome: str, covariate: str, note: str) -> Cell:
    estimate = twfe.estimate(frame, outcome=outcome, covariate=covariate, bootstrap=True)
    placebo = twfe.permutation_test(
        frame, outcome=outcome, covariate=covariate, draws=PLACEBO_DRAWS
    )
    return Cell(
        label, outcome, covariate, note, estimate, placebo.mean_placebo_coefficient, placebo.p_value
    )


def main() -> None:
    full = pl.read_parquet(PUBLIC / "panel.parquet")
    catalog = catalog_panel(full)
    trusted = catalog.drop_nulls("catalog_share")
    print(
        f"catalog cells run on {trusted.height} market-weeks across "
        f"{trusted['market'].n_unique()} markets"
    )

    cells = [
        run(
            "concentration on FX",
            full,
            "hhi",
            "fx_log_change",
            "full window; HHI is the same measurement the primary uses",
        ),
        run(
            "catalog share on unemployment",
            catalog,
            "catalog_share",
            "unemployment_rate",
            f"{CATALOG_FROM}+ and equal-weighted days only",
        ),
        run(
            "catalog share on FX",
            catalog,
            "catalog_share",
            "fx_log_change",
            f"{CATALOG_FROM}+ and equal-weighted days only",
        ),
    ]
    adjusted = twfe.benjamini_hochberg([c.estimate.bootstrap_p_value for c in cells])
    write(cells, adjusted)
    print(f"wrote {OUT}")


def write(cells: list[Cell], adjusted: list[float]) -> None:
    lines: list[str] = []
    add = lines.append
    add("# Secondary analyses")
    add("")
    add("Generated by `scripts/secondary_grid.py`. Preregistered in `docs/methodology.md`,")
    add("which says in terms that **the grid maximum is never the headline**. The headline is")
    add("in `docs/results.md` and it is a null.")
    add("")
    add("Every cell run is reported. p-values are from the restricted wild cluster bootstrap,")
    add("as in the primary, and adjusted by Benjamini-Hochberg across the whole grid.")
    add("")
    add("| cell | n | markets | β | bootstrap p | BH-adjusted | 95% interval |")
    add("|---|---:|---:|---:|---:|---:|---|")
    for cell, adj in zip(cells, adjusted, strict=True):
        e = cell.estimate
        lo, hi = e.bootstrap_interval
        add(
            f"| {cell.label} | {e.n_observations:,} | {e.n_clusters} | {e.coefficient:+.3e} "
            f"| {e.bootstrap_p_value:.3f} | {adj:.3f} | [{lo:+.2e}, {hi:+.2e}] |"
        )
    add("")
    significant = [c for c, a in zip(cells, adjusted, strict=True) if a < 0.05]
    if significant:
        add(f"**{len(significant)} cell(s) survive correction.** Per the preregistration, this is")
        add("an exploratory finding requiring replication, in those words, and not a headline.")
    else:
        add("**No cell survives correction**, and none comes close. Together with the primary")
        add("null this is a consistent picture rather than a disappointing one: chart behaviour")
        add("in this panel does not move detectably with these macro covariates.")
    add("")
    add("## Placebo, per cell")
    add("")
    add("The permutation gate from `docs/methodology.md`: a distribution not centred near zero")
    add("means the specification produces the effect rather than the data.")
    add("")
    add("| cell | mean placebo β | as a share of the cell's SE | permutation p |")
    add("|---|---:|---:|---:|")
    for cell in cells:
        share = abs(cell.placebo_mean) / cell.estimate.standard_error
        add(f"| {cell.label} | {cell.placebo_mean:+.2e} | {share:.1%} | {cell.placebo_p:.3f} |")
    add("")
    add("## What each cell is, and what it is restricted to")
    add("")
    for cell in cells:
        add(f"- **{cell.label}** — `{cell.outcome}` on `{cell.covariate}`. {cell.note}.")
    add("")
    add("## Cells not run")
    add("")
    add("- **Tempo as an outcome.** Component 1 needs the audio crawl at panel scale (156k")
    add("  tracks, deferred); nothing in the panel carries tempo.")
    add("- **Consumer confidence as a covariate.** Not wired to any source.")
    add("- **The long US spine and the COVID event studies.** Preregistered, but each is its")
    add("  own analysis rather than a cell of this grid — the spine needs Newey-West errors and")
    add("  Granger causality tested in both directions, the event study needs OxCGRT.")
    add("")
    OUT.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()

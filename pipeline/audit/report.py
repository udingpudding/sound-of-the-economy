"""Coverage figures, and the document that publishes them.

The summary deliberately reports two rates for everything. See
``pipeline/tests/test_report.py`` for why the gap between them matters more than either
number alone.
"""

from __future__ import annotations

import polars as pl

#: Sentinel decade for the all-decades row. -1 rather than None so the column stays a
#: plain integer and sorts predictably.
OVERALL = -1

_FLAGS = {
    "resolved": pl.col("mbid").is_not_null(),
    "ab_features": pl.col("has_ab_features"),
    "preview": pl.col("has_preview"),
    "lyrics": pl.col("has_lyrics"),
}


def _aggregations() -> list[pl.Expr]:
    exprs: list[pl.Expr] = [pl.len().alias("n")]
    for name, flag in _FLAGS.items():
        exprs.append(flag.mean().alias(name))
        # Weighted by weeks on chart: what share of the rows the index is computed over is
        # actually covered, as opposed to what share of distinct songs.
        exprs.append(
            (
                (flag.cast(pl.Float64) * pl.col("chart_weeks")).sum() / pl.col("chart_weeks").sum()
            ).alias(f"{name}_weighted")
        )
    return exprs


def summarise(verdicts: pl.DataFrame) -> pl.DataFrame:
    """Coverage rates per decade, plus an overall row.

    Probes that errored are counted in ``errors`` and excluded from every rate. A transport
    failure is a fact about the network, not about the song, and folding it into the
    denominator would let a bad afternoon depress a published figure.
    """
    # The decade column's width varies with how the frame was built (a group_by derives
    # Int32, a literal frame Int64), and polars will not concat across the two. Pin every
    # sentinel to whatever this frame actually uses.
    decade_dtype = verdicts.schema["decade"]

    errors = (
        verdicts.filter(pl.col("error").is_not_null())
        .group_by("decade")
        .agg(pl.len().alias("errors"))
    )
    clean = verdicts.filter(pl.col("error").is_null())

    per_decade = clean.group_by("decade").agg(_aggregations())
    overall = clean.select(_aggregations()).with_columns(
        pl.lit(OVERALL).cast(decade_dtype).alias("decade")
    )
    overall_errors = pl.DataFrame(
        {"decade": [OVERALL], "errors": [verdicts.filter(pl.col("error").is_not_null()).height]},
        schema={"decade": decade_dtype, "errors": pl.UInt32},
    )

    # Decades where every probe errored vanish from `clean` entirely. They are restored here
    # with n=0 and null rates, so the report can say "not established" rather than "zero" —
    # a zero would read as a finding about the music.
    all_decades = pl.concat(
        [
            verdicts.select("decade").unique(),
            pl.DataFrame({"decade": [OVERALL]}, schema={"decade": decade_dtype}),
        ]
    )

    return (
        all_decades.join(pl.concat([per_decade, overall], how="diagonal"), on="decade", how="left")
        .join(pl.concat([errors, overall_errors], how="diagonal"), on="decade", how="left")
        .with_columns(
            pl.col("n").fill_null(0),
            pl.col("errors").fill_null(0),
        )
        .sort("decade")
        # OVERALL is -1 and would sort first; move it to the end where a total belongs.
        .pipe(
            lambda f: pl.concat(
                [f.filter(pl.col("decade") != OVERALL), f.filter(pl.col("decade") == OVERALL)]
            )
        )
    )


def _pct(value: float | None) -> str:
    """Render a rate, distinguishing 'we did not find out' from 'none'."""
    return "—" if value is None else f"{value * 100:.0f}%"


def render_coverage_table(summary: pl.DataFrame) -> str:
    """Coverage by decade as a markdown table, unweighted beside chart-weighted."""
    header = (
        "| Decade | Songs | Resolved | Resolved (wtd) | AB features | AB (wtd) "
        "| Preview | Preview (wtd) | Lyrics | Lyrics (wtd) | Errors |\n"
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n"
    )
    lines = []
    for row in summary.iter_rows(named=True):
        label = "**All**" if row["decade"] == OVERALL else f"{row['decade']}s"
        lines.append(
            f"| {label} | {row['n']} | {_pct(row['resolved'])} | {_pct(row['resolved_weighted'])} "
            f"| {_pct(row['ab_features'])} | {_pct(row['ab_features_weighted'])} "
            f"| {_pct(row['preview'])} | {_pct(row['preview_weighted'])} "
            f"| {_pct(row['lyrics'])} | {_pct(row['lyrics_weighted'])} | {row['errors']} |"
        )
    return header + "\n".join(lines) + "\n"


def render_wayback_table(wayback: pl.DataFrame) -> str:
    """Archive snapshot density per market, with the years spelled out."""
    import json

    header = "| Market | Captured days 2021– | By year | Usable for |\n|---|---:|---|---|\n"
    lines = []
    for row in sorted(wayback.iter_rows(named=True), key=lambda r: -r["total_days"]):
        if not row["reachable"]:
            verdict = f"unknown — {row['detail']}"
        elif row["total_days"] == 0:
            verdict = "nothing archived"
        else:
            # Roughly 52 captures a year is one a week; below ~26 a weekly series has more
            # holes than observations.
            per_year = row["total_days"] / 5.5
            verdict = (
                "weekly panel"
                if per_year >= 45
                else "fortnightly at best"
                if per_year >= 22
                else "too sparse"
            )
        years = json.loads(row["days_by_year"]) if row["days_by_year"] else {}
        spread = ", ".join(f"{y}: {n}" for y, n in years.items()) or "—"
        lines.append(f"| `{row['market']}` | {row['total_days']} | {spread} | {verdict} |")
    return header + "\n".join(lines) + "\n"


def distil_resolution(verdicts: pl.DataFrame) -> pl.DataFrame:
    """The committed artefact: identity mappings worth keeping, without the payloads.

    This is what makes the nine-hour MusicBrainz crawl survivable. The raw responses stay
    on the machine that fetched them; this table is small enough to live in git and is the
    only part anyone downstream needs.
    """
    return verdicts.select(
        "artist",
        "title",
        "decade",
        "chart_weeks",
        "mbid",
        "isrc",
        "has_ab_features",
        "has_preview",
        "has_lyrics",
    ).sort("artist", "title")

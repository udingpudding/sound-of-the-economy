"""Score the constant-Q chroma's mode calls against Spotify, on the committed corpus.

    uv run python scripts/mode_recalibration_report.py

Reads the crawl written by `scripts/recalibrate_mode.py` and reports the same statistics
`scripts/calibration_experiment.py` reports for the two earlier chroma versions, so the three
are directly comparable.

The split is the one assigned by hash before any of this existed. `select` says whether the
fix changed anything; `validate` is spent once and reported whatever it says. Both are
printed together because reporting only the better one is the failure this structure exists
to prevent.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "data" / "public" / "calibration_corpus.parquet"
CRAWL = ROOT / "data" / "normalized" / "audio_features_constantq.parquet"


def scores(spotify_major: np.ndarray, ours_major: np.ndarray) -> dict[str, float]:
    tp = int((spotify_major & ours_major).sum())
    tn = int((~spotify_major & ~ours_major).sum())
    fp = int((~spotify_major & ours_major).sum())
    fn = int((spotify_major & ~ours_major).sum())
    major = tp / max(tp + fn, 1)
    minor = tn / max(tn + fp, 1)
    denominator = np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))) or 1.0
    return {
        "n": tp + tn + fp + fn,
        "agreement": (tp + tn) / max(tp + tn + fp + fn, 1),
        "major_recall": major,
        "minor_recall": minor,
        "balanced": (major + minor) / 2,
        "mcc": (tp * tn - fp * fn) / denominator,
    }


def report(label: str, frame: pl.DataFrame, column: str) -> None:
    subset = frame.drop_nulls([column, "spotify_mode"])
    if subset.height == 0:
        print(f"  {label:<34} no rows")
        return
    got = scores(
        subset["spotify_mode"].to_numpy().astype(bool),
        (subset[column].to_numpy() == "major"),
    )
    print(
        f"  {label:<34}{got['n']:>5}{got['agreement']:>11.1%}{got['major_recall']:>10.1%}"
        f"{got['minor_recall']:>10.1%}{got['balanced']:>11.1%}{got['mcc']:>+8.2f}"
    )


def main() -> None:
    corpus = pl.read_parquet(CORPUS)
    crawl = pl.read_parquet(CRAWL).filter(pl.col("status") == "ok")
    joined = corpus.join(
        crawl.select("track_key", pl.col("mode").alias("mode_constant_q")),
        on="track_key",
        how="left",
    )
    resolved = joined.drop_nulls("mode_constant_q").height
    print(
        f"corpus {corpus.height} tracks; {crawl.height} re-probed successfully; "
        f"{resolved} matched back\n"
    )
    header = (
        f"  {'':<34}{'n':>5}{'agreement':>11}{'major':>10}{'minor':>10}{'balanced':>11}{'mcc':>8}"
    )

    for split in ("select", "validate"):
        print(f"{split}:")
        print(header)
        frame = joined.filter(pl.col("split") == split)
        report("chroma before task 2", frame, "mode_before")
        report("chroma after task 2", frame, "mode_after")
        report("constant-Q semitone filters", frame, "mode_constant_q")
        print()

    print("out-of-sample cohort (newly-resolvable):")
    print(header)
    fresh = joined.filter(pl.col("cohort") == "newly-resolvable")
    report("chroma before task 2", fresh, "mode_before")
    report("chroma after task 2", fresh, "mode_after")
    report("constant-Q semitone filters", fresh, "mode_constant_q")
    print()
    majority = joined.drop_nulls("mode_constant_q")["spotify_mode"].mean()
    print(f"constant-'major' baseline on the matched rows: {majority:.1%}")


if __name__ == "__main__":
    main()

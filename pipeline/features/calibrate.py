"""Measure the audio extractor against Spotify's own track features.

The calibration set is a join of two files on ``spotify_track_id``:

- ``data/normalized/audio_features.parquet`` — our extraction, filtered to ``status ==
  "ok"``. Column ``tempo_bpm``.
- ``data/normalized/track_features.parquet`` — Spotify's own figures. Column ``tempo``,
  non-null only for tracks in the 2023-2025 window, which is why the join is small even
  though the audio crawl runs over the whole panel.

This module only measures; it does not fix anything. ``pipeline/features/audio.py`` is what
the numbers reported here are numbers *about*. Kept separate from the crawl (``crawl_audio.
py``) and from the CLI so both the crawl and the ``pipeline calibrate`` command can call
one function and get back a value rather than parsed stdout.

This join is small — it is bounded by how many tracks OUR crawl has extracted, not by how
much ground truth exists (23,578 panel tracks carry a Spotify tempo). ``docs/calibration.md``
no longer reports its numbers as results for that reason: it uses a purpose-built 196-track
corpus instead, committed at ``data/public/calibration_corpus.parquet``. What this module
scores is the production extraction, which is a different and smaller thing.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from pipeline import paths

DEFAULT_AUDIO_FEATURES = paths.NORMALIZED / "audio_features.parquet"
DEFAULT_TRACK_FEATURES = paths.NORMALIZED / "track_features.parquet"

#: Tolerance for calling a ratio "exactly half or double" rather than a generic miss. Wide
#: enough to catch a genuine octave error (exact up to frame quantisation), tight enough
#: that a merely-wrong-by-13%-reading doesn't count as an octave error it isn't.
OCTAVE_TOLERANCE = 0.02

#: A reading counts as agreeing with Spotify's if it is within this fraction of it.
AGREEMENT_TOLERANCE = 0.05


@dataclass(frozen=True, slots=True)
class TempoCalibration:
    """Tempo agreement between our extraction and Spotify's ``tempo``."""

    n: int
    raw_correlation: float
    within_5pct: float
    half_or_double_share: float
    neither_share: float
    octave_folded_correlation: float


@dataclass(frozen=True, slots=True)
class ModeCalibration:
    """Mode agreement between our extraction and Spotify's ``mode`` (1 = major, 0 = minor)."""

    n: int
    agreement: float
    baseline_majority_share: float
    our_major_share: float
    spotify_major_share: float


@dataclass(frozen=True, slots=True)
class EnergyCalibration:
    """How our amplitude-based measures relate to Spotify's energy and loudness."""

    n: int
    rms_vs_energy_correlation: float
    loudness_correlation: float


@dataclass(frozen=True, slots=True)
class CalibrationReport:
    """Everything ``docs/calibration.md`` reports, from one join."""

    tempo: TempoCalibration
    mode: ModeCalibration
    energy: EnergyCalibration


def calibration_set(
    audio_features_path: Path | str = DEFAULT_AUDIO_FEATURES,
    track_features_path: Path | str = DEFAULT_TRACK_FEATURES,
) -> pl.DataFrame:
    """The rows usable for calibration: our successful extractions joined to the Spotify
    tracks that carry the 2023-2025 feature set, on ``spotify_track_id``."""
    audio = pl.read_parquet(audio_features_path).filter(pl.col("status") == "ok")
    spotify = pl.read_parquet(track_features_path).filter(pl.col("tempo").is_not_null())
    return audio.join(spotify, on="spotify_track_id", how="inner", suffix="_spotify")


def _correlation(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 2 or np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def calibrate_tempo(joined: pl.DataFrame) -> TempoCalibration:
    """Compare ``tempo_bpm`` (ours) against ``tempo`` (Spotify's).

    ``within_5pct``, ``half_or_double_share`` and ``neither_share`` partition the sample
    three ways and sum to 1: an agreeing reading, a clean octave error, or neither. The
    octave-folded correlation answers "is the periodicity right, independent of which
    multiple of it got reported" — the diagnostic that showed the old prior-based selector
    was finding the right periodicity but picking the wrong multiple of it.
    """
    ours = joined["tempo_bpm"].to_numpy().astype(np.float64)
    theirs = joined["tempo"].to_numpy().astype(np.float64)
    valid = ~np.isnan(ours) & ~np.isnan(theirs) & (theirs > 0)
    ours, theirs = ours[valid], theirs[valid]
    n = int(ours.size)

    if n == 0:
        nan = float("nan")
        return TempoCalibration(
            n=0,
            raw_correlation=nan,
            within_5pct=nan,
            half_or_double_share=nan,
            neither_share=nan,
            octave_folded_correlation=nan,
        )

    ratio = ours / theirs
    within_5pct = np.abs(ratio - 1.0) <= AGREEMENT_TOLERANCE
    half_or_double = (
        (np.abs(ratio - 2.0) <= OCTAVE_TOLERANCE) | (np.abs(ratio - 0.5) <= OCTAVE_TOLERANCE)
    ) & ~within_5pct
    neither = ~within_5pct & ~half_or_double

    octave_shift = np.round(np.log2(ratio))
    folded = ours / (2.0**octave_shift)

    return TempoCalibration(
        n=n,
        raw_correlation=_correlation(ours, theirs),
        within_5pct=float(within_5pct.mean()),
        half_or_double_share=float(half_or_double.mean()),
        neither_share=float(neither.mean()),
        octave_folded_correlation=_correlation(folded, theirs),
    )


def calibrate_mode(joined: pl.DataFrame) -> ModeCalibration:
    """Compare our ``mode`` ("major"/"minor") against Spotify's ``mode`` (1/0)."""
    columns = joined.columns
    mode_col = "mode_spotify" if "mode_spotify" in columns else "mode"
    frame = joined.select(
        pl.col("mode").alias("ours"),
        pl.col(mode_col).alias("theirs"),
    ).filter(pl.col("ours").is_not_null() & pl.col("theirs").is_not_null())

    n = frame.height
    if n == 0:
        nan = float("nan")
        return ModeCalibration(
            n=0,
            agreement=nan,
            baseline_majority_share=nan,
            our_major_share=nan,
            spotify_major_share=nan,
        )

    our_major = frame["ours"] == "major"
    their_major = frame["theirs"] == 1
    agreement = float((our_major == their_major).sum() / n)
    spotify_major_share = float(their_major.sum() / n)
    baseline = max(spotify_major_share, 1 - spotify_major_share)

    return ModeCalibration(
        n=n,
        agreement=agreement,
        baseline_majority_share=baseline,
        our_major_share=float(our_major.sum() / n),
        spotify_major_share=spotify_major_share,
    )


def calibrate_energy(joined: pl.DataFrame) -> EnergyCalibration:
    """Compare our amplitude measures against Spotify's ``energy`` and ``loudness``."""
    rms = joined["rms_energy"].to_numpy().astype(np.float64)
    energy = joined["energy"].to_numpy().astype(np.float64)
    ours_db = joined["loudness_db"].to_numpy().astype(np.float64)
    their_db = joined["loudness"].to_numpy().astype(np.float64)

    rms_valid = ~np.isnan(rms) & ~np.isnan(energy)
    db_valid = ~np.isnan(ours_db) & ~np.isnan(their_db)

    return EnergyCalibration(
        n=int(db_valid.sum()),
        rms_vs_energy_correlation=_correlation(rms[rms_valid], energy[rms_valid]),
        loudness_correlation=_correlation(ours_db[db_valid], their_db[db_valid]),
    )


def calibrate(
    audio_features_path: Path | str = DEFAULT_AUDIO_FEATURES,
    track_features_path: Path | str = DEFAULT_TRACK_FEATURES,
) -> CalibrationReport:
    """Run the full calibration and return every component's statistics.

    Signature is deliberately just two optional paths in, one dataclass out, so a later CLI
    command can call it directly and print (or serialise) whatever it returns.
    """
    joined = calibration_set(audio_features_path, track_features_path)
    return CalibrationReport(
        tempo=calibrate_tempo(joined),
        mode=calibrate_mode(joined),
        energy=calibrate_energy(joined),
    )


if __name__ == "__main__":
    import json
    from dataclasses import asdict

    print(json.dumps(asdict(calibrate()), indent=2))

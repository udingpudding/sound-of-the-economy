"""Calibration of the audio extractor against Spotify's own track features.

The calibration set is a join of two files on ``spotify_track_id``: our extraction, filtered
to ``status == "ok"``, against Spotify's own figures, non-null only for tracks in the
2023-2025 window. These tests exercise the statistics on small synthetic frames with known
answers, and separately that the join and filters are applied correctly. Nothing here
asserts against the live join: background crawls keep appending rows and a unit test must not
be a moving target. Note that the figures in ``docs/calibration.md`` do NOT come from this
join — they come from a purpose-built 196-track corpus, committed at
``data/public/calibration_corpus.parquet``.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from pipeline.features import calibrate


def _joined(tempo_bpm: list[float], tempo: list[float]) -> pl.DataFrame:
    return pl.DataFrame({"tempo_bpm": tempo_bpm, "tempo": tempo})


def test_calibrate_tempo_perfect_agreement_scores_one() -> None:
    values = [90.0, 110.0, 128.0, 140.0, 160.0]
    result = calibrate.calibrate_tempo(_joined(values, values))
    assert result.n == 5
    assert result.raw_correlation == pytest.approx(1.0, abs=1e-6)
    assert result.within_5pct == pytest.approx(1.0, abs=1e-6)


def test_calibrate_tempo_octave_error_hurts_raw_but_folds_out() -> None:
    """Doubling every reading keeps the linear relationship perfectly monotonic in ratio
    terms but should still fold to a correlation of 1 once octave-normalised, and should be
    classified as a half-or-double error rather than 'neither'."""
    theirs = [80.0, 100.0, 120.0, 140.0, 160.0]
    ours = [v * 2 for v in theirs]
    result = calibrate.calibrate_tempo(_joined(ours, theirs))
    assert result.within_5pct == pytest.approx(0.0, abs=1e-6)
    assert result.half_or_double_share == pytest.approx(1.0, abs=1e-6)
    assert result.neither_share == pytest.approx(0.0, abs=1e-6)
    assert result.octave_folded_correlation == pytest.approx(1.0, abs=1e-6)


def test_calibrate_tempo_uncorrelated_readings_score_near_zero() -> None:
    rng = np.random.default_rng(0)
    theirs = rng.uniform(80, 160, size=200)
    ours = rng.uniform(80, 160, size=200)
    result = calibrate.calibrate_tempo(_joined(ours.tolist(), theirs.tolist()))
    assert abs(result.raw_correlation) < 0.2


def test_calibrate_tempo_neither_bucket_catches_off_octave_errors() -> None:
    """A reading that is wrong but not by a clean factor of two should land in neither
    'within 5%' nor 'half or double' — matching the shape of docs/calibration.md's report,
    which distinguishes octave errors from unrelated misses."""
    result = calibrate.calibrate_tempo(_joined([77.0], [100.0]))
    assert result.within_5pct == pytest.approx(0.0, abs=1e-6)
    assert result.half_or_double_share == pytest.approx(0.0, abs=1e-6)
    assert result.neither_share == pytest.approx(1.0, abs=1e-6)


def test_calibration_set_filters_and_joins(tmp_path) -> None:
    """Only status == 'ok' rows and only rows where Spotify's tempo is non-null should
    survive; the join key is spotify_track_id."""
    audio = pl.DataFrame(
        {
            "spotify_track_id": ["a", "b", "c"],
            "tempo_bpm": [120.0, 90.0, 140.0],
            "status": ["ok", "ok", "too_short"],
        }
    )
    spotify = pl.DataFrame(
        {
            "spotify_track_id": ["a", "b", "d"],
            "tempo": [121.0, None, 99.0],
        }
    )
    audio_path = tmp_path / "audio_features.parquet"
    track_path = tmp_path / "track_features.parquet"
    audio.write_parquet(audio_path)
    spotify.write_parquet(track_path)

    joined = calibrate.calibration_set(audio_path, track_path)
    assert joined["spotify_track_id"].to_list() == ["a"]

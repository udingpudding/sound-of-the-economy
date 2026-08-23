"""The `calibrate` subcommand: it prints `calibrate()`'s report, but the point of the command
is the freshness check that comes with it.

`calibrate()` reads whatever `data/normalized/audio_features.parquet` currently holds —
frozen output from whichever version of `pipeline/features/audio.py` was running the last
time the crawl ran, since audio itself is never persisted. Re-running the calibration after
editing the extractor re-reads the same stale numbers and reports them as if they were
current. That exact mistake ("verified" a tempo-estimator change by seeing byte-identical
calibration numbers, because it was reading stale data) already happened once in this
project, so these tests pin the staleness check directly rather than trusting the banner
text to stay right by inspection.
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import polars as pl
import pytest

from pipeline import cli


def _touch(path: Path, mtime: float) -> None:
    """Set a file's mtime, creating it with placeholder content first if it doesn't exist
    yet — never overwriting real content already written there."""
    if not path.exists():
        path.write_text("x", encoding="utf-8")
    os.utime(path, (mtime, mtime))


# -- check_freshness: the pure staleness comparison --------------------------------


def test_check_freshness_flags_code_newer_than_data(tmp_path) -> None:
    data = tmp_path / "audio_features.parquet"
    code = tmp_path / "audio.py"
    _touch(data, mtime=1_000.0)
    _touch(code, mtime=2_000.0)

    freshness = cli.check_freshness(data, code)

    assert freshness.stale is True
    assert freshness.age_seconds == pytest.approx(1_000.0)


def test_check_freshness_is_not_stale_when_data_is_newer(tmp_path) -> None:
    data = tmp_path / "audio_features.parquet"
    code = tmp_path / "audio.py"
    _touch(code, mtime=1_000.0)
    _touch(data, mtime=2_000.0)

    freshness = cli.check_freshness(data, code)

    assert freshness.stale is False


def test_check_freshness_equal_mtimes_is_not_stale(tmp_path) -> None:
    """A tie goes to "not stale" — the warning is for the code having moved on, not for
    every possible ordering."""
    data = tmp_path / "audio_features.parquet"
    code = tmp_path / "audio.py"
    _touch(data, mtime=1_000.0)
    _touch(code, mtime=1_000.0)

    freshness = cli.check_freshness(data, code)

    assert freshness.stale is False


# -- cmd_calibrate: the banner is loud, and it is the first thing printed ----------


def _write_calibration_set(audio_path: Path, track_path: Path) -> None:
    pl.DataFrame(
        {
            "spotify_track_id": ["a", "b"],
            "tempo_bpm": [120.0, 90.0],
            "rms_energy": [0.5, 0.4],
            "loudness_db": [-6.0, -8.0],
            "mode": ["major", "minor"],
            "status": ["ok", "ok"],
        }
    ).write_parquet(audio_path)
    pl.DataFrame(
        {
            "spotify_track_id": ["a", "b"],
            "tempo": [121.0, 89.0],
            "energy": [0.6, 0.35],
            "loudness": [-6.5, -7.5],
            "mode": [1, 0],
        }
    ).write_parquet(track_path)


def _args(audio_path: Path, track_path: Path) -> argparse.Namespace:
    return argparse.Namespace(audio_features=audio_path, track_features=track_path)


def test_cmd_calibrate_warns_loudly_when_extractor_postdates_the_data(
    tmp_path, monkeypatch, capsys
) -> None:
    audio_path = tmp_path / "audio_features.parquet"
    track_path = tmp_path / "track_features.parquet"
    code_path = tmp_path / "audio.py"
    _write_calibration_set(audio_path, track_path)

    _touch(audio_path, mtime=100.0)  # the data is old
    _touch(code_path, mtime=time.time())  # audio.py was "just edited"
    monkeypatch.setattr(cli, "AUDIO_MODULE_PATH", code_path)

    exit_code = cli.cmd_calibrate(_args(audio_path, track_path))
    out = capsys.readouterr().out

    assert exit_code == 0
    assert "STALE" in out
    # The warning must be the first thing printed, not a footnote after the numbers.
    assert out.index("STALE") < out.index("tempo")
    assert "will NOT fix" in out  # names `pipeline audio` only to warn against it
    assert "--audio-features" in out  # and points at what actually works


def test_cmd_calibrate_is_quiet_about_staleness_when_data_is_current(
    tmp_path, monkeypatch, capsys
) -> None:
    audio_path = tmp_path / "audio_features.parquet"
    track_path = tmp_path / "track_features.parquet"
    code_path = tmp_path / "audio.py"
    _write_calibration_set(audio_path, track_path)

    _touch(code_path, mtime=100.0)  # the code is old
    _touch(audio_path, mtime=time.time())  # the data was extracted after
    monkeypatch.setattr(cli, "AUDIO_MODULE_PATH", code_path)

    exit_code = cli.cmd_calibrate(_args(audio_path, track_path))
    out = capsys.readouterr().out

    assert exit_code == 0
    assert "STALE" not in out


def test_cmd_calibrate_prints_all_three_component_reports(tmp_path, monkeypatch, capsys) -> None:
    audio_path = tmp_path / "audio_features.parquet"
    track_path = tmp_path / "track_features.parquet"
    code_path = tmp_path / "audio.py"
    _write_calibration_set(audio_path, track_path)
    _touch(code_path, mtime=100.0)
    _touch(audio_path, mtime=time.time())
    monkeypatch.setattr(cli, "AUDIO_MODULE_PATH", code_path)

    cli.cmd_calibrate(_args(audio_path, track_path))
    out = capsys.readouterr().out

    assert "tempo" in out
    assert "mode" in out
    assert "energy" in out
    assert "n=2" in out  # both synthetic rows survive the join


def test_cmd_calibrate_errors_clearly_when_a_path_is_missing(tmp_path) -> None:
    missing = tmp_path / "nope.parquet"
    track_path = tmp_path / "track_features.parquet"
    pl.DataFrame({"spotify_track_id": ["a"], "tempo": [120.0]}).write_parquet(track_path)

    with pytest.raises(SystemExit):
        cli.cmd_calibrate(_args(missing, track_path))


# -- registration: `calibrate` is wired up like every other subcommand ------------


def test_calibrate_subcommand_is_registered_with_path_arguments(tmp_path, monkeypatch) -> None:
    audio_path = tmp_path / "audio_features.parquet"
    track_path = tmp_path / "track_features.parquet"
    _write_calibration_set(audio_path, track_path)
    monkeypatch.setattr(cli, "AUDIO_MODULE_PATH", tmp_path / "audio.py")
    (tmp_path / "audio.py").write_text("x", encoding="utf-8")

    exit_code = cli.main(
        [
            "calibrate",
            "--audio-features",
            str(audio_path),
            "--track-features",
            str(track_path),
        ]
    )

    assert exit_code == 0

"""Atomic parquet writes.

The archive stores blobs atomically and the manifest writes through a temporary file, but
the parquet writers did not — they wrote in place. A reader that opened a market file while
the backfill was rewriting it got "parquet: File out of specification: The page header
reported the wrong page size", which is a torn file, not a corrupt one.

That matters more here than in most projects. The crawls and the backfill run for hours in
the background and the whole point of checkpointing is that a build can run against partial
results at any moment. If reading during a write can fail, the checkpoints do not actually
buy what they were built to buy.
"""

from __future__ import annotations

import contextlib
from pathlib import Path

import polars as pl

from pipeline import atomic


def test_writes_a_readable_file(tmp_path: Path) -> None:
    path = tmp_path / "out.parquet"
    atomic.write_parquet(pl.DataFrame({"a": [1, 2, 3]}), path)
    assert pl.read_parquet(path)["a"].to_list() == [1, 2, 3]


def test_leaves_no_temporary_file_behind(tmp_path: Path) -> None:
    path = tmp_path / "out.parquet"
    atomic.write_parquet(pl.DataFrame({"a": [1]}), path)
    assert [p.name for p in tmp_path.iterdir()] == ["out.parquet"]


def test_a_failed_write_does_not_destroy_the_previous_file(tmp_path: Path) -> None:
    """The behaviour in-place writing cannot offer: an interrupted rewrite leaves the old
    file intact rather than a truncated one."""
    path = tmp_path / "out.parquet"
    atomic.write_parquet(pl.DataFrame({"a": [1, 2, 3]}), path)

    class Boom(pl.DataFrame):
        def write_parquet(self, *args, **kwargs):  # type: ignore[override]
            raise OSError("disk full")

    with contextlib.suppress(OSError):
        atomic.write_parquet(Boom({"a": [9]}), path)
    assert pl.read_parquet(path)["a"].to_list() == [1, 2, 3]
    assert [p.name for p in tmp_path.iterdir()] == ["out.parquet"]


def test_creates_missing_parent_directories(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "deep" / "out.parquet"
    atomic.write_parquet(pl.DataFrame({"a": [1]}), path)
    assert path.exists()

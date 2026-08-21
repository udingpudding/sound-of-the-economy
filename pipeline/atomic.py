"""Writing files so a concurrent reader never sees a half-written one.

The crawls and the backfill run for hours in the background, and the value of checkpointing
is that a build can run against partial results at any moment. Writing parquet in place
breaks that promise: a reader opening a file mid-rewrite gets a torn page header, and the
failure looks like data corruption rather than a race.

Same discipline the blob store and the manifest already use — write beside the target, then
rename, which is atomic within a filesystem.
"""

from __future__ import annotations

import os
from pathlib import Path

import polars as pl


def write_parquet(frame: pl.DataFrame, path: Path, **kwargs: object) -> None:
    """Write a parquet file atomically."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        frame.write_parquet(tmp, **kwargs)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)

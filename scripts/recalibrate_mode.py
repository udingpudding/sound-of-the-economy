"""Re-measure mode on the calibration corpus after the constant-Q chroma fix.

    uv run python scripts/recalibrate_mode.py

`docs/calibration.md` dropped component 3 (minor-mode share) on a Matthews correlation of
+0.06 out of sample — no better than a constant. That verdict was measured with a chroma that
weighted each pitch class by how many linear-frequency STFT bins happened to land in it, so
it is a verdict on the defect as much as on the idea. `_pitch_class_filters` fixed the
weighting; this re-measures.

The audio is never written to disk: previews are streamed, features computed, and only the
derived scores kept. That is why this has to re-crawl rather than reuse a cache.

The corpus's select/validate split was assigned by hash before any of this existed, so the
honest reading is: `select` says whether the fix did anything, `validate` is spent once and
reported whatever it says.
"""

from __future__ import annotations

import os
from pathlib import Path

import polars as pl

from pipeline import paths
from pipeline.audit import cache, runner
from pipeline.cli import _Http
from pipeline.features import crawl_audio

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "data" / "public" / "calibration_corpus.parquet"
OUT = ROOT / "data" / "normalized" / "audio_features_constantq.parquet"


def main() -> None:
    paths.ensure_dirs()
    corpus = pl.read_parquet(CORPUS)
    tracks = corpus.select("track_key", "artist", "title", "spotify_track_id", "chart_weight")
    print(f"{tracks.height} corpus tracks to re-probe")

    store = cache.JsonCache(paths.RESOLVE_CACHE)
    contact = os.environ.get("MUSICBRAINZ_CONTACT", "via repository issues")
    http = _Http(contact)
    try:
        with runner.Client(store, contact) as client:
            crawl_audio.run(tracks, client, http, path=OUT)
    finally:
        http.close()

    done = pl.read_parquet(OUT)
    print(done.group_by("status").len().sort("len", descending=True))
    print(f"{done.height} probed -> {OUT}")


if __name__ == "__main__":
    main()

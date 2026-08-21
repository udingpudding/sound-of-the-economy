"""Canonical filesystem locations.

Everything resolves from the repository root so the pipeline behaves the same whether it is
run from the repo, from CI, or from a scheduled job with an arbitrary working directory. The
local checkout lives under a directory whose name ends in a space, so paths are always
handled as ``Path`` objects rather than interpolated into shell strings.
"""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

DATA = REPO_ROOT / "data"

#: Immutable source documents, content-addressed. Not committed — reproducible from MANIFEST.
RAW = DATA / "raw"

#: Tidy intermediate output of the parse stage.
NORMALIZED = DATA / "normalized"

#: Published Parquet the website reads. Committed.
PUBLIC = DATA / "public"

#: JSON the Astro site reads directly at build time.
SITE = PUBLIC / "site"

#: Provenance record: one JSON object per archived document. Committed, so the repository
#: proves what was fetched and when even though the bytes themselves are not stored in git.
MANIFEST = DATA / "manifest.jsonl"

CACHE = DATA / "cache"

#: Identifier mappings — chart row to ISRC, ISRC to MusicBrainz ID. Committed, because
#: rebuilding it means ~9 hours of MusicBrainz lookups at their 1 req/s rate limit and it
#: contains nothing but public identifiers. This cache is the single most expensive
#: artefact the project produces; treat losing it as a real setback.
RESOLVE_CACHE = CACHE / "resolve"

#: Copyrighted material in transit. Preview MP3s and lyric text land here only long enough
#: to be turned into a feature vector, and are gitignored and periodically swept. Nothing
#: downstream may read from here — see docs/methodology.md.
AUDIO_CACHE = CACHE / "audio"
LYRICS_CACHE = CACHE / "lyrics"

DOCS = REPO_ROOT / "docs"


def ensure_dirs() -> None:
    """Create the data directories if they are missing. Safe to call repeatedly."""
    for directory in (RAW, NORMALIZED, PUBLIC, SITE, RESOLVE_CACHE, AUDIO_CACHE, LYRICS_CACHE):
        directory.mkdir(parents=True, exist_ok=True)

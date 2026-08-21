"""The provenance record.

Every document the pipeline ever fetches gets one line here. The manifest is committed to
git even though the documents themselves are not, which is what lets the repository stand
behind a claim like "this figure came from the Hot 100 of 1975-01-04, SHA-256 abc123,
fetched on this date" without shipping the archive itself.

Format is JSON Lines, sorted deterministically, because the diff has to be readable. A pull
request that archives a new week should show up as a handful of added lines, and a chart
source quietly restating history shows up as a new entry with the same ``(source, key)`` but
a different ``sha256``. That matters more here than it sounds: chart archives are routinely
back-edited when a stream count is corrected or a track is reclassified, and an analysis
that silently absorbed a revision would be unreproducible. The manifest is designed to
preserve the drift rather than overwrite it.

Note that this record covers *archivable* sources only. Preview audio and lyric text are
copyrighted and never stored, so they have no manifest entries; their provenance is the
identifier triple (ISRC, MusicBrainz ID, LRCLIB id) recorded alongside the derived features.
See docs/methodology.md.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, Field

from pipeline import paths


class ManifestEntry(BaseModel):
    """One archived document, at one point in time."""

    source: str
    """Logical dataset, e.g. ``billboard_hot100``."""

    key: str
    """Stable human identifier within the source, e.g. ``1975-01-04`` for a Hot 100 week
    or ``us/2024-03-11`` for one country-day of streaming chart. Not unique over time:
    re-archiving a revised document creates a second entry with the same key."""

    url: str
    sha256: str
    bytes: int
    content_type: str | None = None
    http_status: int = 200
    etag: str | None = None
    last_modified: str | None = None
    fetched_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @property
    def identity(self) -> tuple[str, str, str]:
        """What makes an entry a duplicate: same document, same bytes, same source."""
        return (self.source, self.key, self.sha256)

    def _sort_key(self) -> tuple[str, str, str]:
        return (self.source, self.key, self.fetched_at.isoformat())


class Manifest:
    """Append-only collection of :class:`ManifestEntry`, persisted as JSON Lines."""

    def __init__(self, entries: Iterable[ManifestEntry] = (), path: Path | None = None) -> None:
        self.path = path or paths.MANIFEST
        self._entries: list[ManifestEntry] = list(entries)
        self._identities = {entry.identity for entry in self._entries}

    # -- persistence ----------------------------------------------------------------

    @classmethod
    def load(cls, path: Path | None = None) -> Manifest:
        """Read a manifest from disk. A missing file is an empty manifest, not an error."""
        path = path or paths.MANIFEST
        if not path.exists():
            return cls(path=path)
        with path.open(encoding="utf-8") as handle:
            entries = [ManifestEntry.model_validate_json(line) for line in handle if line.strip()]
        return cls(entries, path=path)

    def save(self) -> None:
        """Write the manifest, sorted, merging with whatever is already on disk.

        Written via a temporary file so an interrupted run cannot truncate the provenance
        record, and merged so a concurrent one cannot erase it. A manifest is loaded at the
        start of a run and written at the end, so two overlapping runs would otherwise each
        write the state they loaded plus their own additions, and whichever finished last
        would silently drop the other's entries. The archived bytes survive that — they are
        content-addressed — but the record of where they came from does not, and that is
        the part that cannot be reconstructed.

        Merging is by content identity, so a revision recorded by another writer is kept
        alongside ours rather than resolved: two hashes under one key means the publisher
        changed a document, which is a finding in its own right.
        """
        self.path.parent.mkdir(parents=True, exist_ok=True)

        by_identity: dict[tuple[str, str, str], ManifestEntry] = {}
        if self.path.exists():
            for entry in Manifest.load(self.path):
                by_identity[entry.identity] = entry
        for entry in self._entries:
            by_identity.setdefault(entry.identity, entry)

        ordered = sorted(by_identity.values(), key=ManifestEntry._sort_key)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        with tmp.open("w", encoding="utf-8") as handle:
            for entry in ordered:
                handle.write(entry.model_dump_json() + "\n")
        tmp.replace(self.path)

    # -- querying -------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self._entries)

    def __iter__(self) -> Iterator[ManifestEntry]:
        return iter(self._entries)

    def add(self, entry: ManifestEntry) -> bool:
        """Record an entry. Returns ``False`` if this exact document was already recorded.

        Deduplication is on content, not URL: re-fetching an unchanged file adds nothing,
        while a changed file is always recorded as a new revision.
        """
        if entry.identity in self._identities:
            return False
        self._entries.append(entry)
        self._identities.add(entry.identity)
        return True

    def latest(self, source: str, key: str) -> ManifestEntry | None:
        """Most recently fetched revision of one document, or ``None``."""
        candidates = [e for e in self._entries if e.source == source and e.key == key]
        if not candidates:
            return None
        return max(candidates, key=lambda e: e.fetched_at)

    def revisions(self, source: str, key: str) -> list[ManifestEntry]:
        """Every archived revision of one document, oldest first.

        More than one entry means the publisher changed a document already released, which
        for chart data means a restated stream count or a reclassified track.
        """
        candidates = [e for e in self._entries if e.source == source and e.key == key]
        return sorted(candidates, key=lambda e: e.fetched_at)

    def keys(self, source: str) -> list[str]:
        """Distinct document keys archived for a source, sorted."""
        return sorted({e.key for e in self._entries if e.source == source})

    def has_content(self, source: str, sha256: str) -> bool:
        """Whether these exact bytes are already archived under this source."""
        return any(e.source == source and e.sha256 == sha256 for e in self._entries)


def entry_to_json(entry: ManifestEntry) -> str:
    """Serialise one entry. Exposed for tests and debugging."""
    return json.dumps(json.loads(entry.model_dump_json()), sort_keys=True)

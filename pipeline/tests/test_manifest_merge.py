"""The manifest must survive concurrent writers.

The manifest is the provenance record — it is what lets the repository stand behind "this
figure came from this capture, fetched then, hashing to that". It is loaded at the start of a
run and written at the end.

Which means two runs overlapping — a market backfill in the background and anything else in
the foreground — each write the set they loaded plus their own additions, and the second one
to finish erases the first one's entries. The archived bytes survive, because they are
content-addressed; only the record of where they came from is lost, which is the part that
cannot be reconstructed.

Found by doing exactly this by accident.
"""

from __future__ import annotations

from pathlib import Path

from pipeline.archive.manifest import Manifest, ManifestEntry


def entry(key: str, sha: str) -> ManifestEntry:
    return ManifestEntry(
        source="kworb_wayback", key=key, url=f"https://example/{key}", sha256=sha, bytes=10
    )


def test_save_preserves_entries_another_writer_added(tmp_path: Path) -> None:
    path = tmp_path / "manifest.jsonl"

    first = Manifest.load(path)
    first.add(entry("us/20220301", "a" * 64))

    # A second run starts from the same (empty) state and finishes first.
    second = Manifest.load(path)
    second.add(entry("gb/20220301", "b" * 64))
    second.save()

    first.save()

    keys = {e.key for e in Manifest.load(path)}
    assert keys == {"us/20220301", "gb/20220301"}


def test_save_does_not_duplicate_entries_it_already_holds(tmp_path: Path) -> None:
    path = tmp_path / "manifest.jsonl"
    manifest = Manifest.load(path)
    manifest.add(entry("us/20220301", "a" * 64))
    manifest.save()
    manifest.save()
    assert len(Manifest.load(path)) == 1


def test_a_revision_from_another_writer_is_kept(tmp_path: Path) -> None:
    """Two entries sharing (source, key) with different hashes is the publisher having
    changed a document. That is a finding, and merging must not silently drop either side."""
    path = tmp_path / "manifest.jsonl"
    first = Manifest.load(path)
    first.add(entry("us/20220301", "a" * 64))

    second = Manifest.load(path)
    second.add(entry("us/20220301", "c" * 64))
    second.save()
    first.save()

    revisions = Manifest.load(path).revisions("kworb_wayback", "us/20220301")
    assert {e.sha256 for e in revisions} == {"a" * 64, "c" * 64}

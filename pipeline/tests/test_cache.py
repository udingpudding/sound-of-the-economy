"""The response cache.

MusicBrainz permits one request per second. Resolving the Hot 100's ~32,000 distinct tracks
is therefore a nine-hour run, and the audit is a rehearsal for it. Every response that is
fetched once must never need fetching again — not to save our time, but because re-running a
nine-hour crawl against a volunteer-funded service to recover data we already had is the
rude version of this project.

The cache is also what makes the published coverage figure checkable: the probe responses
that produced it stay on disk.
"""

from __future__ import annotations

from pathlib import Path

from pipeline.audit import cache


def test_stores_and_returns_a_payload(tmp_path: Path) -> None:
    store = cache.JsonCache(tmp_path)
    store.put("musicbrainz", "bobby darin|splish splash", {"recordings": []})
    assert store.get("musicbrainz", "bobby darin|splish splash") == {"recordings": []}


def test_missing_entry_returns_none(tmp_path: Path) -> None:
    assert cache.JsonCache(tmp_path).get("musicbrainz", "nothing here") is None


def test_survives_a_new_instance(tmp_path: Path) -> None:
    cache.JsonCache(tmp_path).put("deezer", "k", {"total": 1})
    assert cache.JsonCache(tmp_path).get("deezer", "k") == {"total": 1}


def test_caches_a_negative_result_distinctly_from_a_miss(tmp_path: Path) -> None:
    """'This service has no such song' is an expensive fact to learn and a permanent one.
    If a stored null read back as a cache miss, every unresolved track would be re-fetched
    on every run — and unresolved tracks are the majority of the cost."""
    store = cache.JsonCache(tmp_path)
    store.put("lrclib", "obscure", None)
    assert store.get("lrclib", "obscure") is None
    assert store.has("lrclib", "obscure")
    assert not store.has("lrclib", "never asked")


def test_namespaces_do_not_collide(tmp_path: Path) -> None:
    store = cache.JsonCache(tmp_path)
    store.put("musicbrainz", "same-key", {"from": "mb"})
    store.put("deezer", "same-key", {"from": "dz"})
    assert store.get("musicbrainz", "same-key") == {"from": "mb"}
    assert store.get("deezer", "same-key") == {"from": "dz"}


def test_key_with_path_separators_is_safe(tmp_path: Path) -> None:
    """Keys are built from artist and title strings, which contain slashes, dots and
    non-ASCII freely. A key like 'AC/DC|Back In Black' must not write outside the cache
    directory or silently land in a subdirectory."""
    store = cache.JsonCache(tmp_path)
    store.put("musicbrainz", "AC/DC|Back In Black", {"ok": True})
    store.put("musicbrainz", "../../escape|x", {"ok": False})
    assert store.get("musicbrainz", "AC/DC|Back In Black") == {"ok": True}
    written = list(tmp_path.rglob("*.json"))
    assert all(tmp_path in p.parents for p in written)

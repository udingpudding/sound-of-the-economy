"""A permanent, content-addressed cache of probe responses.

Keyed by SHA-256 of the lookup string rather than the string itself, because keys are built
from artist and song titles: "AC/DC", "Guns N' Roses", "P!nk", "Beyoncé" and every Unicode
oddity six decades of pop has produced. Hashing sidesteps path traversal, case-insensitive
filesystems and length limits in one move, at the cost of an unreadable filename — so the
original key is stored inside the file, where it stays greppable.

Negative results are cached as deliberately as positive ones. Roughly half the audit's cost
is establishing that some service does *not* have an obscure 1963 B-side, and that fact does
not change.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


class JsonCache:
    """Namespaced JSON cache on disk."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    def _path(self, namespace: str, key: str) -> Path:
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
        return self.root / namespace / digest[:2] / f"{digest}.json"

    def has(self, namespace: str, key: str) -> bool:
        """Whether this lookup has been performed before, regardless of what it found."""
        return self._path(namespace, key).exists()

    def get(self, namespace: str, key: str) -> Any | None:
        path = self._path(namespace, key)
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))["payload"]

    def put(self, namespace: str, key: str, payload: Any) -> None:
        """Record a response. Written atomically so an interrupted run cannot leave a
        truncated file that later parses as a legitimate empty answer."""
        path = self._path(namespace, key)
        path.parent.mkdir(parents=True, exist_ok=True)
        document = json.dumps({"key": key, "payload": payload}, ensure_ascii=False)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(document, encoding="utf-8")
        tmp.replace(path)

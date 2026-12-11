"""Keeps uploaded original files so citations can link back to them."""

from __future__ import annotations

import re
import shutil
from pathlib import Path

_DOC_ID = re.compile(r"^[0-9a-f]{16}$")


class FileStore:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _check(self, doc_id: str) -> None:
        if not _DOC_ID.match(doc_id):  # doc ids are hex digests: rejects any path tricks
            raise ValueError(f"invalid document id {doc_id!r}")

    def save(self, doc_id: str, src: Path, suffix: str) -> Path:
        self._check(doc_id)
        self.delete(doc_id)
        dest = self.root / f"{doc_id}{suffix.lower()}"
        shutil.copyfile(src, dest)
        return dest

    def get(self, doc_id: str) -> Path | None:
        self._check(doc_id)
        return next(iter(self.root.glob(f"{doc_id}.*")), None)

    def delete(self, doc_id: str) -> None:
        self._check(doc_id)
        for p in self.root.glob(f"{doc_id}.*"):
            p.unlink(missing_ok=True)

"""Turn files on disk into `Document` objects, keeping page numbers where they exist."""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path

from docmind.models import Document, Section


class UnsupportedFileError(ValueError):
    pass


def _clean(text: str) -> str:
    text = text.replace("\x00", "")
    text = re.sub(r"-\n(?=\w)", "", text)  # re-join words hyphenated across lines
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_pdf(path: Path) -> Document:
    import pymupdf

    sections: list[Section] = []
    with pymupdf.open(path) as pdf:
        title = (pdf.metadata or {}).get("title") or path.stem
        for page_no, page in enumerate(pdf, start=1):
            text = _clean(page.get_text("text"))
            if text:
                sections.append(Section(text=text, page=page_no))
    return Document(source=str(path), title=title, sections=sections)


def load_docx(path: Path) -> Document:
    import docx

    d = docx.Document(str(path))
    parts = [p.text for p in d.paragraphs if p.text.strip()]
    for table in d.tables:
        for row in table.rows:
            parts.append(" | ".join(cell.text.strip() for cell in row.cells))
    title = d.core_properties.title or path.stem
    return Document(source=str(path), title=title, sections=[Section(text=_clean("\n\n".join(parts)))])


def load_text(path: Path) -> Document:
    text = path.read_text(encoding="utf-8", errors="replace")
    title = path.stem
    if path.suffix.lower() == ".md":
        m = re.search(r"^#\s+(.+)$", text, flags=re.MULTILINE)
        if m:
            title = m.group(1).strip()
    return Document(source=str(path), title=title, sections=[Section(text=_clean(text))])


LOADERS: dict[str, Callable[[Path], Document]] = {
    ".pdf": load_pdf,
    ".docx": load_docx,
    ".md": load_text,
    ".markdown": load_text,
    ".txt": load_text,
}
SUPPORTED_EXTENSIONS = frozenset(LOADERS)


def load_document(path: str | Path) -> Document:
    path = Path(path)
    loader = LOADERS.get(path.suffix.lower())
    if loader is None:
        raise UnsupportedFileError(
            f"Unsupported file type {path.suffix!r}; supported: {sorted(SUPPORTED_EXTENSIONS)}"
        )
    return loader(path)

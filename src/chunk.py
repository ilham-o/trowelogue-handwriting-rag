"""Split extracted pages into retrievable chunks with document/page metadata."""
from __future__ import annotations

import re
from dataclasses import dataclass, asdict

from .extract import DocumentResult


@dataclass
class Chunk:
    chunk_id: str
    document: str
    page: int
    text: str

    def to_dict(self) -> dict:
        return asdict(self)


def _units(page_text: str) -> list[str]:
    """Split a page into units: table rows keep their header for context."""
    units: list[str] = []
    lines = [ln.strip() for ln in page_text.splitlines() if ln.strip()]
    header = None
    for ln in lines:
        if ln.startswith("|") and set(ln) <= set("|- "):
            continue  # markdown separator row
        if ln.startswith("|"):
            if header is None:
                header = ln
                units.append(ln)
            else:
                units.append(f"{header}\n{ln}")
        else:
            header = None
            units.append(ln)
    return units


def chunk_page(document: str, page: int, text: str,
               max_chars: int = 350) -> list[Chunk]:
    """Group consecutive lines into <=max_chars chunks (1-line overlap)."""
    chunks: list[Chunk] = []
    buf: list[str] = []
    buf_len = 0

    def flush() -> None:
        nonlocal buf, buf_len
        if buf:
            chunks.append(Chunk(
                chunk_id=f"{document}#p{page}#{len(chunks)}",
                document=document, page=page, text="\n".join(buf)))
        # keep last line as overlap so answers spanning a boundary survive
        buf = buf[-1:] if buf else []
        buf_len = len(buf[0]) if buf else 0

    for unit in _units(text):
        if buf and buf_len + len(unit) + 1 > max_chars:
            flush()
        buf.append(unit)
        buf_len += len(unit) + 1
    if buf and (not chunks or chunks[-1].text != "\n".join(buf)):
        chunks.append(Chunk(
            chunk_id=f"{document}#p{page}#{len(chunks)}",
            document=document, page=page, text="\n".join(buf)))
    return [c for c in chunks if re.search(r"[A-Za-z0-9]", c.text)]


def chunk_documents(docs: list[DocumentResult],
                    max_chars: int = 350) -> list[Chunk]:
    chunks: list[Chunk] = []
    for doc in docs:
        for page in doc.pages:
            chunks.extend(chunk_page(doc.document, page.page, page.text,
                                     max_chars=max_chars))
    return chunks

"""Split document text into overlapping chunks sized for embedding and for the LLM context window.

Sizes are in characters (≈ 4 characters per token for English).

strategies
    recursive  split on paragraphs → lines → sentences → words until pieces fit (default; keeps ideas together)
    markdown   split by headings first (the heading path is kept as ``section``), then recursively
    fixed      plain sliding window of ``chunk_size`` characters
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

SEPARATORS = ["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " "]
HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$", re.M)
DEFAULTS = {"strategy": "recursive", "chunk_size": 800, "overlap": 120, "min_chunk_chars": 20}


@dataclass
class Chunk:
    text: str
    index: int
    start: int
    section: str | None = None
    page: int | None = None


def _split(text: str, size: int, seps: list[str]) -> list[str]:
    if len(text) <= size:
        return [text]
    if not seps:
        return [text[i:i + size] for i in range(0, len(text), size)]
    sep, rest = seps[0], seps[1:]
    parts = text.split(sep)
    if len(parts) == 1:
        return _split(text, size, rest)
    out: list[str] = []
    for i, p in enumerate(parts):
        piece = p + (sep if i < len(parts) - 1 and sep.strip() else "")
        if len(piece) > size:
            out.extend(_split(piece, size, rest))
        else:
            out.append(piece)
    return out


def _merge(pieces: list[str], size: int, overlap: int, joiner_for: str) -> list[str]:
    chunks: list[str] = []
    cur = ""
    for p in pieces:
        if not p.strip():
            continue
        candidate = (cur + joiner_for + p) if cur else p
        if len(candidate) <= size:
            cur = candidate
            continue
        if cur:
            chunks.append(cur.strip())
            tail = cur[-overlap:] if overlap else ""
            if tail and " " in tail:  # start the overlap on a word boundary
                tail = tail[tail.index(" ") + 1:]
            cur = (tail + joiner_for + p) if tail and len(tail) + len(p) < size else p
        else:
            cur = p
    if cur.strip():
        chunks.append(cur.strip())
    return chunks


def _recursive(text: str, size: int, overlap: int) -> list[str]:
    paragraphs = [p for p in text.split("\n\n") if p.strip()]
    pieces: list[str] = []
    for para in paragraphs:
        pieces.extend(_split(para, size, SEPARATORS[1:]) if len(para) > size else [para])
    return _merge(pieces, size, overlap, "\n\n")


def _sections(text: str) -> list[tuple[str | None, str]]:
    matches = list(HEADING.finditer(text))
    if not matches:
        return [(None, text)]
    out: list[tuple[str | None, str]] = []
    if matches[0].start() > 0 and text[: matches[0].start()].strip():
        out.append((None, text[: matches[0].start()]))
    path: list[tuple[int, str]] = []
    for i, m in enumerate(matches):
        level, title = len(m.group(1)), m.group(2).strip()
        path = [(lv, t) for lv, t in path if lv < level] + [(level, title)]
        body = text[m.end(): matches[i + 1].start() if i + 1 < len(matches) else len(text)]
        heading = " › ".join(t for _, t in path)
        if body.strip():
            out.append((heading, f"{title}\n{body.strip()}"))
    return out


def chunk_text(text: str, cfg: dict[str, Any] | None = None, *, pages: list[str] | None = None) -> list[Chunk]:
    c = {**DEFAULTS, **(cfg or {})}
    size, overlap = int(c["chunk_size"]), int(c["overlap"])
    if size < 50:
        raise ValueError("chunk_size must be at least 50 characters")
    if not 0 <= overlap < size:
        raise ValueError("overlap must be between 0 and chunk_size")
    strategy = c["strategy"]
    units: list[tuple[str | None, int | None, str]] = []
    if pages:  # keep page numbers for citations
        units = [(None, i + 1, p) for i, p in enumerate(pages) if p.strip()]
    else:
        units = [(None, None, text)]
    out: list[Chunk] = []
    for section, page, body in units:
        if strategy == "fixed":
            step = size - overlap
            groups = [(section, [body[i:i + size] for i in range(0, max(len(body), 1), step)])]
        elif strategy == "markdown":
            groups = [(sec, _recursive(b, size, overlap)) for sec, b in _sections(body)]
        elif strategy == "recursive":
            groups = [(section, _recursive(body, size, overlap))]
        else:
            raise ValueError(f"unknown chunking strategy '{strategy}' (recursive | markdown | fixed)")
        cursor = 0
        for sec, texts in groups:
            for t in texts:
                t = t.strip()
                if len(t) < int(c["min_chunk_chars"]):
                    continue
                pos = body.find(t[:40], cursor)
                cursor = pos if pos >= 0 else cursor
                out.append(Chunk(text=t, index=len(out), start=max(pos, 0), section=sec, page=page))
    return out

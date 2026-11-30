"""Turn uploaded files into plain text (+ structure hints) for chunking.

Supported: .txt .md .markdown .rst .log .html/.htm .csv/.tsv (one record per row) .json/.jsonl .pdf (pypdf) .docx
(python-docx). PDF and DOCX need ``pip install "orrery[rag]"``. Extraction never executes document content.
"""

from __future__ import annotations

import csv
import html.parser
import io
import json
from dataclasses import dataclass, field
from pathlib import PurePath
from typing import Any

TEXT_EXT = {".txt", ".md", ".markdown", ".rst", ".log", ".text"}
SUPPORTED = TEXT_EXT | {".html", ".htm", ".csv", ".tsv", ".json", ".jsonl", ".pdf", ".docx"}


class ExtractionError(Exception):
    pass


@dataclass
class Extracted:
    text: str
    kind: str  # text | markdown | html | records | pdf | docx
    pages: list[str] = field(default_factory=list)  # pdf: text per page (for page citations)
    meta: dict[str, Any] = field(default_factory=dict)


class _HTMLText(html.parser.HTMLParser):
    SKIP = {"script", "style", "noscript", "head", "svg"}
    BLOCK = {"p", "div", "br", "li", "tr", "section", "article", "h1", "h2", "h3", "h4", "h5", "h6", "pre", "table"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.skip = 0
        self.title = ""
        self._in_title = False

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self.skip += 1
        if tag == "title":
            self._in_title = True
        if tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
            self.parts.append("\n\n" + "#" * int(tag[1]) + " ")
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self.SKIP and self.skip:
            self.skip -= 1
        if tag == "title":
            self._in_title = False
        if tag in self.BLOCK:
            self.parts.append("\n")

    def handle_data(self, data):
        if self._in_title:
            self.title += data
        if not self.skip:
            self.parts.append(data)


def _decode(data: bytes) -> str:
    for enc in ("utf-8-sig", "utf-16"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("latin-1", errors="replace")


def _normalise(text: str) -> str:
    lines = [ln.rstrip() for ln in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    out, blank = [], 0
    for ln in lines:
        blank = blank + 1 if not ln.strip() else 0
        if blank <= 1:
            out.append(ln)
    return "\n".join(out).strip()


def _records(rows: list[dict[str, Any]]) -> str:
    blocks = []
    for r in rows:
        blocks.append("\n".join(f"{k}: {v}" for k, v in r.items() if v not in (None, "")))
    return "\n\n".join(b for b in blocks if b)


def extract(name: str, data: bytes) -> Extracted:
    ext = PurePath(name).suffix.lower()
    if ext not in SUPPORTED:
        raise ExtractionError(f"unsupported file type '{ext or name}'; supported: {', '.join(sorted(SUPPORTED))}")
    if ext in TEXT_EXT:
        return Extracted(_normalise(_decode(data)), "markdown" if ext in (".md", ".markdown") else "text")
    if ext in (".html", ".htm"):
        p = _HTMLText()
        p.feed(_decode(data))
        return Extracted(_normalise("".join(p.parts)), "markdown", meta={"title": p.title.strip()} if p.title.strip() else {})
    if ext in (".csv", ".tsv"):
        reader = csv.DictReader(io.StringIO(_decode(data)), delimiter="\t" if ext == ".tsv" else ",")
        return Extracted(_records(list(reader)), "records")
    if ext == ".jsonl":
        rows = [json.loads(ln) for ln in _decode(data).splitlines() if ln.strip()]
        return Extracted(_records([r if isinstance(r, dict) else {"value": r} for r in rows]), "records")
    if ext == ".json":
        obj = json.loads(_decode(data))
        if isinstance(obj, list):
            return Extracted(_records([r if isinstance(r, dict) else {"value": r} for r in obj]), "records")
        return Extracted(_normalise(json.dumps(obj, indent=2, ensure_ascii=False)), "text")
    if ext == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as e:
            raise ExtractionError("PDF support needs pypdf: pip install \"orrery[rag]\"") from e
        try:
            reader = PdfReader(io.BytesIO(data))
            if reader.is_encrypted:
                reader.decrypt("")
            pages = [_normalise(p.extract_text() or "") for p in reader.pages]
        except Exception as e:  # noqa: BLE001
            raise ExtractionError(f"could not read PDF: {type(e).__name__}: {e}") from e
        meta = {"pages": len(pages)}
        if not any(pages):
            raise ExtractionError("the PDF has no extractable text (scanned images need OCR before upload)")
        return Extracted("\n\n".join(pages), "pdf", pages=pages, meta=meta)
    if ext == ".docx":
        try:
            import docx  # python-docx
        except ImportError as e:
            raise ExtractionError("DOCX support needs python-docx: pip install \"orrery[rag]\"") from e
        d = docx.Document(io.BytesIO(data))
        parts = []
        for para in d.paragraphs:
            style = (para.style.name or "").lower() if para.style is not None else ""
            if style.startswith("heading") and para.text.strip():
                level = "".join(ch for ch in style if ch.isdigit()) or "1"
                parts.append("\n" + "#" * min(6, int(level)) + " " + para.text.strip())
            else:
                parts.append(para.text)
        for table in d.tables:
            for row in table.rows:
                parts.append(" | ".join(c.text.strip() for c in row.cells))
        return Extracted(_normalise("\n".join(parts)), "markdown")
    raise ExtractionError(f"unsupported file type '{ext}'")  # pragma: no cover

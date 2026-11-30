"""A knowledge-base version's local index: chunk table + embedding matrix + BM25 keyword index, and fusion."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

TOKEN = re.compile(r"(?u)\b\w\w+\b")


def tokens(text: str) -> list[str]:
    return TOKEN.findall(text.lower())


@dataclass
class LocalIndex:
    chunks: pd.DataFrame  # chunk_id, doc_id, doc_name, chunk_index, text, section, page
    vectors: np.ndarray
    _bm25: Any = field(default=None, repr=False)

    @property
    def ids(self) -> list[str]:
        return self.chunks["chunk_id"].tolist()

    def payload(self, i: int) -> dict[str, Any]:
        r = self.chunks.iloc[i]
        return {"chunk_id": r["chunk_id"], "doc_id": r["doc_id"], "doc_name": r["doc_name"],
                "chunk_index": int(r["chunk_index"]), "text": r["text"],
                "section": None if pd.isna(r.get("section")) else r.get("section"),
                "page": None if pd.isna(r.get("page")) else int(r.get("page")),
                "meta": json.loads(r["meta"]) if isinstance(r.get("meta"), str) and r.get("meta") else {}}

    def bm25(self) -> BM25:
        if self._bm25 is None:
            self._bm25 = BM25(self.chunks["text"].tolist())
        return self._bm25


class BM25:
    """Okapi BM25 over the chunk texts (k1=1.5, b=0.75)."""

    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        from sklearn.feature_extraction.text import CountVectorizer

        self.k1, self.b = k1, b
        self.n = len(texts)
        if not self.n:
            self.tf = None
            return
        self.cv = CountVectorizer(lowercase=True, token_pattern=TOKEN.pattern, strip_accents="unicode",
                                  stop_words="english")
        try:
            self.tf = self.cv.fit_transform(texts).tocsc().astype(np.float32)
        except ValueError:  # empty vocabulary
            self.tf = None
            return
        self.dl = np.asarray(self.tf.sum(axis=1)).ravel()
        self.avgdl = float(self.dl.mean()) or 1.0
        df = np.diff(self.tf.indptr)
        self.idf = np.log(1 + (self.n - df + 0.5) / (df + 0.5)).astype(np.float32)

    def scores(self, query: str) -> np.ndarray:
        if self.tf is None:
            return np.zeros(self.n, dtype=np.float32)
        q = self.cv.transform([query])
        out = np.zeros(self.n, dtype=np.float32)
        norm = self.k1 * (1 - self.b + self.b * self.dl / self.avgdl)
        for term in set(q.indices):
            start, end = self.tf.indptr[term], self.tf.indptr[term + 1]
            rows, f = self.tf.indices[start:end], self.tf.data[start:end]
            out[rows] += self.idf[term] * f * (self.k1 + 1) / (f + norm[rows])
        return out


def rrf(rankings: list[list[str]], k: int = 60) -> dict[str, float]:
    """Reciprocal rank fusion of several ranked id lists."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, cid in enumerate(ranking):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank + 1)
    return scores

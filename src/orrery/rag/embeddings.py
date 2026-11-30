"""Embedding providers. All return L2-normalised float32 matrices, so cosine similarity is a dot product.

provider
    builtin       hashed word uni/bi-grams with sub-linear TF (lexical, deterministic, works offline with no
                  model download). Good for testing and keyword-heavy corpora; use a neural model for semantics.
    transformers  any Hugging Face encoder (e.g. sentence-transformers/all-MiniLM-L6-v2, BAAI/bge-small-en-v1.5,
                  intfloat/multilingual-e5-small) with mean pooling. Needs ``orrery[llm]``.
    connection    an embeddings API behind an LLM connection: OpenAI, Azure OpenAI or any OpenAI-compatible server
                  (Ollama, vLLM, Hugging Face TEI, LM Studio…).
"""

from __future__ import annotations

import os
import threading
from collections.abc import Callable
from typing import Any

import numpy as np

_CACHE: dict[str, Any] = {}
_LOCK = threading.Lock()


def _normalise(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=np.float32)
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return m / norms


class Embedder:
    name = "base"
    dims = 0
    max_chars: int | None = None
    query_prefix = ""
    doc_prefix = ""

    def embed(self, texts: list[str]) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self.embed([self.doc_prefix + t for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed([self.query_prefix + text])[0]


class HashEmbedder(Embedder):
    name = "builtin"

    def __init__(self, dims: int = 1024):
        from sklearn.feature_extraction.text import HashingVectorizer

        self.dims = int(dims)
        self.vec = HashingVectorizer(n_features=self.dims, alternate_sign=False, norm=None, ngram_range=(1, 2),
                                     lowercase=True, token_pattern=r"(?u)\b\w\w+\b", strip_accents="unicode",
                                    stop_words="english")

    def embed(self, texts):
        m = self.vec.transform(texts)
        m.data = np.log1p(m.data)
        return _normalise(m.toarray())


class TransformersEmbedder(Embedder):
    name = "transformers"

    def __init__(self, model: str, max_length: int = 512, query_prefix: str = "", doc_prefix: str = ""):
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        import torch
        from transformers import AutoModel, AutoTokenizer
        from transformers.utils import logging as hf_logging

        hf_logging.set_verbosity_error()
        token = os.environ.get("HF_TOKEN")
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model, token=token)
        self.model = AutoModel.from_pretrained(model, token=token).eval()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        self.max_length = min(int(max_length), int(getattr(self.tok, "model_max_length", max_length) or max_length))
        self.max_chars = self.max_length * 4
        self.dims = int(getattr(self.model.config, "hidden_size", 0))
        self.query_prefix, self.doc_prefix = query_prefix, doc_prefix
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token or self.tok.unk_token
        self.lock = threading.Lock()

    def embed(self, texts):
        out = []
        with self.lock, self.torch.no_grad():
            for i in range(0, len(texts), 32):
                enc = self.tok(texts[i:i + 32], padding=True, truncation=True, max_length=self.max_length,
                               return_tensors="pt").to(self.device)
                hidden = self.model(**enc).last_hidden_state
                mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
                out.append(pooled.float().cpu().numpy())
        return _normalise(np.vstack(out)) if out else np.zeros((0, self.dims), dtype=np.float32)


class CallableEmbedder(Embedder):
    """Wraps a function that calls a remote embeddings API (see services/knowledge.py)."""

    name = "connection"

    def __init__(self, fn: Callable[[list[str]], list[list[float]]], batch: int = 64):
        self.fn, self.batch = fn, batch
        self.dims = 0

    def embed(self, texts):
        rows: list[list[float]] = []
        for i in range(0, len(texts), self.batch):
            rows.extend(self.fn(texts[i:i + self.batch]))
        m = _normalise(np.asarray(rows, dtype=np.float32)) if rows else np.zeros((0, self.dims), dtype=np.float32)
        if len(m):
            self.dims = int(m.shape[1])
        return m


def make_embedder(cfg: dict[str, Any], connection_fn: Callable[[list[str]], list[list[float]]] | None = None) -> Embedder:
    provider = cfg.get("provider", "builtin")
    if provider == "builtin":
        key = f"builtin:{cfg.get('dims', 1024)}"
        with _LOCK:
            if key not in _CACHE:
                _CACHE[key] = HashEmbedder(int(cfg.get("dims", 1024)))
            return _CACHE[key]
    if provider == "transformers":
        model = cfg.get("model") or "sentence-transformers/all-MiniLM-L6-v2"
        key = f"hf:{model}:{cfg.get('max_length', 512)}"
        with _LOCK:
            if key not in _CACHE:
                _CACHE[key] = TransformersEmbedder(model, int(cfg.get("max_length", 512)),
                                                   cfg.get("query_prefix", ""), cfg.get("doc_prefix", ""))
            return _CACHE[key]
    if provider == "connection":
        if connection_fn is None:
            raise ValueError("embedding provider 'connection' needs an LLM connection")
        return CallableEmbedder(connection_fn, int(cfg.get("batch", 64)))
    raise ValueError(f"unknown embedding provider '{provider}' (builtin | transformers | connection)")

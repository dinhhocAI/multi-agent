"""Gemini text embeddings for Knowledge Graph vector indexing and semantic caching.

Embeddings are requested in batches through the Gemini REST API and persisted
with ``diskcache`` so each distinct text is paid for exactly once. When no API
key is configured, or the request fails, a deterministic hashed bag-of-words
vector keeps the system running offline (lexical similarity only).
"""

from __future__ import annotations

import hashlib
import logging
import time
from collections.abc import MutableMapping, Sequence
from itertools import batched
from pathlib import Path

import httpx
import numpy as np
from diskcache import Cache

from mas_fnb.config import CACHE_DIR, GEMINI_API_KEY, GEMINI_API_KEYS, GEMINI_EMBED_MODEL, GRAPH_VECTOR_DIM

logger = logging.getLogger(__name__)

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
GEMINI_BATCH_LIMIT = 100
REQUEST_TIMEOUT_SECONDS = 30.0

Vector = list[float]


def _normalize_vector(vec: Sequence[float]) -> Vector:
    """Scale a vector to unit length (zero vectors are returned unchanged)."""
    arr = np.asarray(vec, dtype=float)
    return (arr / (np.linalg.norm(arr) or 1.0)).round(6).tolist()


def _hashed_vector(text: str, dim: int) -> Vector:
    """Deterministic offline vector: hash every token into two weighted buckets."""
    tokens = text.strip().casefold().split() or ["empty"]
    vec = np.zeros(dim)
    for position, token in enumerate(tokens):
        digest = int(hashlib.sha256(token.encode("utf-8")).hexdigest(), 16)
        weight = 1.0 / (1.0 + 0.1 * position)
        vec[digest % dim] += weight
        vec[(digest >> 16) % dim] += weight * 0.5
    return _normalize_vector(vec)


class EmbeddingService:
    """Embeds queries, menu items and chunks with Gemini (cached) or an offline fallback."""

    def __init__(
        self,
        dimension: int = GRAPH_VECTOR_DIM,
        api_key: str | None = None,
        prefer_api: bool = True,
        model: str = GEMINI_EMBED_MODEL,
        cache_dir: Path = CACHE_DIR / "embeddings",
    ) -> None:
        self.dimension = dimension
        resolved_key = GEMINI_API_KEY if api_key is None else api_key
        self.api_key = resolved_key
        if api_key is None:
            self.api_keys: list[str] = list(dict.fromkeys([*(k for k in (resolved_key,) if k), *GEMINI_API_KEYS]))
        else:
            self.api_keys = [api_key] if api_key else []
        self.model = model
        self.uses_gemini = prefer_api and bool(self.api_keys)
        self._cache: MutableMapping[str, Vector] = Cache(str(cache_dir)) if self.uses_gemini else {}
        self._rate_limited_until: float = 0.0

    def embed_text(self, text: str) -> Vector:
        """Embed a single query or passage."""
        return self.embed_batch([text])[0]

    def get_embedding(self, text: str) -> Vector:
        """Alias for :meth:`embed_text`."""
        return self.embed_text(text)

    def embed_batch(self, texts: Sequence[str]) -> list[Vector]:
        """Embed many texts, requesting only the ones missing from the cache."""
        unique = list(dict.fromkeys(texts))
        known = {text: self._cache[self._key(text)] for text in unique if self._key(text) in self._cache}
        pending = [text for text in unique if text not in known]
        resolved = {**known, **dict(zip(pending, self._embed_uncached(pending)))}
        return [resolved[text] for text in texts]

    def _key(self, text: str) -> str:
        return hashlib.sha256(f"{self.model}|{self.dimension}|{text}".encode("utf-8")).hexdigest()

    def _embed_uncached(self, texts: list[str]) -> list[Vector]:
        if not texts:
            return []
        if not self.uses_gemini or time.monotonic() < self._rate_limited_until:
            return self._embed_offline(texts)
        try:
            return self._embed_gemini(texts)
        except (httpx.HTTPError, KeyError, ValueError) as exc:
            self._rate_limited_until = time.monotonic() + 60.0
            logger.warning("Gemini embedding failed (%s); using offline vectors for %d texts", exc, len(texts))
            return self._embed_offline(texts)

    def _embed_offline(self, texts: list[str]) -> list[Vector]:
        return [_hashed_vector(text, self.dimension) for text in texts]

    def _embed_gemini(self, texts: list[str]) -> list[Vector]:
        vectors = [
            vector
            for batch in batched(texts, GEMINI_BATCH_LIMIT)
            for vector in self._request_batch(list(batch))
        ]
        for text, vector in zip(texts, vectors):
            self._cache[self._key(text)] = vector
        logger.debug("Embedded %d texts via %s", len(texts), self.model)
        return vectors

    def _request_batch(self, batch: list[str]) -> list[Vector]:
        keys = self.api_keys or [self.api_key]
        last_exc: httpx.HTTPStatusError | None = None
        for key in keys:
            response = httpx.post(
                f"{GEMINI_BASE_URL}/{self.model}:batchEmbedContents",
                params={"key": key},
                json={
                    "requests": [
                        {
                            "model": self.model,
                            "content": {"parts": [{"text": text}]},
                            "outputDimensionality": self.dimension,
                        }
                        for text in batch
                    ]
                },
                timeout=REQUEST_TIMEOUT_SECONDS,
            )
            try:
                response.raise_for_status()
                return [_normalize_vector(item["values"]) for item in response.json()["embeddings"]]
            except httpx.HTTPStatusError as exc:
                last_exc = exc
                if exc.response.status_code == 429:
                    logger.debug("Embedding key hit 429; rotating to backup key...")
                    continue
                raise
        assert last_exc is not None
        raise last_exc


def cosine_similarity(v1: Sequence[float], v2: Sequence[float]) -> float:
    """Cosine similarity between two dense vectors (0.0 when either is empty or mismatched)."""
    a, b = np.asarray(v1, dtype=float), np.asarray(v2, dtype=float)
    denom = np.linalg.norm(a) * np.linalg.norm(b) if a.shape == b.shape else 0.0
    return float(np.clip(np.dot(a, b) / denom, -1.0, 1.0)) if denom else 0.0

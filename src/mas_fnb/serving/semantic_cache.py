"""Multi-Tier Semantic Cache (Module B2.3).

Features:
- Exact hash match (< 1ms).
- Dense vector semantic search using cosine similarity (threshold >= 0.95, latency < 10ms).
- Zero-token and zero-cost instant response for repetitive customer inquiries.
- LRU (Least Recently Used) eviction and TTL (24-hour expiration).
"""

from __future__ import annotations

import hashlib
import logging
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

from mas_fnb.graph.embedding import EmbeddingService, cosine_similarity

logger = logging.getLogger(__name__)


@dataclass
class CacheEntry:
    """Stores cached query vector and corresponding answer."""
    query: str
    vector: list[float]
    response: str
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)
    last_accessed: float = field(default_factory=time.time)
    hit_count: int = 0


@dataclass
class CacheLookupResult:
    """Result of cache lookup with match diagnostic info."""
    hit: bool
    response: str = ""
    similarity: float = 0.0
    latency_ms: float = 0.0
    match_type: str = "none"  # "exact", "semantic", "none"
    metadata: dict[str, Any] = field(default_factory=dict)


class SemanticCache:
    """In-memory multi-tier semantic cache with LRU eviction and TTL."""

    def __init__(
        self,
        similarity_threshold: float = 0.95,
        max_entries: int = 500,
        ttl_seconds: float = 86400.0,  # 24 hours
        embedding_service: EmbeddingService | None = None,
    ) -> None:
        self.threshold = similarity_threshold
        self.max_entries = max_entries
        self.ttl = ttl_seconds
        self.embedding_service = embedding_service or EmbeddingService()

        # Exact hash table: sha256 -> cache_key
        self._exact_index: dict[str, str] = {}
        # LRU ordered dict: cache_key -> CacheEntry
        self._cache: OrderedDict[str, CacheEntry] = OrderedDict()

    @property
    def size(self) -> int:
        """Current number of active entries."""
        return len(self._cache)

    def _hash_query(self, query: str) -> str:
        """Deterministic hash of normalized query string."""
        normalized = query.strip().lower()
        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()

    def get(self, query: str, query_vector: list[float] | None = None) -> CacheLookupResult:
        """Lookup query via exact hash first, then semantic cosine similarity."""
        start_time = time.perf_counter()
        clean_query = query.strip()
        query_hash = self._hash_query(clean_query)
        now = time.time()

        # Fast path: Exact hash match
        if query_hash in self._exact_index:
            cache_key = self._exact_index[query_hash]
            entry = self._cache.get(cache_key)
            if entry and (now - entry.created_at <= self.ttl):
                entry.last_accessed = now
                entry.hit_count += 1
                self._cache.move_to_end(cache_key)
                elapsed_ms = (time.perf_counter() - start_time) * 1000
                logger.debug("Exact cache hit for '%s' in %.2fms", clean_query, elapsed_ms)
                return CacheLookupResult(
                    hit=True,
                    response=entry.response,
                    similarity=1.0,
                    latency_ms=elapsed_ms,
                    match_type="exact",
                    metadata=entry.metadata,
                )

        if not any(now - entry.created_at <= self.ttl for entry in self._cache.values()):
            elapsed_ms = (time.perf_counter() - start_time) * 1000
            return CacheLookupResult(hit=False, latency_ms=elapsed_ms, match_type="none")

        # Slow path: Semantic vector similarity search
        vector = query_vector if (query_vector and len(query_vector) > 0) else self.embedding_service.get_embedding(clean_query)
        best_match: tuple[str, float] | None = None
        best_sim = 0.0

        for key, entry in self._cache.items():
            if now - entry.created_at > self.ttl:
                continue

            sim = cosine_similarity(vector, entry.vector)
            if sim >= self.threshold and sim > best_sim:
                best_sim = sim
                best_match = (key, sim)

        if best_match:
            hit_key, hit_sim = best_match
            matched_entry = self._cache[hit_key]
            matched_entry.last_accessed = now
            matched_entry.hit_count += 1
            self._cache.move_to_end(hit_key)
            elapsed_ms = (time.perf_counter() - start_time) * 1000
            logger.info("Semantic cache hit (sim=%.3f) in %.2fms for '%s'", hit_sim, elapsed_ms, clean_query)
            return CacheLookupResult(
                hit=True,
                response=matched_entry.response,
                similarity=hit_sim,
                latency_ms=elapsed_ms,
                match_type="semantic",
                metadata=matched_entry.metadata,
            )

        elapsed_ms = (time.perf_counter() - start_time) * 1000
        return CacheLookupResult(
            hit=False,
            response="",
            similarity=best_sim,
            latency_ms=elapsed_ms,
            match_type="none",
        )

    def set(
        self,
        query: str,
        response: str,
        query_vector: list[float] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Store query and response in semantic cache with LRU eviction."""
        clean_query = query.strip()
        if not clean_query or not response:
            return

        vector = query_vector if (query_vector and len(query_vector) > 0) else self.embedding_service.get_embedding(clean_query)
        query_hash = self._hash_query(clean_query)
        cache_key = f"cache_{query_hash[:16]}"
        now = time.time()

        # Evict oldest entry if capacity reached
        if len(self._cache) >= self.max_entries and cache_key not in self._cache:
            oldest_key, _ = self._cache.popitem(last=False)
            # Remove hash index pointing to evicted key
            self._exact_index = {h: k for h, k in self._exact_index.items() if k != oldest_key}

        entry = CacheEntry(
            query=clean_query,
            vector=vector,
            response=response,
            metadata=metadata or {},
            created_at=now,
            last_accessed=now,
        )

        self._cache[cache_key] = entry
        self._exact_index[query_hash] = cache_key
        logger.debug("Stored response in semantic cache for '%s' (total=%d)", clean_query, len(self._cache))

    def clear(self) -> None:
        """Flush cache entirely."""
        self._cache.clear()
        self._exact_index.clear()

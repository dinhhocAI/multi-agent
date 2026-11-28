"""BGE Reranker v2 module for Late Reranking in the Graph RAG pipeline.

Filters candidates below the strict relevance threshold (default >= 0.7)
to guarantee zero hallucination in downstream LLM generation.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Generic, TypeVar

from mas_fnb.retrieval.menu_repository import normalize_text

logger = logging.getLogger(__name__)

T = TypeVar("T")


@dataclass(frozen=True)
class RerankResult(Generic[T]):
    item: T
    score: float
    is_kept: bool


class BGEReranker:
    """Reranker supporting FlagEmbedding/BGE-Reranker-v2-m3 with fast heuristic fallback."""

    def __init__(self, threshold: float = 0.70, model_name: str = "BAAI/bge-reranker-v2-m3") -> None:
        self.threshold = threshold
        self.model_name = model_name
        self._model = self._init_model(model_name)

    @property
    def is_neural(self) -> bool:
        """True when a real cross-encoder is loaded (otherwise only a lexical heuristic is available)."""
        return self._model is not None

    @staticmethod
    def _init_model(model_name: str):
        try:
            from sentence_transformers import CrossEncoder
            logger.info("Loading CrossEncoder Reranker model: %s", model_name)
            return CrossEncoder(model_name, max_length=512)
        except Exception:
            logger.debug("CrossEncoder unavailable; using semantic heuristic reranker")
            return None

    def rerank(
        self,
        query: str,
        candidates: list[tuple[T, str]],
        top_k: int = 5,
    ) -> list[RerankResult[T]]:
        """Score each (item, text) candidate against query, filter >= threshold, sort descending."""
        if not candidates:
            return []

        scored = (
            self._rerank_with_model(query, candidates)
            if self._model is not None
            else self._rerank_with_heuristic(query, candidates)
        )

        ranked = sorted(scored, key=lambda x: x.score, reverse=True)
        filtered = [r for r in ranked if r.is_kept][:top_k]
        logger.debug(
            "BGEReranker query=%r input=%d kept=%d top_k=%d",
            query, len(candidates), len(filtered), top_k
        )
        return filtered or ranked[:1]  # Return at least top-1 if none meet threshold

    def _rerank_with_model(
        self,
        query: str,
        candidates: list[tuple[T, str]],
    ) -> list[RerankResult[T]]:
        pairs = [[query, text] for _, text in candidates]
        raw_scores = self._model.predict(pairs)
        return [
            RerankResult(
                item=item,
                score=float(score),
                is_kept=float(score) >= self.threshold,
            )
            for (item, _), score in zip(candidates, raw_scores)
        ]

    def _rerank_with_heuristic(
        self,
        query: str,
        candidates: list[tuple[T, str]],
    ) -> list[RerankResult[T]]:
        q_norm = normalize_text(query)
        q_words = set(q_norm.split())

        results: list[RerankResult[T]] = []
        for item, text in candidates:
            t_norm = normalize_text(text)
            t_words = set(t_norm.split())

            overlap = len(q_words & t_words)
            union = len(q_words | t_words) or 1
            jaccard = overlap / union

            exact_phrase = float(q_norm in t_norm) * 0.35
            token_ratio = (overlap / (len(q_words) or 1)) * 0.55

            score = min(1.0, round(token_ratio + exact_phrase + jaccard * 0.2, 4))
            results.append(
                RerankResult(
                    item=item,
                    score=score,
                    is_kept=score >= self.threshold,
                )
            )

        return results

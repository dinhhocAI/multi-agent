"""Graph RAG retrieval: vector search -> graph expansion -> late reranking (Module B1.2)."""

from __future__ import annotations

import logging
from dataclasses import replace

from mas_fnb.graph.embedding import EmbeddingService
from mas_fnb.graph.models import ChunkNode, GraphRepositoryProtocol, MenuItemNode
from mas_fnb.graph.reranker import BGEReranker
from mas_fnb.graph.seeder import build_seeded_graph
from mas_fnb.retrieval.faq_repository import FaqRepository
from mas_fnb.retrieval.hybrid_retriever import HybridRetriever, RetrievalResult, is_general_menu_query
from mas_fnb.retrieval.menu_repository import MenuRepository

logger = logging.getLogger(__name__)

NEIGHBOUR_WEIGHT = 0.5
RELATED_WEIGHT = 0.25
RELATED_CHUNKS_PER_ENTITY = 2
MIN_SCORE_BY_EMBEDDER = {True: 0.55, False: 0.2}  # keyed by EmbeddingService.uses_gemini


class GraphRagRetriever(HybridRetriever):
    """Searches MenuItem and Chunk vector indexes, expands via graph edges, then reranks."""

    def __init__(
        self,
        menu: MenuRepository,
        faq: FaqRepository,
        graph: GraphRepositoryProtocol,
        embedder: EmbeddingService,
        reranker: BGEReranker,
        result_limit: int = 6,
    ) -> None:
        super().__init__(menu, faq, result_limit)
        self.graph_db = graph
        self.embedder = embedder
        self.reranker = reranker
        self.min_score = MIN_SCORE_BY_EMBEDDER[embedder.uses_gemini]

    @classmethod
    def from_default_paths(cls) -> GraphRagRetriever:
        from mas_fnb.config import FAQ_CSV, MENU_CSV, RERANK_THRESHOLD

        embedder = EmbeddingService()
        return cls(
            MenuRepository(MENU_CSV),
            FaqRepository(FAQ_CSV),
            build_seeded_graph(embedder),
            embedder,
            BGEReranker(threshold=RERANK_THRESHOLD),
        )

    def search(self, query: str) -> list[RetrievalResult]:
        vector = self.embedder.embed_text(query)
        direct = self._vector_search(vector)
        pool = direct + self._expand(direct)
        vector_results = self._rank(query, pool)[: self.result_limit] if pool else []
        lexical_results = super().search(query)

        has_strong_doc = any(r.domain == "document" for r in lexical_results)
        if is_general_menu_query(query) and not has_strong_doc and sum(1 for r in lexical_results if r.domain == "menu") >= 4:
            logger.debug(
                "GraphRagRetriever query=%r general menu -> preserving %d diversified lexical results",
                query,
                len(lexical_results),
            )
            return lexical_results

        if not vector_results:
            logger.debug(
                "GraphRagRetriever query=%r direct=0 -> falling back to hybrid lexical (%d results)",
                query,
                len(lexical_results),
            )
            return lexical_results

        limit = max(self.result_limit, 8) if has_strong_doc else self.result_limit
        doc_lexical = [r for r in lexical_results if r.domain == "document"][:2]
        seen: set[tuple[str, str]] = set()
        merged: list[RetrievalResult] = []
        for item in [*doc_lexical, *lexical_results[: max(1, self.result_limit // 2)], *vector_results, *lexical_results]:
            key = (item.domain, item.title)
            if key not in seen:
                seen.add(key)
                merged.append(item)
            if len(merged) >= limit:
                break

        logger.debug(
            "GraphRagRetriever query=%r direct=%d pool=%d lexical=%d final=%d",
            query,
            len(direct),
            len(pool),
            len(lexical_results),
            len(merged),
        )
        return merged

    def _vector_search(self, vector: list[float]) -> list[RetrievalResult]:
        limit = self.result_limit * 2
        menu_hits = self.graph_db.search_menu_items_vector(vector, limit, self.min_score)
        chunk_hits = self.graph_db.search_chunks_vector(vector, limit, self.min_score)
        return self._menu_results(menu_hits, "menu.csv (vector)") + [
            self._chunk_result(chunk, score) for chunk, score in chunk_hits
        ]

    def _expand(self, direct: list[RetrievalResult]) -> list[RetrievalResult]:
        """Follow PREV/NEXT, MENTIONS and BELONGS_TO edges from every direct hit."""
        chunk_ids = {hit.node_id for hit in direct if hit.domain != "menu"}
        menu_ids = {hit.node_id for hit in direct if hit.domain == "menu"}
        scores = {hit.node_id: hit.score for hit in direct}
        neighbours = [
            self._chunk_result(chunk, scores[chunk_id] * NEIGHBOUR_WEIGHT)
            for chunk_id in chunk_ids
            for chunk in (self.graph_db.get_prev_chunk(chunk_id), self.graph_db.get_next_chunk(chunk_id))
            if chunk is not None
        ]
        related = [
            self._chunk_result(chunk, scores[chunk_id] * RELATED_WEIGHT)
            for chunk_id in chunk_ids
            for entity in self.graph_db.get_chunk_entities(chunk_id)
            for chunk in self.graph_db.get_entity_chunks(entity.id)[:RELATED_CHUNKS_PER_ENTITY]
            if chunk.id != chunk_id
        ]
        siblings = self._menu_results(
            [
                (item, scores[menu_id] * RELATED_WEIGHT)
                for menu_id in menu_ids
                for item in self._category_siblings(menu_id)
            ],
            "menu.csv (graph expansion)",
        )
        return neighbours + related + siblings

    def _category_siblings(self, menu_id: str) -> list[MenuItemNode]:
        item = self.graph_db.get_menu_item(menu_id)
        return self.graph_db.get_category_items(item.category_id) if item is not None else []

    def _rank(self, query: str, pool: list[RetrievalResult]) -> list[RetrievalResult]:
        best: dict[tuple[str, str], RetrievalResult] = {}
        for result in sorted(pool, key=lambda r: r.score, reverse=True):
            best.setdefault((result.domain, result.title), result)
        unique = list(best.values())
        return self._neural_rerank(query, unique) if self.reranker.is_neural else unique

    def _neural_rerank(self, query: str, candidates: list[RetrievalResult]) -> list[RetrievalResult]:
        reranked = self.reranker.rerank(query, [(c, f"{c.title} {c.content}") for c in candidates], self.result_limit)
        return [replace(r.item, score=r.score) for r in reranked]

    def _menu_results(self, hits: list[tuple[MenuItemNode, float]], source: str) -> list[RetrievalResult]:
        """One result per dish name (all sizes), scored by its best-matching size."""
        best: dict[str, tuple[MenuItemNode, float]] = {}
        for item, score in sorted(hits, key=lambda hit: hit[1]):
            best[item.item_name] = (item, score)
        return [
            RetrievalResult(
                "menu",
                name,
                "; ".join(f"{m.size} {m.price_vnd:,} VND" for m in self.menu.search(name)),
                score,
                source,
                item.id,
            )
            for name, (item, score) in best.items()
        ]

    @staticmethod
    def _chunk_result(chunk: ChunkNode, score: float) -> RetrievalResult:
        is_faq = chunk.text.startswith("Q:")
        title, _, body = chunk.text.partition("\n")
        return RetrievalResult(
            "faq" if is_faq else "document",
            title.removeprefix("Q: ") if is_faq else title.lstrip("# "),
            body.removeprefix("A: ") if is_faq else chunk.text,
            score,
            chunk.source,
            chunk.id,
        )

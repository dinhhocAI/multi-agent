"""High-performance in-memory Graph Repository for local testing and offline execution.

Provides an isolated, non-persistent graph environment that implements
the full GraphRepositoryProtocol without external database dependencies.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from mas_fnb.graph.embedding import cosine_similarity
from mas_fnb.graph.models import (
    CategoryNode,
    ChunkNode,
    EntityNode,
    MenuItemNode,
)
from mas_fnb.retrieval.menu_repository import normalize_text


class InMemoryGraphRepository:
    """In-memory Graph Store adhering to GraphRepositoryProtocol."""

    def __init__(self) -> None:
        self._categories: dict[str, CategoryNode] = {}
        self._menu_items: dict[str, MenuItemNode] = {}
        self._chunks: dict[str, ChunkNode] = {}
        self._entities: dict[str, EntityNode] = {}

        # Directed Edges
        self._next_edges: dict[str, str] = {}  # source_chunk_id -> target_chunk_id
        self._prev_edges: dict[str, str] = {}  # target_chunk_id -> source_chunk_id
        self._mentions_edges: dict[str, set[str]] = defaultdict(set)  # chunk_id -> {entity_ids}
        self._entity_mentions: dict[str, set[str]] = defaultdict(set)  # entity_id -> {chunk_ids}
        self._belongs_to_edges: dict[str, str] = {}  # item_id -> category_id
        self._category_items: dict[str, set[str]] = defaultdict(set)  # category_id -> {item_ids}

    def initialize_schema(self) -> None:
        """No-op for in-memory implementation."""
        pass

    def clear(self) -> None:
        """Clear all nodes and relationships."""
        self._categories.clear()
        self._menu_items.clear()
        self._chunks.clear()
        self._entities.clear()
        self._next_edges.clear()
        self._prev_edges.clear()
        self._mentions_edges.clear()
        self._entity_mentions.clear()
        self._belongs_to_edges.clear()
        self._category_items.clear()

    # Node operations
    def save_category(self, category: CategoryNode) -> None:
        self._categories[category.id] = category

    def save_menu_item(self, item: MenuItemNode) -> None:
        self._menu_items[item.id] = item

    def save_chunk(self, chunk: ChunkNode) -> None:
        self._chunks[chunk.id] = chunk

    def save_entity(self, entity: EntityNode) -> None:
        self._entities[entity.id] = entity

    # Relationship operations
    def link_next(self, source_chunk_id: str, target_chunk_id: str) -> None:
        self._next_edges[source_chunk_id] = target_chunk_id
        self._prev_edges[target_chunk_id] = source_chunk_id

    def link_mentions(self, chunk_id: str, entity_id: str) -> None:
        self._mentions_edges[chunk_id].add(entity_id)
        self._entity_mentions[entity_id].add(chunk_id)

    def link_belongs_to(self, menu_item_id: str, category_id: str) -> None:
        self._belongs_to_edges[menu_item_id] = category_id
        self._category_items[category_id].add(menu_item_id)

    # Retrieval operations
    def get_category(self, category_id: str) -> CategoryNode | None:
        return self._categories.get(category_id)

    def get_menu_item(self, item_id: str) -> MenuItemNode | None:
        return self._menu_items.get(item_id)

    def get_chunk(self, chunk_id: str) -> ChunkNode | None:
        return self._chunks.get(chunk_id)

    def get_entity(self, entity_id: str) -> EntityNode | None:
        return self._entities.get(entity_id)

    # Traversals
    def get_next_chunk(self, chunk_id: str) -> ChunkNode | None:
        next_id = self._next_edges.get(chunk_id)
        return self._chunks.get(next_id) if next_id else None

    def get_prev_chunk(self, chunk_id: str) -> ChunkNode | None:
        prev_id = self._prev_edges.get(chunk_id)
        return self._chunks.get(prev_id) if prev_id else None

    def get_chunk_entities(self, chunk_id: str) -> list[EntityNode]:
        entity_ids = self._mentions_edges.get(chunk_id, set())
        return [self._entities[eid] for eid in entity_ids if eid in self._entities]

    def get_entity_chunks(self, entity_id: str) -> list[ChunkNode]:
        chunk_ids = self._entity_mentions.get(entity_id, set())
        return [self._chunks[cid] for cid in chunk_ids if cid in self._chunks]

    def get_category_items(self, category_id: str) -> list[MenuItemNode]:
        item_ids = self._category_items.get(category_id, set())
        return [self._menu_items[iid] for iid in item_ids if iid in self._menu_items]

    # Search
    def search_chunks_fulltext(self, query: str, limit: int = 5) -> list[ChunkNode]:
        query_terms = set(normalize_text(query).split())
        if not query_terms:
            return []

        scored = [
            (len(query_terms.intersection(normalize_text(c.text).split())), c)
            for c in self._chunks.values()
        ]
        return [c for score, c in sorted(scored, key=lambda p: p[0], reverse=True)[:limit] if score > 0]

    def search_menu_items_fulltext(self, query: str, limit: int = 5) -> list[MenuItemNode]:
        query_terms = set(normalize_text(query).split())
        if not query_terms:
            return []

        def _item_score(item: MenuItemNode) -> int:
            corpus = f"{item.item_name} {item.ingredients} {item.description}"
            item_tokens = set(normalize_text(corpus).split())
            return len(query_terms.intersection(item_tokens))

        scored = [(_item_score(item), item) for item in self._menu_items.values()]
        return [item for score, item in sorted(scored, key=lambda p: p[0], reverse=True)[:limit] if score > 0]

    def search_chunks_vector(
        self,
        embedding: list[float],
        limit: int = 5,
        min_score: float = 0.0,
    ) -> list[tuple[ChunkNode, float]]:
        return self._top_by_vector(self._chunks.values(), embedding, limit, min_score)

    def search_menu_items_vector(
        self,
        embedding: list[float],
        limit: int = 5,
        min_score: float = 0.0,
    ) -> list[tuple[MenuItemNode, float]]:
        return self._top_by_vector(self._menu_items.values(), embedding, limit, min_score)

    @staticmethod
    def _top_by_vector[NodeT: (ChunkNode, MenuItemNode)](
        nodes: Iterable[NodeT],
        embedding: list[float],
        limit: int,
        min_score: float,
    ) -> list[tuple[NodeT, float]]:
        scored = [(node, cosine_similarity(embedding, node.embedding)) for node in nodes if node.embedding]
        kept = [pair for pair in scored if pair[1] >= min_score]
        return sorted(kept, key=lambda pair: pair[1], reverse=True)[:limit]

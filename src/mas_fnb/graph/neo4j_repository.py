"""Production Neo4j Graph Database implementation of GraphRepositoryProtocol.

Utilizes parameterized Cypher queries, connection pooling, and native
Neo4j 5+ Fulltext and Vector indexes.
"""

from __future__ import annotations

import logging
from typing import Any

from neo4j import Driver, GraphDatabase, Record

from mas_fnb.config import (
    GRAPH_SIMILARITY_METRIC,
    GRAPH_VECTOR_DIM,
    NEO4J_DATABASE,
    NEO4J_PASSWORD,
    NEO4J_URI,
    NEO4J_USERNAME,
)
from mas_fnb.graph.models import (
    CategoryNode,
    ChunkNode,
    EntityNode,
    EntityType,
    MenuItemNode,
)

logger = logging.getLogger(__name__)


def _record_to_category(rec: Record) -> CategoryNode:
    props = rec["c"]
    return CategoryNode(id=props["id"], name=props["name"])


def _record_to_menu_item(rec: Record) -> MenuItemNode:
    props = rec["m"]
    return MenuItemNode(
        id=props["id"],
        item_name=props["item_name"],
        category_id=props.get("category_id", ""),
        size=props.get("size", ""),
        price=int(props.get("price", 0)),
        ingredients=props.get("ingredients", ""),
        description=props.get("description", ""),
        embedding=list(props.get("embedding", [])),
    )


def _record_to_chunk(rec: Record) -> ChunkNode:
    props = rec["node"] if "node" in rec else rec["c"]
    return ChunkNode(
        id=props["id"],
        text=props["text"],
        source=props.get("source", ""),
        chunk_index=int(props.get("chunk_index", 0)),
        language=props.get("language", "vi"),
        embedding=list(props.get("embedding", [])),
    )


def _record_to_entity(rec: Record) -> EntityNode:
    props = rec["e"]
    return EntityNode(
        id=props["id"],
        name=props["name"],
        entity_type=EntityType(props["entity_type"]),
    )


class Neo4jGraphRepository:
    """Manages persistent Graph Storage in Neo4j with Cypher queries."""

    def __init__(
        self,
        uri: str = NEO4J_URI,
        username: str = NEO4J_USERNAME,
        password: str = NEO4J_PASSWORD,
        database: str = NEO4J_DATABASE,
        driver: Driver | None = None,
    ) -> None:
        self.database = database
        self._driver = driver or GraphDatabase.driver(uri, auth=(username, password))

    def close(self) -> None:
        """Close the underlying Neo4j driver connection pool."""
        self._driver.close()

    def _execute_write(self, cypher: str, parameters: dict[str, Any] | None = None) -> None:
        with self._driver.session(database=self.database) as session:
            session.run(cypher, parameters or {})

    def _execute_read(self, cypher: str, parameters: dict[str, Any] | None = None) -> list[Record]:
        with self._driver.session(database=self.database) as session:
            result = session.run(cypher, parameters or {})
            return list(result)

    def initialize_schema(self) -> None:
        """Create unique key constraints and search indexes."""
        constraints = [
            "CREATE CONSTRAINT IF NOT EXISTS FOR (c:Category) REQUIRE c.id IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (m:MenuItem) REQUIRE m.id IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (k:Chunk) REQUIRE k.id IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (e:Entity) REQUIRE e.id IS UNIQUE",
        ]
        for c in constraints:
            try:
                self._execute_write(c)
            except Exception as err:
                logger.warning("Constraint creation notice: %s", err)

        vector_options = (
            f"OPTIONS {{indexConfig: {{`vector.dimensions`: {GRAPH_VECTOR_DIM}, "
            f"`vector.similarity_function`: '{GRAPH_SIMILARITY_METRIC}'}}}}"
        )
        indexes = [
            "CREATE FULLTEXT INDEX chunk_fulltext_idx IF NOT EXISTS FOR (c:Chunk) ON EACH [c.text]",
            "CREATE FULLTEXT INDEX menu_fulltext_idx IF NOT EXISTS FOR (m:MenuItem) ON EACH [m.item_name, m.ingredients, m.description]",
            f"CREATE VECTOR INDEX chunk_vector_idx IF NOT EXISTS FOR (c:Chunk) ON (c.embedding) {vector_options}",
            f"CREATE VECTOR INDEX menu_vector_idx IF NOT EXISTS FOR (m:MenuItem) ON (m.embedding) {vector_options}",
        ]
        for idx in indexes:
            try:
                self._execute_write(idx)
            except Exception as err:
                logger.warning("Index creation notice: %s", err)

    def clear(self) -> None:
        """Delete all nodes and relationships in the active database."""
        self._execute_write("MATCH (n) DETACH DELETE n")

    # Node operations
    def save_category(self, category: CategoryNode) -> None:
        cypher = "MERGE (c:Category {id: $id}) SET c.name = $name"
        self._execute_write(cypher, category.model_dump())

    def save_menu_item(self, item: MenuItemNode) -> None:
        cypher = (
            "MERGE (m:MenuItem {id: $id}) "
            "SET m.item_name = $item_name, m.category_id = $category_id, "
            "m.size = $size, m.price = $price, m.ingredients = $ingredients, "
            "m.description = $description, m.embedding = $embedding"
        )
        self._execute_write(cypher, item.model_dump())

    def save_chunk(self, chunk: ChunkNode) -> None:
        cypher = (
            "MERGE (c:Chunk {id: $id}) "
            "SET c.text = $text, c.source = $source, "
            "c.chunk_index = $chunk_index, c.language = $language, "
            "c.embedding = $embedding"
        )
        self._execute_write(cypher, chunk.model_dump())

    def save_entity(self, entity: EntityNode) -> None:
        cypher = (
            "MERGE (e:Entity {id: $id}) "
            "SET e.name = $name, e.entity_type = $entity_type"
        )
        data = entity.model_dump()
        data["entity_type"] = entity.entity_type.value
        self._execute_write(cypher, data)

    # Relationships
    def link_next(self, source_chunk_id: str, target_chunk_id: str) -> None:
        cypher = (
            "MATCH (a:Chunk {id: $source_id}), (b:Chunk {id: $target_id}) "
            "MERGE (a)-[:NEXT]->(b)"
        )
        self._execute_write(cypher, {"source_id": source_chunk_id, "target_id": target_chunk_id})

    def link_mentions(self, chunk_id: str, entity_id: str) -> None:
        cypher = (
            "MATCH (c:Chunk {id: $chunk_id}), (e:Entity {id: $entity_id}) "
            "MERGE (c)-[:MENTIONS]->(e)"
        )
        self._execute_write(cypher, {"chunk_id": chunk_id, "entity_id": entity_id})

    def link_belongs_to(self, menu_item_id: str, category_id: str) -> None:
        cypher = (
            "MATCH (m:MenuItem {id: $menu_item_id}), (c:Category {id: $category_id}) "
            "MERGE (m)-[:BELONGS_TO]->(c)"
        )
        self._execute_write(cypher, {"menu_item_id": menu_item_id, "category_id": category_id})

    # Node retrievals
    def get_category(self, category_id: str) -> CategoryNode | None:
        records = self._execute_read("MATCH (c:Category {id: $id}) RETURN c", {"id": category_id})
        return _record_to_category(records[0]) if records else None

    def get_menu_item(self, item_id: str) -> MenuItemNode | None:
        records = self._execute_read("MATCH (m:MenuItem {id: $id}) RETURN m", {"id": item_id})
        return _record_to_menu_item(records[0]) if records else None

    def get_chunk(self, chunk_id: str) -> ChunkNode | None:
        records = self._execute_read("MATCH (c:Chunk {id: $id}) RETURN c AS node", {"id": chunk_id})
        return _record_to_chunk(records[0]) if records else None

    def get_entity(self, entity_id: str) -> EntityNode | None:
        records = self._execute_read("MATCH (e:Entity {id: $id}) RETURN e", {"id": entity_id})
        return _record_to_entity(records[0]) if records else None

    # Traversals
    def get_next_chunk(self, chunk_id: str) -> ChunkNode | None:
        cypher = "MATCH (c:Chunk {id: $id})-[:NEXT]->(n:Chunk) RETURN n AS node"
        records = self._execute_read(cypher, {"id": chunk_id})
        return _record_to_chunk(records[0]) if records else None

    def get_prev_chunk(self, chunk_id: str) -> ChunkNode | None:
        cypher = "MATCH (p:Chunk)-[:NEXT]->(c:Chunk {id: $id}) RETURN p AS node"
        records = self._execute_read(cypher, {"id": chunk_id})
        return _record_to_chunk(records[0]) if records else None

    def get_chunk_entities(self, chunk_id: str) -> list[EntityNode]:
        cypher = "MATCH (c:Chunk {id: $id})-[:MENTIONS]->(e:Entity) RETURN e"
        return [_record_to_entity(r) for r in self._execute_read(cypher, {"id": chunk_id})]

    def get_entity_chunks(self, entity_id: str) -> list[ChunkNode]:
        cypher = "MATCH (c:Chunk)-[:MENTIONS]->(e:Entity {id: $id}) RETURN c AS node"
        return [_record_to_chunk(r) for r in self._execute_read(cypher, {"id": entity_id})]

    def get_category_items(self, category_id: str) -> list[MenuItemNode]:
        cypher = "MATCH (m:MenuItem)-[:BELONGS_TO]->(c:Category {id: $id}) RETURN m"
        return [_record_to_menu_item(r) for r in self._execute_read(cypher, {"id": category_id})]

    # Search
    def search_chunks_fulltext(self, query: str, limit: int = 5) -> list[ChunkNode]:
        cypher = (
            "CALL db.index.fulltext.queryNodes('chunk_fulltext_idx', $query) "
            "YIELD node, score RETURN node ORDER BY score DESC LIMIT $limit"
        )
        try:
            records = self._execute_read(cypher, {"query": query, "limit": limit})
            return [_record_to_chunk(r) for r in records]
        except Exception as err:
            logger.warning("Neo4j fulltext query fallback: %s", err)
            fallback_cypher = "MATCH (c:Chunk) WHERE c.text CONTAINS $query RETURN c AS node LIMIT $limit"
            records = self._execute_read(fallback_cypher, {"query": query, "limit": limit})
            return [_record_to_chunk(r) for r in records]

    def search_menu_items_fulltext(self, query: str, limit: int = 5) -> list[MenuItemNode]:
        cypher = (
            "CALL db.index.fulltext.queryNodes('menu_fulltext_idx', $query) "
            "YIELD node, score RETURN node AS m ORDER BY score DESC LIMIT $limit"
        )
        try:
            records = self._execute_read(cypher, {"query": query, "limit": limit})
            return [_record_to_menu_item(r) for r in records]
        except Exception as err:
            logger.warning("Neo4j menu fulltext query fallback: %s", err)
            fallback_cypher = (
                "MATCH (m:MenuItem) WHERE m.item_name CONTAINS $query "
                "OR m.description CONTAINS $query RETURN m LIMIT $limit"
            )
            records = self._execute_read(fallback_cypher, {"query": query, "limit": limit})
            return [_record_to_menu_item(r) for r in records]

    def search_chunks_vector(
        self,
        embedding: list[float],
        limit: int = 5,
        min_score: float = 0.0,
    ) -> list[tuple[ChunkNode, float]]:
        cypher = (
            "CALL db.index.vector.queryNodes('chunk_vector_idx', $limit, $embedding) "
            "YIELD node, score WHERE score >= $min_score "
            "RETURN node, score ORDER BY score DESC"
        )
        try:
            records = self._execute_read(
                cypher,
                {"embedding": embedding, "limit": limit, "min_score": min_score},
            )
            return [(_record_to_chunk(r), float(r["score"])) for r in records]
        except Exception as err:
            logger.warning("Neo4j vector query error: %s", err)
            return []

    def search_menu_items_vector(
        self,
        embedding: list[float],
        limit: int = 5,
        min_score: float = 0.0,
    ) -> list[tuple[MenuItemNode, float]]:
        cypher = (
            "CALL db.index.vector.queryNodes('menu_vector_idx', $limit, $embedding) "
            "YIELD node AS m, score WHERE score >= $min_score "
            "RETURN m, score ORDER BY score DESC"
        )
        try:
            records = self._execute_read(
                cypher,
                {"embedding": embedding, "limit": limit, "min_score": min_score},
            )
            return [(_record_to_menu_item(r), float(r["score"])) for r in records]
        except Exception as err:
            logger.warning("Neo4j menu vector query error: %s", err)
            return []

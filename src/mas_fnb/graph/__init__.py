"""Highlands Coffee Knowledge Graph package.

Exposes schema models, repository implementations, and data seeder.
"""

from mas_fnb.config import (
    GRAPH_SIMILARITY_METRIC,
    GRAPH_VECTOR_DIM,
    NEO4J_DATABASE,
    NEO4J_PASSWORD,
    NEO4J_URI,
    NEO4J_USERNAME,
)
from mas_fnb.graph.memory_repository import InMemoryGraphRepository
from mas_fnb.graph.models import (
    CategoryNode,
    ChunkNode,
    EntityNode,
    EntityType,
    GraphRelation,
    GraphRepositoryProtocol,
    MenuItemNode,
    RelationType,
)
from mas_fnb.graph.neo4j_repository import Neo4jGraphRepository
from mas_fnb.graph.seeder import GraphSeeder, build_seeded_graph, load_into_graph

__all__ = [
    "CategoryNode",
    "MenuItemNode",
    "ChunkNode",
    "EntityNode",
    "EntityType",
    "RelationType",
    "GraphRelation",
    "GraphRepositoryProtocol",
    "InMemoryGraphRepository",
    "Neo4jGraphRepository",
    "GraphSeeder",
    "build_seeded_graph",
    "load_into_graph",
    "NEO4J_URI",
    "NEO4J_USERNAME",
    "NEO4J_PASSWORD",
    "NEO4J_DATABASE",
    "GRAPH_VECTOR_DIM",
    "GRAPH_SIMILARITY_METRIC",
]

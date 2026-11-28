"""Strict Graph Schema models, enums, and repository protocol for Highlands Coffee Knowledge Base.

Defines all node entities, relationships, and the swappable repository interface
with Pydantic v2 validation and full type-safety.
"""

from __future__ import annotations

from enum import Enum
from typing import Protocol, runtime_checkable
from pydantic import BaseModel, ConfigDict, Field


class EntityType(str, Enum):
    """Semantic classifications for knowledge graph entities."""
    MENU_ITEM = "MENU_ITEM"
    CATEGORY = "CATEGORY"
    POLICY = "POLICY"
    AMENITY = "AMENITY"
    PAYMENT = "PAYMENT"
    LOCATION = "LOCATION"


class RelationType(str, Enum):
    """Directed relationship types supported by the knowledge graph."""
    NEXT = "NEXT"
    MENTIONS = "MENTIONS"
    BELONGS_TO = "BELONGS_TO"


class CategoryNode(BaseModel):
    """Represents a beverage or food menu category."""
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(min_length=1, description="Unique normalized category ID (e.g., 'cat_ca_phe')")
    name: str = Field(min_length=1, description="Display name of category (e.g., 'Cà phê phin')")


class MenuItemNode(BaseModel):
    """Represents a specific menu offering with sizing, pricing, and ingredients."""
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(min_length=1, description="Unique item identifier combining name and size")
    item_name: str = Field(min_length=1, description="Official name of the beverage/food item")
    category_id: str = Field(min_length=1, description="Referenced Category ID")
    size: str = Field(default="", description="Cup size label (Nhỏ 12oz, Vừa 16oz, Lớn 20oz, etc.)")
    price: int = Field(ge=0, description="Price in VND")
    ingredients: str = Field(default="", description="Key ingredients or flavor descriptors")
    description: str = Field(default="", description="Detailed marketing description or notes")
    embedding: list[float] = Field(default_factory=list, description="Optional dense vector embedding")


class ChunkNode(BaseModel):
    """Represents a discrete text chunk from FAQs, policies, or internal guidebooks."""
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(min_length=1, description="Unique chunk ID (e.g., 'chunk_wifi_0')")
    text: str = Field(min_length=1, description="Raw chunk textual content")
    source: str = Field(min_length=1, description="Origin document or source filename")
    chunk_index: int = Field(ge=0, description="0-indexed position within the document chain")
    language: str = Field(default="vi", description="Language code ('vi' or 'en')")
    embedding: list[float] = Field(default_factory=list, description="Dense vector representation")


class EntityNode(BaseModel):
    """Extracted real-world or domain concept mentioned in text chunks."""
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(min_length=1, description="Unique entity ID (e.g., 'ent_momo')")
    name: str = Field(min_length=1, description="Canonical surface name of entity")
    entity_type: EntityType = Field(description="Classified entity semantic type")


class GraphRelation(BaseModel):
    """Generic directed relationship connecting two nodes."""
    model_config = ConfigDict(frozen=True, extra="forbid")

    source_id: str = Field(min_length=1, description="Starting node ID")
    target_id: str = Field(min_length=1, description="Destination node ID")
    rel_type: RelationType = Field(description="Relationship edge label")


@runtime_checkable
class GraphRepositoryProtocol(Protocol):
    """Core interface for storing and traversing knowledge graph nodes and edges."""

    def initialize_schema(self) -> None: ...
    def clear(self) -> None: ...

    # Node insertions
    def save_category(self, category: CategoryNode) -> None: ...
    def save_menu_item(self, item: MenuItemNode) -> None: ...
    def save_chunk(self, chunk: ChunkNode) -> None: ...
    def save_entity(self, entity: EntityNode) -> None: ...

    # Relationship linking
    def link_next(self, source_chunk_id: str, target_chunk_id: str) -> None: ...
    def link_mentions(self, chunk_id: str, entity_id: str) -> None: ...
    def link_belongs_to(self, menu_item_id: str, category_id: str) -> None: ...

    # Node retrievals
    def get_category(self, category_id: str) -> CategoryNode | None: ...
    def get_menu_item(self, item_id: str) -> MenuItemNode | None: ...
    def get_chunk(self, chunk_id: str) -> ChunkNode | None: ...
    def get_entity(self, entity_id: str) -> EntityNode | None: ...

    # Graph Traversals
    def get_next_chunk(self, chunk_id: str) -> ChunkNode | None: ...
    def get_prev_chunk(self, chunk_id: str) -> ChunkNode | None: ...
    def get_chunk_entities(self, chunk_id: str) -> list[EntityNode]: ...
    def get_entity_chunks(self, entity_id: str) -> list[ChunkNode]: ...
    def get_category_items(self, category_id: str) -> list[MenuItemNode]: ...

    # Search capabilities
    def search_chunks_fulltext(self, query: str, limit: int = 5) -> list[ChunkNode]: ...
    def search_menu_items_fulltext(self, query: str, limit: int = 5) -> list[MenuItemNode]: ...
    def search_chunks_vector(
        self,
        embedding: list[float],
        limit: int = 5,
        min_score: float = 0.0,
    ) -> list[tuple[ChunkNode, float]]: ...
    def search_menu_items_vector(
        self,
        embedding: list[float],
        limit: int = 5,
        min_score: float = 0.0,
    ) -> list[tuple[MenuItemNode, float]]: ...

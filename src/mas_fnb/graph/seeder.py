"""Ingestion pipeline and runtime bootstrap populating the Knowledge Graph.

Extracts nodes (Category, MenuItem, Chunk, Entity) and links relationships
(NEXT, MENTIONS, BELONGS_TO) without complex if/else chains.
"""

from __future__ import annotations

import csv
import logging
import os
import re
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from mas_fnb.config import DOCUMENTS_DIR, FAQ_CSV, MENU_CSV
from mas_fnb.graph.models import (
    CategoryNode,
    ChunkNode,
    EntityNode,
    EntityType,
    GraphRepositoryProtocol,
    MenuItemNode,
)
from mas_fnb.retrieval.menu_repository import normalize_text

if TYPE_CHECKING:
    from mas_fnb.graph.embedding import EmbeddingService
    from mas_fnb.graph.ingestion import IngestionResult

logger = logging.getLogger(__name__)


def _slugify(text: str) -> str:
    """Produce clean, deterministic alphanumeric IDs."""
    normalized = normalize_text(text)
    slug = re.sub(r"[^a-z0-9]+", "_", normalized).strip("_")
    return slug or "id"


# Semantic mapping for domain entities across FAQs and Store Policies
KNOWN_ENTITIES: tuple[tuple[str, str, EntityType], ...] = (
    ("wifi", "Wi-Fi", EntityType.AMENITY),
    ("camonquykhach", "Mật khẩu camonquykhach", EntityType.AMENITY),
    ("o cam dien", "Ổ cắm điện", EntityType.AMENITY),
    ("may lanh", "Phòng máy lạnh", EntityType.AMENITY),
    ("ngoai troi", "Khu vực ngoài trời", EntityType.AMENITY),
    ("gui xe", "Bãi gửi xe máy", EntityType.AMENITY),
    ("do xe", "Chỗ đỗ xe ô tô", EntityType.AMENITY),
    ("tien mat", "Tiền mặt", EntityType.PAYMENT),
    ("the ngan hang", "Thẻ ngân hàng", EntityType.PAYMENT),
    ("vi dien tu", "Ví điện tử", EntityType.PAYMENT),
    ("momo", "Ví MoMo", EntityType.PAYMENT),
    ("zalopay", "ZaloPay", EntityType.PAYMENT),
    ("shopeepay", "ShopeePay", EntityType.PAYMENT),
    ("vnpay", "VNPay QR", EntityType.PAYMENT),
    ("vietqr", "VietQR", EntityType.PAYMENT),
    ("apple pay", "Apple Pay", EntityType.PAYMENT),
    ("samsung pay", "Samsung Pay", EntityType.PAYMENT),
    ("hoa don do", "Hóa đơn đỏ VAT", EntityType.POLICY),
    ("vat", "Hóa đơn VAT", EntityType.POLICY),
    ("thu cung", "Chính sách thú cưng", EntityType.POLICY),
    ("hut thuoc", "Quy định hút thuốc", EntityType.POLICY),
    ("do an ngoai", "Quy định đồ ăn bên ngoài", EntityType.POLICY),
    ("diem sen", "Điểm Sen Highlands", EntityType.POLICY),
    ("mang ly ca nhan", "Ưu đãi bình cá nhân", EntityType.POLICY),
    ("takeaway", "Bán mang đi", EntityType.POLICY),
    ("dat ban", "Đặt bàn trước", EntityType.POLICY),
    ("doi tra", "Chính sách đổi trả đồ uống", EntityType.POLICY),
    ("1900 1755", "Hotline CSKH 1900 1755", EntityType.LOCATION),
)


class GraphSeeder:
    """Seeds graph data from CSV knowledge files into any GraphRepositoryProtocol."""

    def __init__(self, repository: GraphRepositoryProtocol) -> None:
        self.repository = repository

    def seed_menu(self, csv_path: str | Path) -> tuple[int, int]:
        """Load categories and menu items, connecting (MenuItem)-[:BELONGS_TO]->(Category)."""
        path = Path(csv_path)
        categories_created = 0
        items_created = 0
        seen_categories: set[str] = set()

        with path.open("r", encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            for row in reader:
                cat_raw = row.get("category", "").strip() or "Khác"
                cat_id = f"cat_{_slugify(cat_raw)}"

                if cat_id not in seen_categories:
                    cat_node = CategoryNode(id=cat_id, name=cat_raw)
                    self.repository.save_category(cat_node)
                    seen_categories.add(cat_id)
                    categories_created += 1

                item_name = row.get("item_name", "").strip()
                size = row.get("size", "").strip()
                price_raw = row.get("price_vnd") or row.get("price", "0")
                price = int(str(price_raw).strip() or 0)
                ingredients = row.get("option", "").strip() or row.get("ingredients", "").strip()
                description = row.get("description", "").strip()

                item_id = f"item_{_slugify(item_name)}_{_slugify(size)}"
                item_node = MenuItemNode(
                    id=item_id,
                    item_name=item_name,
                    category_id=cat_id,
                    size=size,
                    price=price,
                    ingredients=ingredients,
                    description=description,
                )
                self.repository.save_menu_item(item_node)
                self.repository.link_belongs_to(item_node.id, cat_id)
                items_created += 1

        return categories_created, items_created

    def seed_faq(self, csv_path: str | Path) -> tuple[int, int, int]:
        """Chunk FAQs, link sequential chunks with NEXT, and link MENTIONS to entities."""
        path = Path(csv_path)
        chunks_created = 0
        next_links_created = 0
        mentions_created = 0

        grouped_faqs: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
        with path.open("r", encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            for row in reader:
                cat = row.get("category", "general").strip()
                lang = row.get("language", "vi").strip()
                grouped_faqs[(cat, lang)].append(row)

        for (cat, lang), rows in grouped_faqs.items():
            prev_chunk_id: str = ""
            for idx, row in enumerate(rows):
                chunk_id = f"chunk_{_slugify(cat)}_{lang}_{idx}"
                q = row.get("question", "").strip()
                a = row.get("answer", "").strip()
                src = row.get("source", "faq.csv").strip()

                chunk_text = f"Q: {q}\nA: {a}"
                chunk_node = ChunkNode(
                    id=chunk_id,
                    text=chunk_text,
                    source=src,
                    chunk_index=idx,
                    language=lang,
                )
                self.repository.save_chunk(chunk_node)
                chunks_created += 1

                if prev_chunk_id:
                    self.repository.link_next(prev_chunk_id, chunk_id)
                    next_links_created += 1
                prev_chunk_id = chunk_id

                norm_chunk = normalize_text(chunk_text)
                for keyword, ent_name, ent_type in KNOWN_ENTITIES:
                    if keyword in norm_chunk:
                        ent_id = f"ent_{_slugify(keyword)}"
                        ent_node = EntityNode(id=ent_id, name=ent_name, entity_type=ent_type)
                        self.repository.save_entity(ent_node)
                        self.repository.link_mentions(chunk_id, ent_id)
                        mentions_created += 1

        return chunks_created, next_links_created, mentions_created

    def seed_all(
        self,
        menu_path: str | Path,
        faq_path: str | Path,
    ) -> dict[str, int]:
        """Execute full seeding pipeline and return ingestion metrics."""
        self.repository.initialize_schema()
        cats, items = self.seed_menu(menu_path)
        chunks, next_links, mentions = self.seed_faq(faq_path)

        return {
            "categories": cats,
            "menu_items": items,
            "chunks": chunks,
            "next_links": next_links,
            "mentions_links": mentions,
        }


def get_backends() -> dict[str, Callable[[], GraphRepositoryProtocol]]:
    from mas_fnb.graph.memory_repository import InMemoryGraphRepository
    from mas_fnb.graph.neo4j_repository import Neo4jGraphRepository

    return {
        "memory": InMemoryGraphRepository,
        "neo4j": Neo4jGraphRepository,
    }


GRAPH_BACKEND = os.getenv("GRAPH_BACKEND", "memory")


def load_into_graph(result: IngestionResult, backend: str = GRAPH_BACKEND) -> GraphRepositoryProtocol:
    """Persist ``result`` into the requested backend, degrading to memory if unreachable."""
    from mas_fnb.graph.ingestion import persist_result

    backends = get_backends()
    for name in dict.fromkeys([backend, "memory"]):
        try:
            repository = backends[name]()
            counts = persist_result(repository, result)
        except Exception as exc:
            logger.warning("Graph backend %r unavailable (%s); trying next backend", name, exc)
            continue
        logger.info("Knowledge graph ready (%s): %s", name, counts)
        return repository
    raise RuntimeError("No graph backend could be initialised")


def build_seeded_graph(embedder: EmbeddingService) -> GraphRepositoryProtocol:
    """Ingest menu, FAQ and handbook knowledge with embeddings and load it into the graph."""
    from mas_fnb.graph.ingestion import IngestionPipeline

    result = IngestionPipeline(embedder).run_full_pipeline(MENU_CSV, FAQ_CSV, DOCUMENTS_DIR)
    return load_into_graph(result)

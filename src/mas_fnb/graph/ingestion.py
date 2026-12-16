"""Multi-source ingestion pipeline for the Knowledge Graph (Module B1.3).

Turns the menu CSV, FAQ CSV and long-form documents (Markdown, text, PDF, DOCX)
into graph nodes and relations:

* ``BELONGS_TO``  MenuItem -> Category
* ``NEXT``        Chunk -> Chunk (sequential chain inside one source/topic)
* ``MENTIONS``    Chunk -> Entity (domain entities, fuzzy de-duplicated)

Every text is embedded in one batched call, so Gemini is hit once per source.
"""

from __future__ import annotations

import logging
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path

import pandas as pd

try:
    from docx import Document
except ImportError:
    Document = None

try:
    from pypdf import PdfReader
except ImportError:
    PdfReader = None

from mas_fnb.graph.embedding import EmbeddingService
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
from mas_fnb.graph.seeder import KNOWN_ENTITIES
from mas_fnb.retrieval.menu_repository import normalize_text

logger = logging.getLogger(__name__)

NGRAM_SIZE = 3
DEDUP_THRESHOLD = 0.85
MENU_COLUMNS = {"item_name", "price_vnd"}


def slugify(text: str) -> str:
    """ASCII identifier made of lowercase alphanumeric words joined by underscores."""
    ascii_text = unicodedata.normalize("NFKD", normalize_text(text)).encode("ascii", "ignore").decode()
    return "_".join("".join(ch if ch.isalnum() else " " for ch in ascii_text).split()) or "id"


def jaccard_similarity(first: str, second: str, size: int = NGRAM_SIZE) -> float:
    """Jaccard overlap of the character n-gram sets of two normalized strings."""

    def grams(text: str) -> set[str]:
        padded = f" {normalize_text(text)} "
        return {padded[i : i + size] for i in range(max(1, len(padded) - size + 1))}

    left, right = grams(first), grams(second)
    return len(left & right) / len(left | right)


compute_jaccard_similarity = jaccard_similarity


class FuzzyEntityDeduplicator:
    """Merges entities of the same type whose names are Jaccard-similar (>= threshold)."""

    def __init__(self, threshold: float = DEDUP_THRESHOLD) -> None:
        self.threshold = threshold
        self._nodes: dict[str, EntityNode] = {}

    @property
    def entities(self) -> list[EntityNode]:
        return list(self._nodes.values())

    def resolve(self, name: str, entity_type: EntityType) -> EntityNode:
        """Return the canonical node for ``name``, registering a new one if nothing matches."""
        matches = [
            node
            for node in self._nodes.values()
            if node.entity_type == entity_type and jaccard_similarity(name, node.name) >= self.threshold
        ]
        return matches[0] if matches else self._register(name, entity_type)

    def register_or_get(self, name: str, entity_type: EntityType, custom_id: str = "") -> EntityNode:
        """Alias for resolve."""
        return self.resolve(name, entity_type)

    def _register(self, name: str, entity_type: EntityType) -> EntityNode:
        node = EntityNode(id=f"ent_{entity_type.value.lower()}_{slugify(name)}", name=name, entity_type=entity_type)
        self._nodes[node.id] = node
        return node


class SemanticChunker:
    """Splits documents at heading boundaries, then slices oversized sections with overlap."""

    def __init__(self, min_chunk_size: int = 40, max_chunk_size: int = 450, overlap_chars: int = 60) -> None:
        self.min_chunk_size = min_chunk_size
        self.max_chunk_size = max_chunk_size
        self.overlap_chars = overlap_chars

    def chunk(self, text: str, source: str, doc_id: str = "") -> list[ChunkNode]:
        base_id = doc_id or slugify(Path(source).stem)
        pieces = [piece for section in self._sections(text) for piece in self._slices(section)]
        kept = [piece for piece in pieces if len(piece) >= self.min_chunk_size]
        return [
            ChunkNode(id=f"chunk_{base_id}_{index:03d}", text=piece, source=source, chunk_index=index)
            for index, piece in enumerate(kept)
        ]

    def chunk_document(self, text: str, source: str, doc_id: str = "") -> list[ChunkNode]:
        """Alias for chunk."""
        return self.chunk(text, source, doc_id=doc_id)

    @staticmethod
    def _sections(text: str) -> list[str]:
        lines = text.splitlines()
        heading_rows = [row for row, line in enumerate(lines) if line.lstrip().startswith("#")]
        bounds = sorted({0, *heading_rows, len(lines)})
        sections = ("\n".join(lines[start:end]).strip() for start, end in pairwise(bounds))
        return [section for section in sections if section]

    def _slices(self, section: str) -> list[str]:
        step = max(1, self.max_chunk_size - self.overlap_chars)
        return [section[start : start + self.max_chunk_size].strip() for start in range(0, len(section), step)]


@dataclass
class IngestionResult:
    """Graph elements produced by one or more ingestion runs."""

    categories: list[CategoryNode] = field(default_factory=list)
    menu_items: list[MenuItemNode] = field(default_factory=list)
    chunks: list[ChunkNode] = field(default_factory=list)
    entities: list[EntityNode] = field(default_factory=list)
    relations: list[GraphRelation] = field(default_factory=list)

    def __add__(self, other: IngestionResult) -> IngestionResult:
        return IngestionResult(
            categories=self.categories + other.categories,
            menu_items=self.menu_items + other.menu_items,
            chunks=self.chunks + other.chunks,
            entities=list({node.id: node for node in self.entities + other.entities}.values()),
            relations=self.relations + other.relations,
        )


def _read_pdf(path: Path) -> str:
    if PdfReader is None:
        raise ImportError("pypdf is required to read PDF documents; install it with `pip install pypdf`")
    return "\n\n".join(page.extract_text() for page in PdfReader(path).pages)


def _read_docx(path: Path) -> str:
    if Document is None:
        raise ImportError("python-docx is required to read DOCX documents; install it with `pip install python-docx`")
    return "\n\n".join(paragraph.text for paragraph in Document(str(path)).paragraphs)


TEXT_READERS: dict[str, Callable[[Path], str]] = {
    ".md": lambda path: path.read_text(encoding="utf-8"),
    ".txt": lambda path: path.read_text(encoding="utf-8"),
    ".pdf": _read_pdf,
    ".docx": _read_docx,
}
SUPPORTED_SUFFIXES = frozenset({".csv", *TEXT_READERS})


class IngestionPipeline:
    """Parses knowledge sources into embedded graph nodes and relations."""

    def __init__(
        self,
        embedder: EmbeddingService | None = None,
        deduplicator: FuzzyEntityDeduplicator | None = None,
        chunker: SemanticChunker | None = None,
        embedding_service: EmbeddingService | None = None,
    ) -> None:
        self.embedder = embedding_service or embedder or EmbeddingService()
        self.deduplicator = deduplicator or FuzzyEntityDeduplicator()
        self.chunker = chunker or SemanticChunker()
        self._entity_patterns: list[tuple[str, str, EntityType]] = list(KNOWN_ENTITIES)

    def ingest_path(self, path: Path | str) -> IngestionResult:
        """Ingest any supported file; CSVs are classified as menu or FAQ by their columns."""
        p = Path(path)
        suffix = p.suffix.lower()
        return (
            self._ingest_csv(p)
            if suffix == ".csv"
            else self._ingest_text(p.name, TEXT_READERS[suffix](p))
        )

    def ingest_directory(self, directory: Path | str) -> IngestionResult:
        dir_path = Path(directory)
        files = sorted(path for path in dir_path.glob("*") if path.suffix.lower() in TEXT_READERS)
        return sum((self.ingest_path(path) for path in files), IngestionResult())

    def ingest_menu_csv(self, menu_path: Path | str) -> tuple[list[CategoryNode], list[MenuItemNode], list[GraphRelation]]:
        res = self.ingest_path(menu_path)
        return res.categories, res.menu_items, res.relations

    def ingest_faq_csv(self, faq_path: Path | str) -> tuple[list[ChunkNode], list[GraphRelation]]:
        res = self.ingest_path(faq_path)
        return res.chunks, [r for r in res.relations if r.rel_type == RelationType.NEXT]

    def ingest_documents(self, docs_dir: Path | str) -> tuple[list[ChunkNode], list[GraphRelation]]:
        res = self.ingest_directory(docs_dir)
        return res.chunks, [r for r in res.relations if r.rel_type == RelationType.NEXT]

    def run_full_pipeline(self, menu_path: Path | str, faq_path: Path | str, docs_dir: Path | str) -> IngestionResult:
        """Menu first, so its item names become entities for the FAQ and document chunks."""
        menu = self.ingest_path(Path(menu_path))
        return menu + self.ingest_path(Path(faq_path)) + self.ingest_directory(Path(docs_dir))

    def _ingest_csv(self, path: Path) -> IngestionResult:
        frame = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
        return self._menu_result(frame) if MENU_COLUMNS <= set(frame.columns) else self._faq_result(frame, path.name)

    def _menu_result(self, frame: pd.DataFrame) -> IngestionResult:
        rows = frame.to_dict("records")
        categories = {
            f"cat_{slugify(row['category'])}": CategoryNode(id=f"cat_{slugify(row['category'])}", name=row["category"])
            for row in rows
        }
        texts = [f"{row['item_name']} ({row['category']}, {row['size']}) {row.get('option', '')}".strip() for row in rows]
        items = [
            MenuItemNode(
                id=f"item_{slugify(row['item_name'])}_{slugify(row['size'])}",
                item_name=row["item_name"],
                category_id=f"cat_{slugify(row['category'])}",
                size=row["size"],
                price=int(row["price_vnd"]),
                ingredients=row.get("option", ""),
                description=row.get("description", ""),
                embedding=vector,
            )
            for row, vector in zip(rows, self.embedder.embed_batch(texts))
        ]
        self._entity_patterns += [
            (normalize_text(name), name, EntityType.MENU_ITEM) for name in dict.fromkeys(item.item_name for item in items)
        ]
        relations = [
            GraphRelation(source_id=item.id, target_id=item.category_id, rel_type=RelationType.BELONGS_TO)
            for item in items
        ]
        logger.info("Ingested %d menu items in %d categories", len(items), len(categories))
        return IngestionResult(categories=list(categories.values()), menu_items=items, relations=relations)

    def _faq_result(self, frame: pd.DataFrame, source: str) -> IngestionResult:
        chunks = [
            chunk
            for (category, language), group in frame.groupby(["category", "language"], sort=False)
            for chunk in self._faq_chunks(group.to_dict("records"), category, language, source)
        ]
        links = [GraphRelation(source_id=a.id, target_id=b.id, rel_type=RelationType.NEXT) for a, b in self._chain(chunks)]
        entities, mentions = self._mentions(chunks)
        logger.info("Ingested %d FAQ chunks", len(chunks))
        return IngestionResult(chunks=chunks, entities=entities, relations=links + mentions)

    def _faq_chunks(self, rows: list[dict[str, str]], category: str, language: str, source: str) -> list[ChunkNode]:
        texts = [f"Q: {row['question']}\nA: {row['answer']}" for row in rows]
        return [
            ChunkNode(
                id=f"chunk_{slugify(category)}_{language}_{index}",
                text=text,
                source=row.get("source", source),
                chunk_index=index,
                language=language,
                embedding=vector,
            )
            for index, (row, text, vector) in enumerate(zip(rows, texts, self.embedder.embed_batch(texts)))
        ]

    def _ingest_text(self, source: str, text: str) -> IngestionResult:
        pieces = self.chunker.chunk(text, source)
        chunks = [
            chunk.model_copy(update={"embedding": vector})
            for chunk, vector in zip(pieces, self.embedder.embed_batch([piece.text for piece in pieces]))
        ]
        links = [GraphRelation(source_id=a.id, target_id=b.id, rel_type=RelationType.NEXT) for a, b in self._chain(chunks)]
        entities, mentions = self._mentions(chunks)
        logger.info("Ingested %d chunks from %s", len(chunks), source)
        return IngestionResult(chunks=chunks, entities=entities, relations=links + mentions)

    @staticmethod
    def _chain(chunks: list[ChunkNode]) -> list[tuple[ChunkNode, ChunkNode]]:
        """Adjacent chunk pairs that share a source and a topic prefix."""
        return [
            (first, second)
            for first, second in pairwise(chunks)
            if first.source == second.source and first.id.rsplit("_", 1)[0] == second.id.rsplit("_", 1)[0]
        ]

    def _mentions(self, chunks: list[ChunkNode]) -> tuple[list[EntityNode], list[GraphRelation]]:
        normalized = [(chunk, normalize_text(chunk.text)) for chunk in chunks]
        found = [
            (chunk, self.deduplicator.resolve(name, entity_type))
            for chunk, text in normalized
            for keyword, name, entity_type in self._entity_patterns
            if keyword in text
        ]
        relations = [
            GraphRelation(source_id=chunk.id, target_id=entity.id, rel_type=RelationType.MENTIONS)
            for chunk, entity in found
        ]
        return self.deduplicator.entities, relations


def persist_result(repository: GraphRepositoryProtocol, result: IngestionResult) -> dict[str, int]:
    """Write an ingestion result into any graph backend and return per-label counts."""
    linkers: dict[RelationType, Callable[[str, str], None]] = {
        RelationType.NEXT: repository.link_next,
        RelationType.MENTIONS: repository.link_mentions,
        RelationType.BELONGS_TO: repository.link_belongs_to,
    }
    repository.initialize_schema()
    savers = (
        (result.categories, repository.save_category),
        (result.menu_items, repository.save_menu_item),
        (result.chunks, repository.save_chunk),
        (result.entities, repository.save_entity),
    )
    for nodes, save in savers:
        for node in nodes:
            save(node)
    for relation in result.relations:
        linkers[relation.rel_type](relation.source_id, relation.target_id)
    return {
        "categories": len(result.categories),
        "menu_items": len(result.menu_items),
        "chunks": len(result.chunks),
        "entities": len(result.entities),
        "relations": len(result.relations),
    }

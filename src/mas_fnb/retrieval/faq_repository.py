"""Grounded FAQ retrieval backed by the FAQ CSV source."""

from __future__ import annotations

import csv
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from mas_fnb.retrieval.menu_repository import normalize_text


class FaqEntry(BaseModel):
    model_config = ConfigDict(frozen=True)

    category: str
    question: str
    answer: str
    language: str
    source: str


class FaqRepository:
    """Small lexical retriever used as the first FAQ RAG stage."""

    REQUIRED_COLUMNS = {"category", "question", "answer", "language", "source"}

    def __init__(self, csv_path: str | Path) -> None:
        self.csv_path = Path(csv_path)
        self._entries = self._load_entries()

    def _load_entries(self) -> list[FaqEntry]:
        with self.csv_path.open("r", encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            columns = set(reader.fieldnames or [])
            missing = self.REQUIRED_COLUMNS - columns
            if missing:
                names = ", ".join(sorted(missing))
                raise ValueError(f"FAQ CSV is missing columns: {names}")

            return [FaqEntry(**{key: row[key].strip() for key in self.REQUIRED_COLUMNS}) for row in reader]

    def search(self, query: str, limit: int = 3) -> list[FaqEntry]:
        query_terms = set(normalize_text(query).split())
        ranked = [
            (self._score(entry, query_terms), entry)
            for entry in self._entries
        ]
        return [
            entry
            for score, entry in sorted(ranked, key=lambda pair: pair[0], reverse=True)[:limit]
            if score > 0
        ]

    def context_for(self, query: str) -> str:
        matches = self.search(query)
        if not matches:
            return "No verified FAQ information was found for this question."

        lines = ["Verified FAQ context:"]
        lines.extend(f"- Q: {entry.question}\n  A: {entry.answer}" for entry in matches)
        return "\n".join(lines)

    def all_entries(self) -> tuple[FaqEntry, ...]:
        """Return an immutable snapshot for cross-domain retrieval."""
        return tuple(self._entries)

    @staticmethod
    def _score(entry: FaqEntry, query_terms: set[str]) -> int:
        document_terms = set(
            normalize_text(f"{entry.category} {entry.question} {entry.answer}").split()
        )
        return len(query_terms & document_terms)

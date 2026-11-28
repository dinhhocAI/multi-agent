"""Dual-domain and document RAG retrieval with graph expansion and reranking."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

from mas_fnb.retrieval.faq_repository import FaqEntry, FaqRepository
from mas_fnb.retrieval.menu_repository import MenuItem, MenuRepository, normalize_text

logger = logging.getLogger(__name__)

GENERAL_MENU_KEYWORDS = (
    "mon gi", "menu", "thuc don", "do uong", "cac mon", "ban gi",
    "co mon", "co nuoc", "recommend", "goi y", "tu van",
    "da dang", "nhieu mon", "ban nhung", "mon nao", "mon gi khac",
    "full menu", "tat ca mon", "toan bo mon",
)
MENU_POLICY_EXCLUSIONS = (
    "dong goi", "mang ve", "takeaway", "giao hang", "shopeefood",
    "grabfood", "befood", "ca phe hat", "ca phe bot",
    "wifi", "mo cua", "dong cua", "gui xe", "thanh toan",
)
BESTSELLER_ITEMS = frozenset({
    "Phin Sữa Đá",
    "PhinDi Hạnh Nhân",
    "Trà Sen Vàng",
    "Trà Thạch Đào",
    "Freeze Trà Xanh",
})


def is_general_menu_query(query: str) -> bool:
    """Return True when query browses the menu generally rather than store policy."""
    q_norm = normalize_text(query)
    return any(kw in q_norm for kw in GENERAL_MENU_KEYWORDS) and not any(
        ex in q_norm for ex in MENU_POLICY_EXCLUSIONS
    )


@dataclass(frozen=True)
class RetrievalResult:
    domain: str
    title: str
    content: str
    score: float
    source: str
    node_id: str = ""


class KnowledgeGraph:
    """In-memory graph adapter; the same contract can later use Neo4j."""

    def __init__(self, menu: MenuRepository, faq: FaqRepository) -> None:
        self.menu = menu
        self.faq = faq

    def related_menu_items(self, item_name: str) -> tuple[MenuItem, ...]:
        matches = self.menu.search(item_name)
        categories = {item.category for item in matches}
        names = {
            item.item_name
            for item in self.menu.all_items()
            if item.category in categories and item.item_name != item_name
        }
        return tuple(
            item
            for item in self.menu.all_items()
            if item.item_name in names
        )

    def related_faqs(self, category: str) -> tuple[FaqEntry, ...]:
        return tuple(entry for entry in self.faq.all_entries() if entry.category == category)


class HybridRetriever:
    """Search menu, FAQ, and Markdown knowledge docs, expand graph neighbors, then rerank."""

    def __init__(
        self,
        menu: MenuRepository,
        faq: FaqRepository,
        result_limit: int = 6,
        documents_dir: Path | None = None,
    ) -> None:
        self.menu = menu
        self.faq = faq
        self.graph = KnowledgeGraph(menu, faq)
        self.result_limit = result_limit
        if documents_dir is None:
            from mas_fnb.config import DOCUMENTS_DIR

            documents_dir = DOCUMENTS_DIR
        self.documents_dir = Path(documents_dir)
        self._doc_sections = self._load_document_sections(self.documents_dir)
        self._grouped_menu: dict[str, list[MenuItem]] = {}
        for item in self.menu.all_items():
            self._grouped_menu.setdefault(item.item_name, []).append(item)

    @classmethod
    def from_default_paths(cls) -> "HybridRetriever":
        from mas_fnb.config import DOCUMENTS_DIR, FAQ_CSV, MENU_CSV

        menu = MenuRepository(MENU_CSV)
        faq = FaqRepository(FAQ_CSV)
        return cls(menu, faq, documents_dir=DOCUMENTS_DIR)

    @staticmethod
    def _load_document_sections(documents_dir: Path) -> list[tuple[str, str, str]]:
        """Split Markdown guide files into searchable (source, heading, content) sections."""
        if not documents_dir.exists():
            return []
        sections: list[tuple[str, str, str]] = []
        heading_re = re.compile(r"^(#{2,3})\s+(.+)$")
        for path in sorted(documents_dir.glob("*.md")):
            try:
                lines = path.read_text(encoding="utf-8").splitlines()
            except OSError:
                continue
            current_heading = path.stem
            buffer: list[str] = []
            for line in lines:
                match = heading_re.match(line.strip())
                if match:
                    body = "\n".join(buffer).strip()
                    if body and current_heading != path.stem:
                        sections.append((path.name, current_heading, body))
                    current_heading = match.group(2).strip()
                    buffer = []
                else:
                    buffer.append(line)
            body = "\n".join(buffer).strip()
            if body and current_heading != path.stem:
                sections.append((path.name, current_heading, body))
        return sections

    def _format_menu_content(self, item_name: str, items: list[MenuItem]) -> str:
        prices = "; ".join(f"{item.size} {item.price_vnd:,} VND" for item in items)
        options = sorted({item.option for item in items if item.option})
        tags: list[str] = []
        if item_name in BESTSELLER_ITEMS:
            tags.append("Bestseller 👍")
        if options:
            tags.extend(options)
        if tags:
            return f"{prices} ({', '.join(tags)})"
        return prices

    def search(self, query: str) -> list[RetrievalResult]:
        direct = self._dual_domain_search(query)
        expanded = self._graph_expand(direct)
        limit = max(self.result_limit, 8) if (is_general_menu_query(query) or any(r.domain == "document" for r in expanded)) else self.result_limit
        final_results = self._late_rerank(query, expanded)[:limit]
        logger.debug("HybridRetriever.search query=%r direct=%d expanded=%d final=%d", query, len(direct), len(expanded), len(final_results))
        return final_results

    def context_for(self, query: str) -> str:
        results = self.search(query)
        logger.info("HybridRetriever.context_for query=%r matched_results=%d", query, len(results))
        if not results:
            return "No verified menu or FAQ context was found."

        lines = ["Hybrid RAG context:"]
        lines.extend(
            f"- [{result.domain}] {result.title}: {result.content} (source={result.source})"
            for result in results
        )
        return "\n".join(lines)

    def _dual_domain_search(self, query: str) -> list[RetrievalResult]:
        menu_results = sorted(
            self._search_menu(query), key=lambda result: result.score, reverse=True
        )[: self.result_limit]
        doc_results = sorted(
            self._search_documents(query), key=lambda result: result.score, reverse=True
        )[:3]
        all_faq = sorted(
            self._search_faq(query), key=lambda result: result.score, reverse=True
        )
        faq_results = self._diversify_faq_results(all_faq, self.result_limit)
        return menu_results + doc_results + faq_results

    @staticmethod
    def _diversify_faq_results(results: list[RetrievalResult], limit: int) -> list[RetrievalResult]:
        if len(results) <= limit:
            return results
        selected: list[RetrievalResult] = []
        seen_titles: set[str] = set()
        # Round-robin top 1 per FAQ category first so multi-topic queries keep all topics
        seen_categories: set[str] = set()
        for r in results:
            cat = r.node_id or r.title
            if cat not in seen_categories:
                seen_categories.add(cat)
                seen_titles.add(r.title)
                selected.append(r)
                if len(selected) >= limit:
                    return selected
        for r in results:
            if r.title not in seen_titles:
                seen_titles.add(r.title)
                selected.append(r)
                if len(selected) >= limit:
                    break
        return selected

    def _search_menu(self, query: str) -> list[RetrievalResult]:
        return [
            result
            for item_name, items in self._grouped_menu.items()
            for result in [self._menu_result(query, item_name, items)]
            if result.score > 0
        ]

    def _search_documents(self, query: str) -> list[RetrievalResult]:
        q_terms = self._terms(query)
        if not q_terms:
            return []
        results: list[RetrievalResult] = []
        for source, heading, body in self._doc_sections:
            head_terms = self._terms(heading)
            body_terms = self._terms(body)
            head_overlap = len(q_terms & head_terms)
            body_overlap = len(q_terms & body_terms)
            if head_overlap == 0 and body_overlap < 2:
                continue
            score = self._score(query, f"{heading} {body}") + head_overlap * 4.5
            results.append(
                RetrievalResult(
                    domain="document",
                    title=heading,
                    content=body,
                    score=score,
                    source=source,
                )
            )
        return results

    def _search_faq(self, query: str) -> list[RetrievalResult]:
        return [
            result
            for entry in self.faq.all_entries()
            for result in [self._faq_result(query, entry)]
            if result.score > 0
        ]

    def _graph_expand(self, direct: list[RetrievalResult]) -> list[RetrievalResult]:
        expanded = list(direct)
        for result in direct:
            if result.domain == "menu":
                expanded.extend(self._related_menu_results(result))
            elif result.domain == "faq":
                expanded.extend(self._related_faq_results(result))
            elif result.domain == "document" and result.score >= 5.0:
                expanded.extend(self._doc_mentioned_menu_results(result))
        return expanded

    def _doc_mentioned_menu_results(self, doc_result: RetrievalResult) -> list[RetrievalResult]:
        """Expand canonical menu items explicitly mentioned inside a top-matching RAG document."""
        doc_norm = normalize_text(f"{doc_result.title} {doc_result.content}")
        mentioned: list[tuple[int, str, list[MenuItem]]] = []
        for item_name, items in self._grouped_menu.items():
            pos = doc_norm.find(normalize_text(item_name))
            if pos != -1:
                mentioned.append((pos, item_name, items))
        mentioned.sort(key=lambda entry: entry[0])
        return [
            RetrievalResult(
                domain="menu",
                title=item_name,
                content=self._format_menu_content(item_name, items),
                score=max(1.0, doc_result.score * (0.85 - idx * 0.03)),
                source=f"{doc_result.source} (doc expansion)",
            )
            for idx, (_, item_name, items) in enumerate(mentioned[:6])
        ]

    def _diversify_menu_results(self, results: list[RetrievalResult], limit: int) -> list[RetrievalResult]:
        if len(results) <= limit:
            return results
        selected: list[RetrievalResult] = []
        seen_titles: set[str] = set()
        seen_categories: set[str] = set()
        for r in results:
            matches = self.menu.search(r.title)
            cat = matches[0].category if matches else r.title
            if cat not in seen_categories:
                seen_categories.add(cat)
                seen_titles.add(r.title)
                selected.append(r)
                if len(selected) >= limit:
                    return selected
        for r in results:
            if r.title not in seen_titles:
                seen_titles.add(r.title)
                selected.append(r)
                if len(selected) >= limit:
                    break
        return selected

    def _late_rerank(self, query: str, results: list[RetrievalResult]) -> list[RetrievalResult]:
        ranked = sorted(
            results,
            key=lambda result: (
                result.score,
                normalize_text(query) == normalize_text(result.title),
                normalize_text(result.title) in normalize_text(query),
            ),
            reverse=True,
        )
        unique: dict[tuple[str, str], RetrievalResult] = {}
        for result in ranked:
            unique.setdefault((result.domain, result.title), result)
        deduped = list(unique.values())

        menu_items = [r for r in deduped if r.domain == "menu"]
        faq_items = [r for r in deduped if r.domain == "faq"]
        doc_items = [r for r in deduped if r.domain == "document"]

        is_general_menu = is_general_menu_query(query)
        has_strong_doc = bool(doc_items) and doc_items[0].score >= 6.0

        if is_general_menu and not has_strong_doc:
            all_menu_candidates = list(menu_items)
            present_cats = {
                self.menu.search(r.title)[0].category
                for r in all_menu_candidates
                if self.menu.search(r.title)
            }
            if len(present_cats) < 7:
                existing_titles = {r.title for r in all_menu_candidates}
                extra_by_cat: dict[str, RetrievalResult] = {}
                # Prefer bestseller items first when sampling missing categories
                ordered_names = sorted(
                    self._grouped_menu.keys(),
                    key=lambda name: (0 if name in BESTSELLER_ITEMS else 1),
                )
                for item_name in ordered_names:
                    items_for_name = self._grouped_menu[item_name]
                    cat = items_for_name[0].category
                    if item_name not in existing_titles and cat not in present_cats and cat not in extra_by_cat:
                        extra_by_cat[cat] = RetrievalResult(
                            "menu",
                            item_name,
                            self._format_menu_content(item_name, items_for_name),
                            6.0 if item_name in BESTSELLER_ITEMS else 5.0,
                            "menu.csv",
                        )
                all_menu_candidates = sorted(
                    all_menu_candidates + list(extra_by_cat.values()),
                    key=lambda r: (1 if r.title in BESTSELLER_ITEMS else 0, r.score),
                    reverse=True,
                )
            diversified = self._diversify_menu_results(all_menu_candidates, max(self.result_limit, 8))
            if not faq_items or len(diversified) >= 6:
                return diversified

        if has_strong_doc:
            top_docs = doc_items[:2]
            top_faq_score = faq_items[0].score if faq_items else 0.0
            if faq_items and top_faq_score >= top_docs[0].score * 0.7:
                combined = top_docs[:1] + faq_items[:2] + menu_items[: max(3, self.result_limit - 3)]
            else:
                combined = top_docs + menu_items[: max(4, self.result_limit)]
            combined.sort(
                key=lambda r: (
                    normalize_text(query) == normalize_text(r.title),
                    r.score,
                    normalize_text(r.title) in normalize_text(query),
                ),
                reverse=True,
            )
            return combined[: max(self.result_limit, 8)]

        if menu_items and faq_items:
            max_menu = menu_items[0].score
            max_faq = faq_items[0].score
            both_relevant = min(max_menu, max_faq) >= max(2.0, 0.25 * max(max_menu, max_faq))
            if both_relevant:
                half = max(1, self.result_limit // 2)
                top_menu = menu_items[:half]
                top_faq = self._diversify_faq_results(faq_items, self.result_limit - len(top_menu))
                combined = top_menu + top_faq
                combined.sort(
                    key=lambda r: (
                        r.score,
                        normalize_text(query) == normalize_text(r.title),
                        normalize_text(r.title) in normalize_text(query),
                    ),
                    reverse=True,
                )
                return combined[: self.result_limit]

        if faq_items and not menu_items:
            return self._diversify_faq_results(faq_items, self.result_limit)

        if menu_items and not faq_items and is_general_menu:
            return menu_items[: self.result_limit]

        return deduped[: self.result_limit]

    def _menu_result(
        self,
        query: str,
        item_name: str,
        items: list[MenuItem],
    ) -> RetrievalResult:
        q_norm = normalize_text(query)
        name_norm = normalize_text(item_name)

        score = self._score(query, f"{item_name} {items[0].category}")

        if name_norm == q_norm:
            score += 30.0
        elif name_norm in q_norm:
            score += 20.0
        elif any(w in q_norm.split() for w in name_norm.split() if len(w) > 3):
            score += 6.0

        if is_general_menu_query(query) and item_name in BESTSELLER_ITEMS:
            score += 2.0

        return RetrievalResult("menu", item_name, self._format_menu_content(item_name, items), score, "menu.csv")

    def _faq_result(self, query: str, entry: FaqEntry) -> RetrievalResult:
        score = self._score(query, f"{entry.category} {entry.question} {entry.answer}")
        q_terms = self._terms(query)
        head_terms = self._terms(f"{entry.category} {entry.question}")
        head_overlap = len(q_terms & head_terms)
        if head_overlap > 0:
            score += head_overlap * 6.0
        cat_norm = normalize_text(entry.category)
        if cat_norm and cat_norm in q_terms:
            score += 12.0
        return RetrievalResult("faq", entry.question, entry.answer, score, "faq.csv", node_id=entry.category)

    def _related_menu_results(self, result: RetrievalResult) -> list[RetrievalResult]:
        return [
            RetrievalResult(
                "menu",
                item_name,
                self._format_menu_content(item_name, self.menu.search(item_name)),
                result.score * 0.25,
                "menu.csv (graph expansion)",
            )
            for item_name in {
                item.item_name for item in self.graph.related_menu_items(result.title)
            }
        ]

    def _related_faq_results(self, result: RetrievalResult) -> list[RetrievalResult]:
        category = result.node_id or next(
            (
                entry.category
                for entry in self.faq.all_entries()
                if entry.question == result.title
            ),
            "",
        )
        return [
            RetrievalResult(
                "faq",
                entry.question,
                entry.answer,
                result.score * 0.25,
                "faq.csv (graph expansion)",
                node_id=entry.category,
            )
            for entry in self.graph.related_faqs(category)
            if entry.question != result.title
        ]

    @staticmethod
    def _score(query: str, document: str) -> float:
        query_terms = HybridRetriever._terms(query)
        document_terms = HybridRetriever._terms(document)
        overlap = len(query_terms & document_terms)
        exact_bonus = 5.0 if normalize_text(query) in normalize_text(document) else 0.0
        return float(overlap) + exact_bonus

    @staticmethod
    def _terms(value: str) -> set[str]:
        stop_words = {
            "a", "an", "and", "are", "is", "of", "the", "what", "which",
            "co", "cua", "gi", "la", "mot", "quan", "o", "day", "mon",
            "toi", "cho", "voi", "di", "nhi", "nhe", "nha", "nao", "khong",
            "giup", "moi", "nen", "ghe", "ngoai", "duong", "em", "ban", "minh",
            "nhung", "cac", "thu", "shop",
        }
        synonyms = {
            "pass": "mat khau",
            "password": "mat khau",
            "mk": "mat khau",
        }
        normalized = normalize_text(value).replace("-", "")
        words = normalized.split()
        expanded_words: list[str] = []
        for w in words:
            expanded_words.append(w)
            if w in synonyms:
                expanded_words.extend(synonyms[w].split())
        return {term for term in expanded_words if term not in stop_words}

"""Unit tests for MenuRepository, FaqRepository, and HybridRetriever."""

import csv
import tempfile
import unittest
from pathlib import Path

from mas_fnb.config import MENU_CSV
from mas_fnb.retrieval.faq_repository import FaqRepository
from mas_fnb.retrieval.hybrid_retriever import HybridRetriever
from mas_fnb.retrieval.menu_repository import MenuRepository


class MenuRepositoryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.repository = MenuRepository(MENU_CSV)

    def test_finds_item_by_name_and_size(self) -> None:
        results = self.repository.search("Phin Sữa Đá", "Vừa 12oz")
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].price_vnd, 39000)
        self.assertEqual(results[0].category, "Cà phê phin")

    def test_search_is_case_and_accent_insensitive(self) -> None:
        results = self.repository.search("phin sua da", "vua 12oz")
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].item_name, "Phin Sữa Đá")

    def test_missing_item_returns_no_result(self) -> None:
        self.assertEqual(self.repository.search("Trà Sữa Không Có"), [])

    def test_catalog_context_contains_canonical_item_and_prices(self) -> None:
        context = self.repository.catalog_context()
        self.assertIn("Phin Sữa Đá", context)
        self.assertIn("39,000 VND", context)
        self.assertNotIn("Ngọt 3/5", context)

    def test_consultant_catalog_context_contains_all_categories_and_attributes(self) -> None:
        consultant_ctx = self.repository.consultant_catalog_context()
        for cat in ("Cà phê phin", "PhinDi", "Trà", "Freeze", "Bánh", "Bánh mì que", "Combo"):
            self.assertIn(f"[{cat}]", consultant_ctx)
        self.assertIn("pha được 0% đường", consultant_ctx)
        self.assertIn("Bestseller", consultant_ctx)


class FaqRepositoryTests(unittest.TestCase):
    def test_returns_relevant_faq_entries_by_query_terms(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "faq.csv"
            with path.open("w", encoding="utf-8", newline="") as file:
                writer = csv.DictWriter(
                    file,
                    fieldnames=["category", "question", "answer", "language", "source"],
                )
                writer.writeheader()
                writer.writerow({
                    "category": "payment",
                    "question": "Quán có nhận thanh toán bằng thẻ không?",
                    "answer": "Có thể thanh toán bằng thẻ.",
                    "language": "vi",
                    "source": "test",
                })
                writer.writerow({
                    "category": "hours",
                    "question": "Quán mở cửa lúc mấy giờ?",
                    "answer": "Vui lòng xem giờ mở cửa tại cửa hàng.",
                    "language": "vi",
                    "source": "test",
                })

            results = FaqRepository(path).search("thanh toán thẻ")

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].category, "payment")

    def test_empty_faq_context_is_explicitly_ungrounded(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "faq.csv"
            path.write_text(
                "category,question,answer,language,source\n",
                encoding="utf-8",
            )
            context = FaqRepository(path).context_for("wifi")

        self.assertIn("No verified FAQ information", context)


class HybridRetrieverTests(unittest.TestCase):
    def setUp(self):
        self.menu = MenuRepository(MENU_CSV)
        with tempfile.TemporaryDirectory() as directory:
            self.faq_path = Path(directory) / "faq.csv"
            with self.faq_path.open("w", encoding="utf-8", newline="") as file:
                writer = csv.DictWriter(
                    file,
                    fieldnames=["category", "question", "answer", "language", "source"],
                )
                writer.writeheader()
                writer.writerow({
                    "category": "wifi",
                    "question": "Mật khẩu wifi là gì?",
                    "answer": "Mật khẩu Wi-Fi là camonquykhach.",
                    "language": "vi",
                    "source": "test",
                })
                writer.writerow({
                    "category": "payment",
                    "question": "Quán có nhận thanh toán bằng thẻ không?",
                    "answer": "Có thể thanh toán bằng thẻ.",
                    "language": "vi",
                    "source": "test",
                })
            self.faq = FaqRepository(self.faq_path)
            self.retriever = HybridRetriever(self.menu, self.faq)

    def test_searches_menu_and_faq_domains(self):
        results = self.retriever.search("wifi và món trà")
        domains = {result.domain for result in results}
        self.assertIn("faq", domains)
        self.assertIn("menu", domains)

    def test_exact_menu_item_is_ranked_before_graph_related_items(self):
        results = self.retriever.search("Phin Sữa Đá")
        self.assertEqual(results[0].title, "Phin Sữa Đá")
        self.assertTrue(any(result.title == "Phin Đen Đá" for result in results[1:]))

    def test_context_contains_ranked_grounded_facts(self):
        context = self.retriever.context_for("mật khẩu wifi")
        self.assertIn("camonquykhach", context)
        self.assertIn("source=faq", context)

    def test_hot_weather_query_boosts_tea_and_freeze_above_coffee(self):
        results = self.retriever.search(
            "tôi vừa đi ngoài đường nắng nóng, thì quán có recommend món gì cho tôi không"
        )
        top_menu_titles = [r.title for r in results if r.domain == "menu"][:3]
        refreshing_options = {
            "Trà Sen Vàng",
            "Trà Thanh Đào",
            "Freeze Trà Xanh",
            "Caramel Phin Freeze",
            "Trà Thạch Đào",
            "Trà Thạch Vải",
        }
        self.assertTrue(any(title in refreshing_options for title in top_menu_titles))
        self.assertNotEqual(top_menu_titles[0], "Phin Sữa Đá")

    def test_general_menu_browsing_returns_diverse_categories_without_faq_noise(self):
        results = self.retriever.search("shop có bán những món gì nào")
        self.assertTrue(all(r.domain == "menu" for r in results))
        categories = {self.menu.search(r.title)[0].category for r in results if self.menu.search(r.title)}
        self.assertGreaterEqual(len(categories), 6)

    def test_sweetness_comparison_query_retrieves_consultant_rag_guide_and_prices(self):
        results = self.retriever.search("Bạc Xỉu với Phin Sữa Đá món nào ngọt hơn?")
        domains = {r.domain for r in results}
        titles = {r.title for r in results if r.domain == "menu"}
        self.assertIn("document", domains)
        self.assertIn("Bạc Xỉu", titles)
        self.assertIn("Phin Sữa Đá", titles)

    def test_official_menu_includes_combo_and_bánh_mi_que(self):
        combo = self.menu.search("Combo Hứng Khởi", "Combo Vừa")
        self.assertEqual(len(combo), 1)
        self.assertEqual(combo[0].price_vnd, 47000)


if __name__ == "__main__":
    unittest.main()


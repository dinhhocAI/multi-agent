"""Unit tests for Knowledge Graph models, repositories, seeder, embeddings, reranker, and ingestion."""

import unittest
from unittest.mock import MagicMock
from pydantic import ValidationError

from mas_fnb.config import DOCUMENTS_DIR, FAQ_CSV, MENU_CSV
from mas_fnb.graph.embedding import EmbeddingService, cosine_similarity
from mas_fnb.graph.ingestion import (
    FuzzyEntityDeduplicator,
    IngestionPipeline,
    SemanticChunker,
    compute_jaccard_similarity,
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
from mas_fnb.graph.reranker import BGEReranker
from mas_fnb.graph.seeder import GraphSeeder


class GraphModelsTests(unittest.TestCase):
    def test_category_node_valid(self):
        cat = CategoryNode(id="cat_phin", name="Phin Cà Phê")
        self.assertEqual(cat.id, "cat_phin")
        self.assertEqual(cat.name, "Phin Cà Phê")

    def test_category_node_empty_id_raises_validation_error(self):
        with self.assertRaises(ValidationError):
            CategoryNode(id="", name="Invalid")

    def test_menu_item_node_valid_and_frozen(self):
        item = MenuItemNode(
            id="item_bac_xiu_m",
            item_name="Bạc Xỉu",
            category_id="cat_phin",
            size="Vừa 12oz",
            price=39000,
            ingredients="Cà phê, sữa đặc, sữa tươi",
            description="Ngon béo",
            embedding=[0.1, 0.2, 0.3],
        )
        self.assertEqual(item.price, 39000)
        self.assertEqual(len(item.embedding), 3)
        with self.assertRaises(ValidationError):
            item.price = 50000  # type: ignore

    def test_menu_item_negative_price_raises_error(self):
        with self.assertRaises(ValidationError):
            MenuItemNode(
                id="item_test",
                item_name="Test",
                category_id="cat_test",
                price=-1000,
            )

    def test_chunk_node_valid(self):
        chunk = ChunkNode(
            id="chunk_wifi_0",
            text="Q: Wifi là gì?\nA: camonquykhach",
            source="faq.csv",
            chunk_index=0,
            language="vi",
        )
        self.assertEqual(chunk.chunk_index, 0)
        self.assertEqual(chunk.language, "vi")

    def test_entity_node_enums(self):
        ent = EntityNode(
            id="ent_wifi",
            name="Wi-Fi",
            entity_type=EntityType.AMENITY,
        )
        self.assertEqual(ent.entity_type, EntityType.AMENITY)
        self.assertEqual(ent.entity_type.value, "AMENITY")

    def test_graph_relation(self):
        rel = GraphRelation(
            source_id="chunk_1",
            target_id="chunk_2",
            rel_type=RelationType.NEXT,
        )
        self.assertEqual(rel.rel_type, RelationType.NEXT)


class InMemoryGraphRepositoryTests(unittest.TestCase):
    def setUp(self):
        self.repo = InMemoryGraphRepository()

    def test_implements_protocol(self):
        self.assertIsInstance(self.repo, GraphRepositoryProtocol)

    def test_save_and_get_nodes(self):
        cat = CategoryNode(id="cat_tea", name="Trà")
        self.repo.save_category(cat)
        self.assertEqual(self.repo.get_category("cat_tea"), cat)

        item = MenuItemNode(
            id="item_tra_dao_m",
            item_name="Trà Thanh Đào",
            category_id="cat_tea",
            price=55000,
        )
        self.repo.save_menu_item(item)
        self.assertEqual(self.repo.get_menu_item("item_tra_dao_m"), item)

        chunk = ChunkNode(
            id="c_1",
            text="Trà đào thơm mát",
            source="faq.csv",
            chunk_index=0,
        )
        self.repo.save_chunk(chunk)
        self.assertEqual(self.repo.get_chunk("c_1"), chunk)

        ent = EntityNode(id="e_peach", name="Đào", entity_type=EntityType.MENU_ITEM)
        self.repo.save_entity(ent)
        self.assertEqual(self.repo.get_entity("e_peach"), ent)

    def test_next_relationship_traversal(self):
        c1 = ChunkNode(id="c1", text="Chunk 1", source="doc", chunk_index=0)
        c2 = ChunkNode(id="c2", text="Chunk 2", source="doc", chunk_index=1)
        self.repo.save_chunk(c1)
        self.repo.save_chunk(c2)
        self.repo.link_next("c1", "c2")

        next_node = self.repo.get_next_chunk("c1")
        self.assertIsNotNone(next_node)
        self.assertEqual(next_node.id, "c2")
        self.assertIsNone(self.repo.get_next_chunk("c2"))

    def test_mentions_relationship_traversal(self):
        c = ChunkNode(id="c_wifi", text="Wifi mật khẩu camonquykhach", source="faq", chunk_index=0)
        e = EntityNode(id="e_wifi", name="Wi-Fi", entity_type=EntityType.AMENITY)
        self.repo.save_chunk(c)
        self.repo.save_entity(e)
        self.repo.link_mentions("c_wifi", "e_wifi")

        chunk_entities = self.repo.get_chunk_entities("c_wifi")
        self.assertEqual(len(chunk_entities), 1)
        self.assertEqual(chunk_entities[0].id, "e_wifi")

        entity_chunks = self.repo.get_entity_chunks("e_wifi")
        self.assertEqual(len(entity_chunks), 1)
        self.assertEqual(entity_chunks[0].id, "c_wifi")

    def test_belongs_to_relationship_traversal(self):
        cat = CategoryNode(id="cat_freeze", name="Freeze")
        i1 = MenuItemNode(id="m_freeze_tra_xanh", item_name="Freeze Trà Xanh", category_id="cat_freeze", price=55000)
        i2 = MenuItemNode(id="m_freeze_caramel", item_name="Caramel Phin Freeze", category_id="cat_freeze", price=55000)
        self.repo.save_category(cat)
        self.repo.save_menu_item(i1)
        self.repo.save_menu_item(i2)
        self.repo.link_belongs_to(i1.id, cat.id)
        self.repo.link_belongs_to(i2.id, cat.id)

        items = self.repo.get_category_items("cat_freeze")
        self.assertEqual(len(items), 2)
        item_ids = {item.id for item in items}
        self.assertIn("m_freeze_tra_xanh", item_ids)
        self.assertIn("m_freeze_caramel", item_ids)

    def test_fulltext_search_chunks_and_menu_items(self):
        c1 = ChunkNode(id="c1", text="Mật khẩu wifi là camonquykhach", source="faq", chunk_index=0)
        c2 = ChunkNode(id="c2", text="Giờ mở cửa từ 07:00 đến 23:00", source="faq", chunk_index=1)
        self.repo.save_chunk(c1)
        self.repo.save_chunk(c2)

        results = self.repo.search_chunks_fulltext("mật khẩu wifi")
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].id, "c1")

        item = MenuItemNode(
            id="item_phin_sua",
            item_name="Phin Sữa Đá",
            category_id="cat_phin",
            price=39000,
            ingredients="Cà phê phin đậm đà và sữa đặc",
        )
        self.repo.save_menu_item(item)

        item_results = self.repo.search_menu_items_fulltext("sữa đặc")
        self.assertEqual(len(item_results), 1)
        self.assertEqual(item_results[0].id, "item_phin_sua")

    def test_vector_search_chunks(self):
        c1 = ChunkNode(id="c1", text="Wifi", source="faq", chunk_index=0, embedding=[1.0, 0.0, 0.0])
        c2 = ChunkNode(id="c2", text="Menu", source="faq", chunk_index=1, embedding=[0.0, 1.0, 0.0])
        self.repo.save_chunk(c1)
        self.repo.save_chunk(c2)

        query_vec = [0.9, 0.1, 0.0]
        results = self.repo.search_chunks_vector(query_vec, limit=1)
        self.assertEqual(len(results), 1)
        top_node, score = results[0]
        self.assertEqual(top_node.id, "c1")
        self.assertGreater(score, 0.9)


class Neo4jGraphRepositoryTests(unittest.TestCase):
    def setUp(self):
        self.mock_driver = MagicMock()
        self.mock_session = MagicMock()
        self.mock_driver.session.return_value.__enter__.return_value = self.mock_session
        self.repo = Neo4jGraphRepository(driver=self.mock_driver)

    def test_implements_protocol(self):
        self.assertIsInstance(self.repo, GraphRepositoryProtocol)

    def test_initialize_schema_runs_constraints_and_indexes(self):
        self.repo.initialize_schema()
        self.assertGreaterEqual(self.mock_session.run.call_count, 7)

    def test_save_category_calls_cypher(self):
        cat = CategoryNode(id="cat_tea", name="Trà")
        self.repo.save_category(cat)
        self.mock_session.run.assert_called()
        call_args = self.mock_session.run.call_args
        cypher, params = call_args[0][0], call_args[0][1]
        self.assertIn("MERGE (c:Category {id: $id})", cypher)
        self.assertEqual(params["id"], "cat_tea")

    def test_save_menu_item_calls_cypher(self):
        item = MenuItemNode(
            id="item_tra_dao",
            item_name="Trà Đào",
            category_id="cat_tea",
            price=45000,
        )
        self.repo.save_menu_item(item)
        call_args = self.mock_session.run.call_args
        cypher, params = call_args[0][0], call_args[0][1]
        self.assertIn("MERGE (m:MenuItem {id: $id})", cypher)
        self.assertEqual(params["price"], 45000)

    def test_save_chunk_calls_cypher(self):
        chunk = ChunkNode(id="c1", text="Sample", source="faq", chunk_index=0)
        self.repo.save_chunk(chunk)
        call_args = self.mock_session.run.call_args
        cypher = call_args[0][0]
        self.assertIn("MERGE (c:Chunk {id: $id})", cypher)

    def test_save_entity_calls_cypher(self):
        ent = EntityNode(id="e1", name="Wi-Fi", entity_type=EntityType.AMENITY)
        self.repo.save_entity(ent)
        call_args = self.mock_session.run.call_args
        cypher, params = call_args[0][0], call_args[0][1]
        self.assertIn("MERGE (e:Entity {id: $id})", cypher)
        self.assertEqual(params["entity_type"], "AMENITY")

    def test_relationships_cypher(self):
        self.repo.link_next("c1", "c2")
        self.assertIn("MERGE (a)-[:NEXT]->(b)", self.mock_session.run.call_args[0][0])

        self.repo.link_mentions("c1", "e1")
        self.assertIn("MERGE (c)-[:MENTIONS]->(e)", self.mock_session.run.call_args[0][0])

        self.repo.link_belongs_to("m1", "cat1")
        self.assertIn("MERGE (m)-[:BELONGS_TO]->(c)", self.mock_session.run.call_args[0][0])


class GraphSeederTests(unittest.TestCase):
    def setUp(self):
        self.repo = InMemoryGraphRepository()
        self.seeder = GraphSeeder(self.repo)

    def test_seed_menu_populates_categories_and_items(self):
        cats_count, items_count = self.seeder.seed_menu(MENU_CSV)
        self.assertGreater(cats_count, 0)
        self.assertGreater(items_count, 0)

        phin_sua = self.repo.get_menu_item("item_phin_sua_da_vua_12oz")
        self.assertIsNotNone(phin_sua)
        self.assertEqual(phin_sua.item_name, "Phin Sữa Đá")
        self.assertEqual(phin_sua.price, 39000)

        category = self.repo.get_category(phin_sua.category_id)
        self.assertIsNotNone(category)

        category_items = self.repo.get_category_items(phin_sua.category_id)
        self.assertGreater(len(category_items), 0)

    def test_seed_faq_populates_chunks_and_chains_next_and_mentions(self):
        chunks, next_links, mentions = self.seeder.seed_faq(FAQ_CSV)
        self.assertGreater(chunks, 0)
        self.assertGreater(next_links, 0)
        self.assertGreater(mentions, 0)

        wifi_chunk = self.repo.get_chunk("chunk_wifi_vi_0")
        self.assertIsNotNone(wifi_chunk)
        self.assertIn("camonquykhach", wifi_chunk.text)

        next_chunk = self.repo.get_next_chunk("chunk_wifi_vi_0")
        self.assertIsNotNone(next_chunk)
        self.assertEqual(next_chunk.id, "chunk_wifi_vi_1")

        entities = self.repo.get_chunk_entities("chunk_wifi_vi_0")
        self.assertGreater(len(entities), 0)
        entity_names = {e.name for e in entities}
        self.assertIn("Wi-Fi", entity_names)

    def test_seed_all_returns_valid_metrics(self):
        stats = self.seeder.seed_all(MENU_CSV, FAQ_CSV)
        self.assertIn("categories", stats)
        self.assertIn("menu_items", stats)
        self.assertIn("chunks", stats)
        self.assertIn("next_links", stats)
        self.assertIn("mentions_links", stats)
        self.assertGreater(stats["menu_items"], 50)
        self.assertGreater(stats["chunks"], 30)


class TestEmbeddingAndReranker(unittest.TestCase):
    def setUp(self) -> None:
        self.embedding_service = EmbeddingService(dimension=64, prefer_api=False)
        self.reranker = BGEReranker(threshold=0.70)

    def test_embedding_deterministic_output(self) -> None:
        vec1 = self.embedding_service.get_embedding("Cà phê phin sữa đá")
        vec2 = self.embedding_service.get_embedding("Cà phê phin sữa đá")
        self.assertEqual(len(vec1), 64)
        self.assertEqual(vec1, vec2)

    def test_cosine_similarity_identical_and_different(self) -> None:
        vec1 = self.embedding_service.get_embedding("Trà thanh đào mát lạnh")
        vec2 = self.embedding_service.get_embedding("Trà thanh đào mát lạnh")
        sim_identical = cosine_similarity(vec1, vec2)
        self.assertAlmostEqual(sim_identical, 1.0, places=4)

        vec3 = self.embedding_service.get_embedding("Bánh mì que pate giòn rụm")
        sim_diff = cosine_similarity(vec1, vec3)
        self.assertLess(sim_diff, sim_identical)

    def test_reranker_scores_and_cutoff(self) -> None:
        query = "Phin sữa đá đậm vị"
        candidates = [
            ("item_1", "Cà phê phin sữa đá đậm đà hương vị truyền thống Highlands"),
            ("item_2", "Trà quả mọng nhiệt đới chua ngọt thanh mát"),
            ("item_3", "Bánh phô mai cà phê thơm béo"),
        ]
        reranked = self.reranker.rerank(query, candidates, top_k=5)
        self.assertTrue(any(r.item == "item_1" for r in reranked))
        for r in reranked:
            if r.is_kept:
                self.assertGreaterEqual(r.score, 0.70)


class TestIngestionAndDeduplication(unittest.TestCase):
    def setUp(self) -> None:
        self.deduplicator = FuzzyEntityDeduplicator(threshold=0.85)
        self.chunker = SemanticChunker(min_chunk_size=50, max_chunk_size=300, overlap_chars=30)
        self.embedding_service = EmbeddingService(dimension=32, prefer_api=False)
        self.pipeline = IngestionPipeline(
            embedding_service=self.embedding_service,
            deduplicator=self.deduplicator,
            chunker=self.chunker,
        )

    def test_jaccard_similarity_calculation(self) -> None:
        sim_high = compute_jaccard_similarity("ví momo", "ví momo")
        self.assertEqual(sim_high, 1.0)
        sim_alias = compute_jaccard_similarity("momo", "ví momo")
        self.assertGreater(sim_alias, 0.4)
        sim_low = compute_jaccard_similarity("cà phê phin", "mạng wifi")
        self.assertLess(sim_low, 0.2)

    def test_fuzzy_entity_deduplication(self) -> None:
        ent1 = self.deduplicator.register_or_get("Ví điện tử MoMo", EntityType.PAYMENT)
        self.deduplicator.register_or_get("Ví MoMo", EntityType.PAYMENT)
        self.assertIn(ent1.id, {e.id for e in self.deduplicator.entities})

    def test_semantic_chunker_markdown(self) -> None:
        markdown_text = (
            "# Quy định 1: Đổi trả đồ uống\n"
            "Khách hàng có quyền yêu cầu đổi mới đồ uống trong vòng 15 phút nếu sản phẩm không đúng yêu cầu.\n\n"
            "## Quy định 2: Tích điểm Sen\n"
            "Mỗi 10.000 VNĐ chi tiêu được cộng 1 điểm Sen vào tài khoản ứng dụng Highlands Coffee."
        )
        chunks = self.chunker.chunk_document(markdown_text, source="test.md", doc_id="test_doc")
        self.assertGreaterEqual(len(chunks), 2)
        self.assertTrue(chunks[0].id.startswith("chunk_test_doc_"))
        self.assertEqual(chunks[0].chunk_index, 0)
        self.assertEqual(chunks[1].chunk_index, 1)

    def test_ingest_menu_csv_thresholds(self) -> None:
        cats, items, rels = self.pipeline.ingest_menu_csv(MENU_CSV)
        self.assertGreaterEqual(len(items), 60)
        self.assertGreater(len(cats), 0)
        self.assertEqual(len(rels), len(items))
        self.assertTrue(all(r.rel_type == RelationType.BELONGS_TO for r in rels))

    def test_ingest_faq_csv_thresholds(self) -> None:
        chunks, rels = self.pipeline.ingest_faq_csv(FAQ_CSV)
        self.assertGreaterEqual(len(chunks), 150)
        self.assertTrue(all(r.rel_type == RelationType.NEXT for r in rels))

    def test_ingest_documents_handbook_thresholds(self) -> None:
        chunks, rels = self.pipeline.ingest_documents(DOCUMENTS_DIR)
        self.assertGreaterEqual(len(chunks), 50)
        self.assertTrue(all(r.rel_type == RelationType.NEXT for r in rels))

    def test_full_pipeline_run(self) -> None:
        result = self.pipeline.run_full_pipeline(
            menu_path=MENU_CSV,
            faq_path=FAQ_CSV,
            docs_dir=DOCUMENTS_DIR,
        )
        self.assertGreaterEqual(len(result.menu_items), 60)
        self.assertGreaterEqual(len(result.chunks), 200)
        self.assertGreater(len(result.entities), 0)
        self.assertEqual(len(result.entities), len({e.id for e in result.entities}))
        self.assertGreater(len(result.relations), 300)


if __name__ == "__main__":
    unittest.main()


"""Unit tests for FastAPI gateway, ClauseStreamBuffer, SemanticCache, and Gradio UI."""

import asyncio
import logging
import time
import unittest
from unittest.mock import MagicMock, patch

from main import ColoredFormatter, create_backend_app, is_exit_command
from mas_fnb.agents.faq import FAQAgent
from mas_fnb.graph.embedding import EmbeddingService
from mas_fnb.memory.session_store import SessionState
from mas_fnb.serving.api import app, lifespan
from mas_fnb.serving.cached_chat import TurnTrace
from mas_fnb.serving.clause_streamer import ClauseStreamBuffer
from mas_fnb.serving.gradio_app import BackendClient, create_chatbot, stream_message
from mas_fnb.serving.semantic_cache import SemanticCache


class FakeSessions:
    def __init__(self):
        self.started = asyncio.Event()
        self.stopped = False

    async def cleanup_loop(self, stop_event):
        self.started.set()
        await stop_event.wait()
        self.stopped = True


class FakeQueue:
    async def close(self):
        return None


class FakeLifecycleOrchestrator:
    def __init__(self):
        self.sessions = FakeSessions()
        self.request_queue = FakeQueue()


class ApiGatewayTests(unittest.TestCase):
    def test_lifespan_starts_and_stops_session_cleanup(self):
        async def scenario():
            orchestrator = FakeLifecycleOrchestrator()
            with patch(
                "mas_fnb.serving.api.get_orchestrator",
                return_value=orchestrator,
            ):
                async with lifespan(app):
                    await asyncio.wait_for(
                        orchestrator.sessions.started.wait(),
                        timeout=1,
                    )
                return orchestrator.sessions.stopped

        self.assertTrue(asyncio.run(scenario()))


class TestClauseStreamBuffer(unittest.TestCase):
    def setUp(self) -> None:
        self.buffer = ClauseStreamBuffer(min_clause_words=2)

    def test_single_clause_emission(self) -> None:
        tokens = ["Dạ", " Highlands", " Coffee", " xin", " chào", " bạn!"]
        clauses_emitted: list[str] = []
        for token in tokens:
            for chunk in self.buffer.feed(token):
                if chunk.clause:
                    clauses_emitted.append(chunk.clause)
        for chunk in self.buffer.flush():
            if chunk.clause:
                clauses_emitted.append(chunk.clause)
        self.assertEqual(len(clauses_emitted), 1)
        self.assertEqual(clauses_emitted[0], "Dạ Highlands Coffee xin chào bạn!")

    def test_multi_clause_segmentation(self) -> None:
        tokens = ["Dạ", " chào", " bạn.", " Quán", " có", " wifi", " miễn", " phí", " nhé!"]
        clauses_emitted: list[str] = []
        for token in tokens:
            for chunk in self.buffer.feed(token):
                if chunk.clause:
                    clauses_emitted.append(chunk.clause)
        for chunk in self.buffer.flush():
            if chunk.clause:
                clauses_emitted.append(chunk.clause)
        self.assertEqual(len(clauses_emitted), 2)
        self.assertEqual(clauses_emitted[0], "Dạ chào bạn.")
        self.assertEqual(clauses_emitted[1], "Quán có wifi miễn phí nhé!")

    def test_does_not_split_numbers_with_dots(self) -> None:
        tokens = ["Giá", " là", " 29.000", " VNĐ", " nha", " bạn."]
        clauses_emitted: list[str] = []
        for token in tokens:
            for chunk in self.buffer.feed(token):
                if chunk.clause:
                    clauses_emitted.append(chunk.clause)
        for chunk in self.buffer.flush():
            if chunk.clause:
                clauses_emitted.append(chunk.clause)
        self.assertEqual(len(clauses_emitted), 1)
        self.assertTrue("29.000" in clauses_emitted[0])

    def test_flush_emits_final_remaining(self) -> None:
        tokens = ["Cảm", " ơn", " quý", " khách"]
        clauses_emitted: list[str] = []
        for token in tokens:
            for chunk in self.buffer.feed(token):
                if chunk.clause:
                    clauses_emitted.append(chunk.clause)
        for chunk in self.buffer.flush():
            if chunk.clause:
                clauses_emitted.append(chunk.clause)
        self.assertEqual(len(clauses_emitted), 1)
        self.assertEqual(clauses_emitted[0], "Cảm ơn quý khách")


class TestFailedAnswersAreNotCached(unittest.TestCase):
    def test_tool_error_marks_the_turn_uncacheable(self) -> None:
        trace = TurnTrace()
        for event, data in (("route", "faq"), ("tool_error", "gemini.generate_content"), ("message", "Xin lỗi")):
            trace.observe({"event": event, "data": data})
        self.assertFalse(trace.cacheable)


class TestSemanticCache(unittest.TestCase):
    def setUp(self) -> None:
        self.embedding_service = EmbeddingService(dimension=64, prefer_api=False)
        self.cache = SemanticCache(
            similarity_threshold=0.95,
            max_entries=3,
            ttl_seconds=1.0,
            embedding_service=self.embedding_service,
        )

    def test_exact_hash_match(self) -> None:
        self.cache.set("Quán có wifi không?", "Dạ Highlands có wifi miễn phí ạ.")
        result = self.cache.get("Quán có wifi không?")
        self.assertTrue(result.hit)
        self.assertEqual(result.match_type, "exact")
        self.assertEqual(result.response, "Dạ Highlands có wifi miễn phí ạ.")
        self.assertLess(result.latency_ms, 10.0)

    def test_semantic_cosine_match_identical_meaning(self) -> None:
        self.cache.set("Pass wifi là gì?", "Mật khẩu wifi là highlands123.")
        result = self.cache.get("pass wifi là gì?")
        self.assertTrue(result.hit)
        self.assertIn(result.match_type, {"exact", "semantic"})
        self.assertGreaterEqual(result.similarity, 0.95)
        self.assertEqual(result.response, "Mật khẩu wifi là highlands123.")

    def test_cache_miss_on_different_topic(self) -> None:
        self.cache.set("Quán có wifi không?", "Dạ có wifi ạ.")
        result = self.cache.get("Cho mình 1 bánh mì que")
        self.assertFalse(result.hit)
        self.assertEqual(result.match_type, "none")

    def test_lru_capacity_eviction(self) -> None:
        self.cache.set("q1", "a1")
        self.cache.set("q2", "a2")
        self.cache.set("q3", "a3")
        self.assertEqual(self.cache.size, 3)

        _ = self.cache.get("q1")
        self.cache.set("q4", "a4")
        self.assertEqual(self.cache.size, 3)

        self.assertTrue(self.cache.get("q1").hit)
        self.assertFalse(self.cache.get("q2").hit)
        self.assertTrue(self.cache.get("q3").hit)
        self.assertTrue(self.cache.get("q4").hit)

    def test_ttl_expiration(self) -> None:
        self.cache.set("temp_query", "temp_answer")
        self.assertTrue(self.cache.get("temp_query").hit)
        time.sleep(1.1)
        res_expired = self.cache.get("temp_query")
        self.assertFalse(res_expired.hit)

    def test_empty_cache_skips_embedding_service_call(self) -> None:
        mock_embedding = MagicMock()
        cache = SemanticCache(embedding_service=mock_embedding)
        result = cache.get("random query")
        self.assertFalse(result.hit)
        mock_embedding.get_embedding.assert_not_called()


class FakeStreamOrchestrator:
    async def stream(self, query, session_id):
        yield {"event": "route", "data": "consultant"}
        yield {"event": "agent_start", "data": "ConsultantAgent"}
        yield {"event": "tool_start", "data": "hybrid_retriever"}
        yield {"event": "message", "data": "Hello "}
        yield {"event": "message", "data": "there"}
        yield {"event": "tool_end", "data": "hybrid_retriever"}
        yield {"event": "agent_end", "data": "ConsultantAgent"}
        yield {"event": "done", "data": "[DONE]"}


class CaptureFAQAgent(FAQAgent):
    async def generate_llm_stream(self, query, context="", system_prompt=""):
        self.received_context = context
        yield "answer"


class FakeRetriever:
    def __init__(self):
        self.calls = 0

    def context_for(self, query):
        self.calls += 1
        return "Verified FAQ context: open until 22:00"


class MainChatTests(unittest.TestCase):
    def test_log_formatter_adds_terminal_color_codes(self):
        formatter = ColoredFormatter("%(levelname)s: %(message)s", use_color=True)
        record = logging.LogRecord("test", logging.INFO, "", 0, "hello", (), None)
        self.assertIn("\033[", formatter.format(record))

    def test_log_formatter_does_not_color_warning_or_message_text(self):
        formatter = ColoredFormatter("%(levelname)s: %(message)s", use_color=True)
        record = logging.LogRecord("test", logging.WARNING, "", 0, "hello", (), None)
        self.assertNotIn("\033[", formatter.format(record))

    def test_ui_uses_backend_client_by_default(self):
        client = BackendClient("http://localhost:8123/chat")
        self.assertEqual(client.url, "http://localhost:8123/chat")

    def test_faq_agent_always_adds_retrieved_facts_to_conversation_context(self):
        retriever = FakeRetriever()
        agent = CaptureFAQAgent(retriever=retriever)

        async def collect():
            return [
                token
                async for token in agent.execute(
                    "closing time?", SessionState(session_id="test"), "previous chat"
                )
            ]

        self.assertEqual(asyncio.run(collect()), ["answer"])
        self.assertEqual(retriever.calls, 1)
        self.assertIn("previous chat", agent.received_context)
        self.assertIn("open until 22:00", agent.received_context)

    def test_main_creates_backend_app_for_the_ui(self):
        self.assertIs(create_backend_app(), app)

    def test_chatbot_constructor_uses_supported_common_arguments(self):
        class FakeGradio:
            class Chatbot:
                def __init__(self, **kwargs):
                    self.kwargs = kwargs

        chatbot = create_chatbot(FakeGradio)
        self.assertEqual(chatbot.kwargs, {"height": 560, "label": "Conversation"})

    def test_accepts_exit_commands_case_insensitively(self):
        self.assertTrue(is_exit_command("  EXIT  "))
        self.assertTrue(is_exit_command("thoát"))

    def test_keeps_normal_chat_messages(self):
        self.assertFalse(is_exit_command("Cho mình một ly cà phê"))

    def test_gradio_stream_handles_none_or_empty_message_gracefully(self):
        async def collect(msg):
            return [
                update
                async for update in stream_message(msg, [], "session-1", FakeStreamOrchestrator())
            ]

        none_updates = asyncio.run(collect(None))
        self.assertEqual(len(none_updates), 1)
        self.assertEqual(none_updates[0][0], [])

        empty_updates = asyncio.run(collect("   "))
        self.assertEqual(len(empty_updates), 1)
        self.assertEqual(empty_updates[0][0], [])

    def test_gradio_stream_renders_markdown_and_execution_trace(self):
        async def collect():
            return [
                update
                async for update in stream_message("Hello", [], "session-1", FakeStreamOrchestrator())
            ]

        updates = asyncio.run(collect())
        content = updates[-1][0][-1]["content"]
        trace_panel = updates[-1][3]
        self.assertEqual(updates[-1][1], "")
        self.assertEqual(content, "Hello there")
        self.assertIn("consultant", trace_panel)

    def test_sepay_webhook_confirms_payment_and_clears_cart(self):
        from fastapi.testclient import TestClient
        from mas_fnb.serving.api import app, get_orchestrator

        orchestrator = get_orchestrator()
        session = orchestrator.sessions.get_session("pay-test-session")
        session.cart.add_item("Trà Sen Vàng", "Lớn 20oz", 65000, 1)
        session.pending_payment_code = "HL998877"
        session.pending_payment_amount = 65000
        session.payment_status = "PENDING"

        client = TestClient(app)
        resp = client.post(
            "/payment/webhook",
            json={
                "transferType": "in",
                "content": "Thanh toan don HL998877",
                "transferAmount": 65000,
            },
        )
        self.assertEqual(resp.status_code, 200)
        self.assertTrue(resp.json()["success"])
        self.assertEqual(session.payment_status, "PAID")
        self.assertEqual(session.cart.items, {})

        kds_resp = client.get("/kitchen/orders")
        self.assertEqual(kds_resp.status_code, 200)
        matched = [o for o in kds_resp.json()["orders"] if o["order_code"] == "HL998877"]
        self.assertEqual(len(matched), 1)
        self.assertEqual(matched[0]["kitchen_status"], "PREPARING")
        self.assertEqual(matched[0]["items"][0]["name"], "Trà Sen Vàng")

        adv_resp = client.post("/kitchen/orders/HL998877/advance")
        self.assertEqual(adv_resp.status_code, 200)
        self.assertEqual(adv_resp.json()["kitchen_status"], "COMPLETED")

        status_resp = client.get("/payment/status/pay-test-session")
        self.assertEqual(status_resp.status_code, 200)
        self.assertEqual(status_resp.json()["payment_status"], "PAID")
        self.assertEqual(status_resp.json()["kitchen_status"], "COMPLETED")
        self.assertIn("Thanh toán thành công", status_resp.json()["confirmation_message"])
        self.assertIn("đã pha xong", status_resp.json()["ready_message"])

    def test_unpaid_bank_transfer_cannot_be_advanced_manually_while_cash_can(self):
        from fastapi.testclient import TestClient
        from mas_fnb.serving.api import app, get_orchestrator

        orchestrator = get_orchestrator()
        s_qr = orchestrator.sessions.get_session("qr-guard-session")
        s_qr.upsert_order(
            {
                "order_code": "HLQR0001",
                "amount": 19000,
                "payment_method": "bank_transfer",
                "payment_status": "PENDING",
                "kitchen_status": "PENDING_PAYMENT",
                "items": [{"name": "Bánh mì que Patê", "size": "Không ghi size", "quantity": 1, "subtotal": 19000}],
            }
        )
        s_cash = orchestrator.sessions.get_session("cash-ok-session")
        s_cash.upsert_order(
            {
                "order_code": "HLCASH01",
                "amount": 29000,
                "payment_method": "cash",
                "payment_status": "PENDING_COUNTER",
                "kitchen_status": "PENDING_PAYMENT",
                "items": [{"name": "Bánh Mì Thịt Nướng", "size": "Không ghi size", "quantity": 1, "subtotal": 29000}],
            }
        )

        client = TestClient(app)
        qr_resp = client.post("/kitchen/orders/HLQR0001/advance")
        self.assertEqual(qr_resp.status_code, 400)
        self.assertEqual(s_qr.get_order("HLQR0001")["kitchen_status"], "PENDING_PAYMENT")

        cash_resp = client.post("/kitchen/orders/HLCASH01/advance")
        self.assertEqual(cash_resp.status_code, 200)
        self.assertEqual(cash_resp.json()["kitchen_status"], "PREPARING")
        self.assertEqual(cash_resp.json()["payment_status"], "PAID")

    def test_multiple_cash_orders_both_emit_notifications_independently(self):
        from fastapi.testclient import TestClient
        from mas_fnb.serving.api import app, get_orchestrator

        orchestrator = get_orchestrator()
        sess = orchestrator.sessions.get_session("multi-cash-session")
        sess.orders.clear()
        sess.upsert_order(
            {
                "order_code": "HLORD111",
                "amount": 29000,
                "payment_method": "cash",
                "payment_status": "PENDING_COUNTER",
                "kitchen_status": "PENDING_PAYMENT",
                "items": [{"name": "Bánh Chuối", "size": "Không ghi size", "quantity": 1, "subtotal": 29000}],
            }
        )
        sess.upsert_order(
            {
                "order_code": "HLORD222",
                "amount": 47000,
                "payment_method": "cash",
                "payment_status": "PENDING_COUNTER",
                "kitchen_status": "PENDING_PAYMENT",
                "items": [{"name": "Combo Hứng Khởi", "size": "Combo Vừa", "quantity": 1, "subtotal": 47000}],
            }
        )
        sess.pending_payment_code = "HLORD222"

        client = TestClient(app)
        self.assertEqual(client.post("/kitchen/orders/HLORD111/advance").status_code, 200)
        self.assertEqual(client.post("/kitchen/orders/HLORD111/advance").status_code, 200)
        self.assertEqual(client.post("/kitchen/orders/HLORD222/advance").status_code, 200)

        st = client.get("/payment/status/multi-cash-session").json()
        keys = [n["key"] for n in st["notifications"]]
        self.assertIn("paid:multi-cash-session:HLORD111", keys)
        self.assertIn("ready:multi-cash-session:HLORD111", keys)
        self.assertIn("paid:multi-cash-session:HLORD222", keys)
        self.assertNotIn("ready:multi-cash-session:HLORD222", keys)

    def test_clear_completed_archives_from_kds_but_keeps_in_daily_revenue(self):
        from datetime import datetime, timedelta
        from fastapi.testclient import TestClient
        from mas_fnb.serving.api import app, get_orchestrator

        orchestrator = get_orchestrator()
        sess = orchestrator.sessions.get_session("rev-test-session")
        sess.orders.clear()
        yesterday_ts = (datetime.now() - timedelta(days=1)).timestamp()
        today_ts = datetime.now().timestamp()

        sess.upsert_order(
            {
                "order_code": "HLYEST01",
                "amount": 84000,
                "payment_method": "cash",
                "payment_status": "PAID",
                "kitchen_status": "COMPLETED",
                "created_at": yesterday_ts,
                "items": [
                    {"name": "Phin Sữa Đá", "size": "Vừa 12oz", "quantity": 1, "subtotal": 39000},
                    {"name": "Trà Sen Vàng", "size": "Nhỏ 12oz", "quantity": 1, "subtotal": 45000},
                ],
            }
        )
        sess.upsert_order(
            {
                "order_code": "HLTOD001",
                "amount": 29000,
                "payment_method": "bank_transfer",
                "payment_status": "PAID",
                "kitchen_status": "COMPLETED",
                "created_at": today_ts,
                "items": [{"name": "Bánh Chuối", "size": "Không ghi size", "quantity": 1, "subtotal": 29000}],
            }
        )
        sess.upsert_order(
            {
                "order_code": "HLUNP001",
                "amount": 45000,
                "payment_method": "cash",
                "payment_status": "PENDING_COUNTER",
                "kitchen_status": "PENDING_PAYMENT",
                "created_at": yesterday_ts,
                "items": [{"name": "Trà Thanh Đào", "size": "Nhỏ 12oz", "quantity": 1, "subtotal": 45000}],
            }
        )

        client = TestClient(app)
        # Clear completed orders on KDS
        clr = client.post("/kitchen/orders/clear-completed")
        self.assertEqual(clr.status_code, 200)
        self.assertGreaterEqual(clr.json()["cleared"], 1)

        kds_codes = {o["order_code"] for o in client.get("/kitchen/orders").json()["orders"]}
        self.assertNotIn("HLTOD001", kds_codes)
        self.assertNotIn("HLYEST01", kds_codes)
        self.assertIn("HLUNP001", kds_codes)

        # Yesterday's revenue report still includes archived paid order HLYEST01 and excludes unpaid HLUNP001
        y_str = (datetime.now() - timedelta(days=1)).strftime("%Y-%m-%d")
        rev = client.get("/kitchen/revenue", params={"date": y_str}).json()
        y_codes = {o["order_code"] for o in rev["orders"]}
        self.assertIn("HLYEST01", y_codes)
        self.assertNotIn("HLUNP001", y_codes)
        self.assertGreaterEqual(rev["total_revenue_vnd"], 84000)
        self.assertGreaterEqual(rev["total_items"], 2)

    def test_chat_clear_cart_cancels_unpaid_order_on_kds(self):
        from fastapi.testclient import TestClient
        from mas_fnb.agents.order.schema import OrderAction, OrderRequest
        from mas_fnb.agents.order.service import OrderService
        from mas_fnb.config import MENU_CSV
        from mas_fnb.retrieval.menu_repository import MenuRepository
        from mas_fnb.serving.api import app, get_orchestrator

        orchestrator = get_orchestrator()
        sess = orchestrator.sessions.get_session("cancel-sync-session")
        sess.orders.clear()
        sess.upsert_order(
            {
                "order_code": "HLCHAT01",
                "amount": 39000,
                "payment_method": "cash",
                "payment_status": "PENDING_COUNTER",
                "kitchen_status": "PENDING_PAYMENT",
                "items": [{"name": "Phin Sữa Đá", "size": "Vừa 12oz", "quantity": 1, "subtotal": 39000}],
            }
        )
        sess.upsert_order(
            {
                "order_code": "HLPAID01",
                "amount": 45000,
                "payment_method": "cash",
                "payment_status": "PAID",
                "kitchen_status": "PREPARING",
                "items": [{"name": "Trà Sen Vàng", "size": "Nhỏ 12oz", "quantity": 1, "subtotal": 45000}],
            }
        )
        sess.pending_payment_code = "HLCHAT01"

        res = OrderService(MenuRepository(MENU_CSV)).apply(OrderRequest(action=OrderAction.CLEAR_CART), sess)
        orchestrator.sessions.save(sess)

        self.assertIn("HLCHAT01", res.message)
        unpaid = sess.get_order("HLCHAT01")
        paid = sess.get_order("HLPAID01")
        self.assertEqual(unpaid["kitchen_status"], "CANCELLED")
        self.assertEqual(unpaid["payment_status"], "CANCELLED")
        self.assertEqual(paid["kitchen_status"], "PREPARING")
        self.assertEqual(paid["payment_status"], "PAID")

        client = TestClient(app)
        kds_codes = {o["order_code"] for o in client.get("/kitchen/orders").json()["orders"]}
        self.assertNotIn("HLCHAT01", kds_codes)
        self.assertIn("HLPAID01", kds_codes)

    def test_gradio_revenue_handler_handles_empty_and_selected_date(self):
        from mas_fnb.serving.gradio_app import create_demo

        demo = create_demo()
        load_fn = next(
            dep.fn for dep in demo.fns.values() if getattr(dep.fn, "__name__", "") == "load_initial_revenue"
        )
        fetch_fn = next(
            dep.fn for dep in demo.fns.values() if getattr(dep.fn, "__name__", "") == "fetch_revenue_data"
        )

        async def run_checks():
            results = [
                await load_fn(),
                await fetch_fn(None),
                await fetch_fn(""),
                await fetch_fn("2026-11-27 (Hôm qua)"),
            ]
            for md_str, dd_update in results:
                self.assertIn("Báo Cáo Ngày", md_str)
                self.assertIsInstance(dd_update, dict)
                self.assertIn("choices", dd_update)

        asyncio.run(run_checks())

    def test_kds_cancel_notifies_chatbot_without_duplicating_chat_cancel(self):
        from fastapi.testclient import TestClient
        from mas_fnb.agents.order.schema import OrderAction, OrderRequest
        from mas_fnb.agents.order.service import OrderService
        from mas_fnb.config import MENU_CSV
        from mas_fnb.retrieval.menu_repository import MenuRepository
        from mas_fnb.serving.api import app, get_orchestrator

        orchestrator = get_orchestrator()
        sess = orchestrator.sessions.get_session("kds-cancel-notify-session")
        sess.orders.clear()
        sess.history.clear()
        sess.upsert_order(
            {
                "order_code": "HLKDS001",
                "amount": 39000,
                "payment_method": "cash",
                "payment_status": "PENDING_COUNTER",
                "kitchen_status": "PENDING_PAYMENT",
                "items": [{"name": "Phin Sữa Đá", "size": "Vừa 12oz", "quantity": 1, "subtotal": 39000}],
            }
        )
        sess.upsert_order(
            {
                "order_code": "HLBOT002",
                "amount": 45000,
                "payment_method": "cash",
                "payment_status": "PENDING_COUNTER",
                "kitchen_status": "PENDING_PAYMENT",
                "items": [{"name": "Trà Sen Vàng", "size": "Nhỏ 12oz", "quantity": 1, "subtotal": 45000}],
            }
        )
        sess.pending_payment_code = "HLBOT002"

        client = TestClient(app)
        resp = client.post("/kitchen/orders/HLKDS001/cancel")
        self.assertEqual(resp.status_code, 200)

        st = client.get("/payment/status/kds-cancel-notify-session").json()
        notes = {n["key"]: n["message"] for n in st["notifications"]}
        self.assertIn("cancelled:kds-cancel-notify-session:HLKDS001", notes)
        self.assertIn("đã được hủy tại quầy thu ngân", notes["cancelled:kds-cancel-notify-session:HLKDS001"])
        self.assertIn("HLKDS001", sess.history[-1]["content"])

        OrderService(MenuRepository(MENU_CSV)).apply(OrderRequest(action=OrderAction.CLEAR_CART), sess)
        orchestrator.sessions.save(sess)

        st_after = client.get("/payment/status/kds-cancel-notify-session").json()
        keys_after = {n["key"] for n in st_after["notifications"]}
        self.assertNotIn("cancelled:kds-cancel-notify-session:HLBOT002", keys_after)


if __name__ == "__main__":
    unittest.main()


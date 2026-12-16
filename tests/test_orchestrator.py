"""Unit tests for AgentOrchestrator, RequestQueue, and TurnLogger."""

import asyncio
import datetime
import shutil
import tempfile
import unittest

from mas_fnb.memory.session_store import SessionStore
from mas_fnb.orchestrator.agent_orchestrator import AgentOrchestrator
from mas_fnb.orchestrator.request_queue import RequestQueue, RequestQueueTimeout
from mas_fnb.orchestrator.turn_logger import TurnLogger


class FakeRouter:
    def __init__(self, action):
        self.payload = action if isinstance(action, dict) else {"actions": [action], "segments": []}

    def classify(self, query: str) -> dict:
        return self.payload


class FakeAgent:
    name = "FakeAgent"

    def __init__(self, delay: float = 0.0):
        self.received_context = ""
        self.delay = delay

    async def execute(self, query, session, context=""):
        self.received_context = context
        await asyncio.sleep(self.delay)
        yield f"handled:{query}"


class EventfulFakeAgent(FakeAgent):
    def set_event_sink(self, sink):
        self.event_sink = sink

    async def execute(self, query, session, context=""):
        await self.event_sink({"event": "tool_start", "data": "demo_tool"})
        yield f"handled:{query}"
        await self.event_sink({"event": "tool_end", "data": "demo_tool"})


class FailingAgent(FakeAgent):
    name = "FailingAgent"

    async def execute(self, query, session, context=""):
        raise RuntimeError("boom")
        yield ""


class FakeSummarizer:
    def __init__(self):
        self.calls = 0

    async def summarize(self, previous_summary, old_messages):
        self.calls += 1
        return "Earlier conversation summary."


MULTI_PAYLOAD = {
    "actions": ["faq", "order"],
    "segments": [
        {"intent": "ignore", "text": "Hello ban iu,"},
        {"intent": "faq", "text": "wifi password la gi?"},
        {"intent": "order", "text": "chot 1 Tra Thanh Dao."},
    ],
}


class NamedAgent(FakeAgent):
    def __init__(self, name, delay=0.0):
        super().__init__(delay)
        self.name = name


class AgentOrchestratorTests(unittest.TestCase):
    def test_routes_query_to_specialized_agent(self):
        agent = FakeAgent()
        events = asyncio.run(
            self.collect(
                AgentOrchestrator(
                    router=FakeRouter("consultant"), agents={"consultant": agent}
                ).stream("Mon nao it ngot?", "session-1")
            )
        )
        self.assertEqual(events[0], {"event": "route", "data": "consultant"})
        self.assertEqual(events[1], {"event": "agent_start", "data": "FakeAgent"})
        self.assertEqual(events[2], {"event": "message", "data": "handled:Mon nao it ngot?"})
        self.assertIn("Mon nao it ngot?", agent.received_context)

    def test_forwards_agent_and_tool_lifecycle_events(self):
        events = asyncio.run(
            self.collect(
                AgentOrchestrator(
                    router=FakeRouter("consultant"), agents={"consultant": EventfulFakeAgent()}
                ).stream("hello", "session-1")
            )
        )
        self.assertEqual(
            [(event["event"], event["data"]) for event in events],
            [
                ("route", "consultant"),
                ("agent_start", "FakeAgent"),
                ("tool_start", "demo_tool"),
                ("message", "handled:hello"),
                ("tool_end", "demo_tool"),
                ("agent_end", "FakeAgent"),
                ("done", "[DONE]"),
            ],
        )

    def test_multi_intent_dispatches_each_segment_to_its_agent_in_order(self):
        faq, order = NamedAgent("FAQAgent"), NamedAgent("OrderAgent")
        events = asyncio.run(
            self.collect(
                AgentOrchestrator(
                    router=FakeRouter(MULTI_PAYLOAD), agents={"faq": faq, "order": order}
                ).stream("full message", "session-1")
            )
        )
        self.assertEqual(events[0], {"event": "route", "data": "faq,order"})
        messages = [e["data"] for e in events if e["event"] == "message"]
        self.assertIn("handled:wifi password la gi?", messages)
        self.assertIn("handled:chot 1 Tra Thanh Dao.", messages)
        self.assertLess(
            messages.index("handled:wifi password la gi?"),
            messages.index("handled:chot 1 Tra Thanh Dao."),
        )
        self.assertEqual(
            [e["data"] for e in events if e["event"] == "agent_start"],
            ["FAQAgent", "OrderAgent"],
        )
        self.assertEqual(events[-1], {"event": "done", "data": "[DONE]"})

    def test_multi_intent_agents_run_in_parallel(self):
        faq, order = NamedAgent("FAQAgent", delay=0.3), NamedAgent("OrderAgent", delay=0.3)
        orchestrator = AgentOrchestrator(
            router=FakeRouter(MULTI_PAYLOAD), agents={"faq": faq, "order": order}
        )
        loop = asyncio.new_event_loop()
        try:
            started = loop.time()
            loop.run_until_complete(self.collect(orchestrator.stream("x", "session-1")))
            elapsed = loop.time() - started
        finally:
            loop.close()
        self.assertLess(elapsed, 0.55)

    def test_multi_intent_answer_is_stored_once_in_session(self):
        orchestrator = AgentOrchestrator(
            router=FakeRouter(MULTI_PAYLOAD),
            agents={"faq": NamedAgent("FAQAgent"), "order": NamedAgent("OrderAgent")},
        )
        asyncio.run(self.collect(orchestrator.stream("x", "session-1")))
        history = orchestrator.sessions.get_session("session-1").history
        self.assertEqual(len(history), 2)
        self.assertIn("handled:wifi password la gi?", history[-1]["content"])
        self.assertIn("handled:chot 1 Tra Thanh Dao.", history[-1]["content"])

    def test_same_intent_segments_are_merged_into_one_agent_call(self):
        payload = {
            "actions": ["order"],
            "segments": [
                {"intent": "order", "text": "1 tra dao"},
                {"intent": "order", "text": "1 ca phe"},
            ],
        }
        events = asyncio.run(
            self.collect(
                AgentOrchestrator(
                    router=FakeRouter(payload), agents={"order": FakeAgent()}
                ).stream("x", "session-1")
            )
        )
        self.assertEqual(
            [e["data"] for e in events if e["event"] == "message"],
            ["handled:1 tra dao 1 ca phe"],
        )

    def test_failing_agent_emits_error_without_blocking_others(self):
        events = asyncio.run(
            self.collect(
                AgentOrchestrator(
                    router=FakeRouter(MULTI_PAYLOAD),
                    agents={"faq": FailingAgent(), "order": NamedAgent("OrderAgent")},
                ).stream("x", "session-1")
            )
        )
        kinds = [e["event"] for e in events]
        self.assertIn("error", kinds)
        self.assertIn(
            "handled:chot 1 Tra Thanh Dao.",
            [e["data"] for e in events if e["event"] == "message"],
        )
        self.assertEqual(events[-1], {"event": "done", "data": "[DONE]"})

    def test_summarizes_session_after_history_threshold(self):
        summarizer = FakeSummarizer()
        orchestrator = AgentOrchestrator(
            router=FakeRouter("consultant"),
            agents={"consultant": FakeAgent()},
            sessions=SessionStore(context_window_tokens=40),
            summarizer=summarizer,
        )
        for index in range(11):
            asyncio.run(self.collect(orchestrator.stream(f"question-{index}", "session-1")))
        session = orchestrator.sessions.get_session("session-1")
        self.assertGreaterEqual(summarizer.calls, 1)
        self.assertEqual(session.summary, "Earlier conversation summary.")
        self.assertEqual(len(session.history), 10)

    def test_ignore_intent_does_not_dispatch_to_a_specialized_agent(self):
        events = asyncio.run(
            self.collect(
                AgentOrchestrator(router=FakeRouter("ignore"), agents={}).stream(
                    "Xin chao", "session-1"
                )
            )
        )
        self.assertEqual(
            events,
            [
                {"event": "route", "data": "ignore"},
                {
                    "event": "message",
                    "data": "Dạ Highlands Coffee xin chào bạn! Mình có thể hỗ trợ bạn xem menu, tư vấn đồ uống hoặc đặt món ngay nhé ạ!",
                },
                {"event": "done", "data": "[DONE]"},
            ],
        )

    def test_ignore_intent_dispatches_to_chitchat_agent_when_registered(self):
        chitchat = NamedAgent("ChitchatAgent")
        events = asyncio.run(
            self.collect(
                AgentOrchestrator(
                    router=FakeRouter("ignore"),
                    agents={"ignore": chitchat},
                ).stream("Bạn là ai?", "session-1")
            )
        )
        self.assertEqual(
            [(e["event"], e["data"]) for e in events],
            [
                ("route", "ignore"),
                ("agent_start", "ChitchatAgent"),
                ("message", "handled:Bạn là ai?"),
                ("agent_end", "ChitchatAgent"),
                ("done", "[DONE]"),
            ],
        )

    def test_multi_intent_scopes_each_agent_context_without_affecting_single_intent(self):
        single_agent = NamedAgent("ConsultantAgent")
        asyncio.run(
            self.collect(
                AgentOrchestrator(
                    router=FakeRouter("consultant"),
                    agents={"consultant": single_agent},
                ).stream("Tư vấn bánh ngọt", "session-single")
            )
        )
        self.assertNotIn("PARALLEL MULTI-AGENT TURN COORDINATION", single_agent.received_context)

        order_agent = NamedAgent("OrderAgent")
        consult_agent = NamedAgent("ConsultantAgent")
        faq_agent = NamedAgent("FAQAgent")
        multi_payload = {
            "actions": ["order", "consultant", "faq"],
            "segments": [
                {"intent": "order", "text": "Cho mình 1 Phin Sữa Đá size vừa"},
                {"intent": "consultant", "text": "tư vấn thêm món bánh ăn kèm"},
                {"intent": "faq", "text": "cho xin pass wifi"},
            ],
        }
        asyncio.run(
            self.collect(
                AgentOrchestrator(
                    router=FakeRouter(multi_payload),
                    agents={"order": order_agent, "consultant": consult_agent, "faq": faq_agent},
                ).stream(
                    "Cho mình 1 Phin Sữa Đá size vừa, tư vấn thêm món bánh ăn kèm và cho xin pass wifi",
                    "session-multi",
                )
            )
        )
        self.assertIn("PARALLEL MULTI-AGENT TURN COORDINATION", consult_agent.received_context)
        self.assertIn("order, faq", consult_agent.received_context)
        self.assertIn("tư vấn thêm món bánh ăn kèm", consult_agent.received_context)
        self.assertIn("PARALLEL MULTI-AGENT TURN COORDINATION", faq_agent.received_context)
        self.assertIn("order, consultant", faq_agent.received_context)

    def test_multi_intent_order_skips_mid_turn_followup_and_duplicate_consultant(self):
        from mas_fnb.agents.order.agent import OrderAgent

        class StubOrderAgent(OrderAgent):
            async def extract_order_request(self, query, session=None, context=""):
                from mas_fnb.agents.order.schema import OrderRequest

                return OrderRequest.model_validate(
                    {
                        "action": "add",
                        "needs_consultation": True,
                        "consultation_question": "tư vấn thêm món bánh ăn kèm",
                        "items": [{"item_name": "Phin Sữa Đá", "size": "M", "quantity": 1}],
                    }
                )

        class StubConsultant(FakeAgent):
            name = "ConsultantAgent"

            def __init__(self):
                super().__init__()
                self.calls = 0

            async def execute(self, query, session, context=""):
                self.calls += 1
                yield "Gợi ý bánh Tiramisu."

        consultant = StubConsultant()
        order_agent = StubOrderAgent(consultant=consultant)
        faq_agent = NamedAgent("FAQAgent")
        payload = {
            "actions": ["order", "consultant", "faq"],
            "segments": [
                {"intent": "order", "text": "Cho mình 1 Phin Sữa Đá size vừa"},
                {"intent": "consultant", "text": "tư vấn thêm món bánh ăn kèm"},
                {"intent": "faq", "text": "pass wifi là gì"},
            ],
        }
        events = asyncio.run(
            self.collect(
                AgentOrchestrator(
                    router=FakeRouter(payload),
                    agents={"order": order_agent, "consultant": consultant, "faq": faq_agent},
                ).stream("full query", "session-compound")
            )
        )
        full_text = "".join(e["data"] for e in events if e["event"] == "message")
        self.assertIn("Đã thêm 1x Phin Sữa Đá", full_text)
        self.assertNotIn("Bạn muốn dùng thêm món gì nữa không, hay muốn thanh toán luôn", full_text)
        self.assertEqual(consultant.calls, 1)
        self.assertIn("Gợi ý bánh Tiramisu.", full_text)
        self.assertIn("handled:pass wifi là gì", full_text)

    @staticmethod
    async def collect(stream):
        return [event async for event in stream]


class RequestQueueTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.queue = RequestQueue(
            max_concurrency=2,
            timeout_seconds=1,
            backoff_seconds=0.001,
        )

    async def asyncTearDown(self):
        await self.queue.close()

    async def test_uses_semaphore_for_concurrency_limit(self):
        self.assertIsInstance(self.queue._semaphore, asyncio.Semaphore)
        self.assertEqual(self.queue._semaphore._value, 2)

    async def test_limits_concurrent_operations_and_preserves_start_order(self):
        active = 0
        maximum_active = 0
        started = []

        async def operation(index):
            nonlocal active, maximum_active
            started.append(index)
            active += 1
            maximum_active = max(maximum_active, active)
            await asyncio.sleep(0.01)
            active -= 1
            return index

        results = await asyncio.gather(
            *(self.queue.run(lambda index=index: operation(index)) for index in range(4))
        )
        self.assertEqual(results, [0, 1, 2, 3])
        self.assertEqual(started, [0, 1, 2, 3])
        self.assertLessEqual(maximum_active, 2)

    async def test_times_out_when_request_waits_too_long(self):
        queue = RequestQueue(
            max_concurrency=1,
            timeout_seconds=0.05,
            backoff_seconds=0.001,
        )
        blocker = asyncio.Event()

        async def long_operation():
            await blocker.wait()

        first = asyncio.create_task(queue.run(long_operation))
        await asyncio.sleep(0.01)

        with self.assertRaises(RequestQueueTimeout):
            await queue.run(lambda: asyncio.sleep(0))

        blocker.set()
        await first
        await queue.close()

    async def test_retries_transient_failure_three_times(self):
        calls = 0

        async def flaky_operation():
            nonlocal calls
            calls += 1
            if calls <= 3:
                raise RuntimeError("temporary failure")
            return "ok"

        result = await self.queue.run(flaky_operation)
        self.assertEqual(result, "ok")
        self.assertEqual(calls, 4)


class TurnLoggerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.mkdtemp(prefix="test_turn_logger_")
        self.logger = TurnLogger(log_dir=self.temp_dir)

    def tearDown(self) -> None:
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_log_turn_creates_file_with_required_sections(self) -> None:
        session_id = "test-session-123"
        query = "Cho 1 phin sữa đá và cà phê muối"
        route_label = "order"
        plan = [("order", query)]
        events = [
            {"event": "route", "data": "order"},
            {"event": "agent_start", "data": "OrderAgent"},
            {"event": "tool_start", "data": "order_service"},
            {"event": "tool_end", "data": "order_service"},
            {"event": "agent_end", "data": "OrderAgent"},
        ]
        response = "Dạ quán có các size..."
        cart = "1x Phin Sữa Đá (45,000 VND)"
        turn_logs = [
            "2026-10-27 15:13:09 | DEBUG | mas_fnb.router | Classifying query...",
            "2026-10-27 15:13:09 | INFO  | mas_fnb.order  | Parsing menu items...",
        ]

        log_path = self.logger.log_turn(
            session_id=session_id,
            query=query,
            route_label=route_label,
            plan=plan,
            events=events,
            response=response,
            cart_summary=cart,
            turn_logs=turn_logs,
        )

        self.assertTrue(log_path.exists())
        self.assertEqual(log_path.parent.name, datetime.date.today().strftime("%Y-%m-%d"))
        content = log_path.read_text(encoding="utf-8")
        self.assertIn("CHAT TURN EXECUTION LOG", content)
        self.assertIn("Request ID :", content)
        self.assertIn(session_id, content)
        self.assertIn(query, content)
        self.assertIn("Route Selected: order", content)
        self.assertIn("Agent: order", content)
        self.assertIn("[tool_start] order_service", content)
        self.assertIn("Classifying query...", content)
        self.assertIn("Parsing menu items...", content)
        self.assertIn(response, content)
        self.assertIn(cart, content)
        self.assertIn("None (Successful)", content)

    def test_log_turn_preserves_custom_request_id(self) -> None:
        log_path = self.logger.log_turn(
            session_id="sess-abc",
            query="hello",
            route_label="ignore",
            plan=[],
            events=[],
            response="hi",
            request_id="req-custom-999",
        )
        content = log_path.read_text(encoding="utf-8")
        self.assertIn("Request ID : req-custom-999", content)

    def test_multiple_turns_in_same_conversation_append_to_single_file(self) -> None:
        p1 = self.logger.log_turn(
            session_id="req-conv123",
            query="cho 1 ly freeze",
            route_label="order",
            plan=[("order", "cho 1 ly freeze")],
            events=[],
            response="Bạn chọn size nào?",
        )
        p2 = self.logger.log_turn(
            session_id="req-conv123",
            query="size L đi",
            route_label="order",
            plan=[("order", "size L đi")],
            events=[],
            response="Đã thêm 1x Freeze Trà Xanh (Lớn 20oz)",
        )
        self.assertEqual(p1, p2)
        self.assertEqual(p1.name, "req-conv123.log")
        content = p1.read_text(encoding="utf-8")
        self.assertIn("cho 1 ly freeze", content)
        self.assertIn("size L đi", content)


if __name__ == "__main__":
    unittest.main()


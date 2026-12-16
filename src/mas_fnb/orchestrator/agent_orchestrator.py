import asyncio
import logging
from collections.abc import AsyncGenerator, Mapping
from typing import Protocol

from mas_fnb.router.router_agent import RouterAgent
from mas_fnb.orchestrator.request_queue import RequestQueue
from mas_fnb.orchestrator.turn_logger import TurnLogger, current_turn_intents, current_turn_logs
from mas_fnb.memory.session_store import SessionState, SessionStore, SessionSummarizer
from mas_fnb.agents import ChitchatAgent, ConsultantAgent, FAQAgent, OrderAgent
from mas_fnb.retrieval.graph_rag_retriever import GraphRagRetriever

logger = logging.getLogger(__name__)

AGENT_SEPARATOR = "\n\n"
INVALID_SEGMENT_STRINGS = frozenset({"", "...", "..", "."})
STREAM_END = "stream_end"


class SpecializedAgent(Protocol):
    name: str

    async def execute(
        self,
        query: str,
        session: SessionState,
        context: str = "",
    ) -> AsyncGenerator[str, None]: ...


class AgentOrchestrator:
    """Routes a user message to one or more specialized agents.

    The router splits a message into segments with intents. Segments sharing an
    intent are merged into one sub-query, every selected agent runs in parallel,
    and the answers are streamed back in segment order (the first agent streams
    live while the others buffer until their turn).
    """

    def __init__(
        self,
        router: RouterAgent | None = None,
        agents: Mapping[str, SpecializedAgent] | None = None,
        sessions: SessionStore | None = None,
        summarizer: SessionSummarizer | None = None,
        request_queue: RequestQueue | None = None,
        turn_logger: TurnLogger | None = None,
    ) -> None:
        self.router = router or RouterAgent()
        self.request_queue = request_queue or RequestQueue()
        self.agents = self._default_agents(self.request_queue) if agents is None else agents
        self.sessions = sessions or SessionStore()
        self.summarizer = summarizer
        self.turn_logger = turn_logger or TurnLogger()

    @staticmethod
    def _default_agents(request_queue: RequestQueue) -> dict[str, SpecializedAgent]:
        retriever = GraphRagRetriever.from_default_paths()
        consultant = ConsultantAgent(retriever, request_queue)
        return {
            "order": OrderAgent(retriever.menu, request_queue, consultant=consultant),
            "consultant": consultant,
            "faq": FAQAgent(retriever, request_queue),
            "ignore": ChitchatAgent(request_queue),
        }

    @staticmethod
    def _intents(routed: Mapping) -> dict[str, list[str]]:
        """Ordered non-ignore intents -> their segment texts."""
        segments = [
            (seg.get("intent", ""), seg.get("text", "").strip())
            for seg in routed.get("segments", ())
        ]
        valid_segments = [
            (intent, text)
            for intent, text in segments
            if intent and intent != "ignore" and text and text not in INVALID_SEGMENT_STRINGS
        ]
        grouped: dict[str, list[str]] = {}
        for intent, text in valid_segments:
            grouped.setdefault(intent, []).append(text)

        fallback_actions = {a: [] for a in routed.get("actions", ()) if a != "ignore"}
        return grouped or fallback_actions

    def _plan(self, query: str, intents: Mapping[str, list[str]]) -> list[tuple[str, str]]:
        """(intent, sub-query) for every intent that has a registered agent."""
        return [
            (
                intent,
                " ".join(
                    t for t in texts
                    if t and t not in INVALID_SEGMENT_STRINGS
                ).strip() or query,
            )
            for intent, texts in intents.items()
            if intent in self.agents
        ]

    @staticmethod
    def _agent_context(
        conversation_context: str,
        plan: list[tuple[str, str]],
        intent: str,
        sub_query: str,
    ) -> str:
        """Scope multi-intent turns so each parallel agent answers only its own sub-query."""
        if len(plan) <= 1:
            return conversation_context
        peers = ", ".join(other for other, _ in plan if other != intent)
        coordination_note = (
            "PARALLEL MULTI-AGENT TURN COORDINATION:\n"
            f"- The customer's latest message has multiple requests handled in parallel (peer agents: {peers}).\n"
            f"- Your ONLY responsibility in this turn is: {sub_query!r}.\n"
            "- Use Conversation History only to resolve references (such as pairing an item just mentioned), "
            "and SILENTLY IGNORE requests handled by peer agents — do NOT answer, guess, or add disclaimers for them."
        )
        return f"{conversation_context}\n\n{coordination_note}" if conversation_context else coordination_note

    async def _run_agent(
        self,
        agent: SpecializedAgent,
        query: str,
        session: SessionState,
        context: str,
        out: asyncio.Queue[dict[str, str]],
    ) -> None:
        """Run one agent, pushing its ordered events into its own queue."""
        agent_name = getattr(agent, "name", type(agent).__name__)
        set_sink = getattr(agent, "set_event_sink", lambda _: None)

        async def sink(event: dict[str, str]) -> None:
            await out.put(event)

        try:
            await out.put({"event": "agent_start", "data": agent_name})
            set_sink(sink)
            async for token in agent.execute(query, session, context):
                await out.put({"event": "message", "data": token})
            await out.put({"event": "agent_end", "data": agent_name})
        except Exception as exc:
            logger.exception("agent.failed agent=%s", agent_name)
            await out.put({"event": "error", "data": str(exc)})
        finally:
            await out.put({"event": STREAM_END, "data": ""})

    async def stream(self, query: str, session_id: str) -> AsyncGenerator[dict[str, str], None]:
        turn_buffer: list[str] = []
        token = current_turn_logs.set(turn_buffer)
        try:
            async for event in self._stream_internal(query, session_id, turn_buffer):
                yield event
        finally:
            current_turn_logs.reset(token)

    async def _stream_internal(
        self,
        query: str,
        session_id: str,
        turn_buffer: list[str],
    ) -> AsyncGenerator[dict[str, str], None]:
        request_id = session_id or "default"
        logger.info("TURN START request_id=%s session_id=%s query=%r", request_id, session_id, query)
        session = self.sessions.get_session(session_id)
        logger.debug("session.loaded session_id=%s history=%d", session_id, len(session.history))

        try:
            routed = self.router.classify(query, history=session.history)
        except TypeError:
            routed = self.router.classify(query)
        intents = self._intents(routed)

        route_label = ",".join(intents) or "ignore"
        logger.info("EVENT route action=%s session_id=%s", route_label, session_id)
        session.add_message("user", query)
        yield {"event": "route", "data": route_label}
        recorded_events: list[dict[str, str]] = [{"event": "route", "data": route_label}]

        plan = self._plan(query, intents)
        if not plan and "ignore" in self.agents:
            plan = [("ignore", query)]
        if not plan:
            logger.debug("stream.no_agent action=%s", route_label)
            greeting = "Dạ Highlands Coffee xin chào bạn! Mình có thể hỗ trợ bạn xem menu, tư vấn đồ uống hoặc đặt món ngay nhé ạ!"
            session.add_message("assistant", greeting)
            yield {"event": "message", "data": greeting}
            recorded_events.append({"event": "message", "data": greeting})
            try:
                cart_info = session.cart.format_summary(lang="vi") if session.cart else "Giỏ hàng trống"
                self.turn_logger.log_turn(
                    session_id=session_id,
                    query=query,
                    route_label=route_label,
                    plan=[],
                    events=recorded_events,
                    response=greeting,
                    cart_summary=cart_info,
                    turn_logs=turn_buffer,
                    request_id=request_id,
                )
            except Exception as log_err:
                logger.warning("TurnLogger failed to write log: %s", log_err)
            logger.info("EVENT done session_id=%s", session_id)
            yield {"event": "done", "data": "[DONE]"}
            return

        conversation_context = session.build_context()
        logger.debug("context.built session_id=%s chars=%d", session_id, len(conversation_context))

        queues: list[asyncio.Queue[dict[str, str]]] = [asyncio.Queue() for _ in plan]
        intents_token = current_turn_intents.set(tuple(intent for intent, _ in plan))
        try:
            tasks = [
                asyncio.create_task(
                    self._run_agent(
                        self.agents[intent],
                        sub_query,
                        session,
                        self._agent_context(conversation_context, plan, intent, sub_query),
                        queue,
                    )
                )
                for (intent, sub_query), queue in zip(plan, queues)
            ]
        finally:
            current_turn_intents.reset(intents_token)
        logger.info(
            "EVENT dispatch session_id=%s agents=%s",
            session_id,
            [(intent, sub_query) for intent, sub_query in plan],
        )

        answers: list[str] = []
        errors: list[bool] = []
        try:
            for index, queue in enumerate(queues):
                parts: list[str] = []
                if index > 0 and not errors:
                    yield {"event": "message", "data": AGENT_SEPARATOR}
                while True:
                    event = await queue.get()
                    if event["event"] == STREAM_END:
                        break
                    recorded_events.append(event)
                    handlers = {
                        "message": lambda d: parts.append(d),
                        "error": lambda _: errors.append(True),
                    }
                    handlers.get(event["event"], lambda _: None)(event["data"])
                    logger.info("EVENT %s data=%s", event["event"], event["data"])
                    yield event
                answers.append("".join(parts))
            await asyncio.gather(*tasks)

            if not errors:
                answer = AGENT_SEPARATOR.join(part for part in answers if part)
                session.add_message("assistant", answer)
                logger.debug("session.updated session_id=%s answer_chars=%d", session_id, len(answer))
                if self.summarizer:
                    logger.debug("summary.check session_id=%s", session_id)
                    await self.sessions.summarize_if_needed(session_id, self.summarizer)
                self.sessions.save(session)
        finally:
            for task in tasks:
                task.done() or task.cancel()
            try:
                final_answer = AGENT_SEPARATOR.join(part for part in answers if part)
                cart_info = session.cart.format_summary(lang="vi") if session.cart else "Giỏ hàng trống"
                self.turn_logger.log_turn(
                    session_id=session_id,
                    query=query,
                    route_label=route_label,
                    plan=plan,
                    events=recorded_events,
                    response=final_answer,
                    cart_summary=cart_info,
                    error="One or more agents encountered an error" if errors else "",
                    turn_logs=turn_buffer,
                    request_id=request_id,
                )
            except Exception as log_err:
                logger.warning("TurnLogger failed to write log: %s", log_err)
        logger.info("EVENT done session_id=%s", session_id)
        yield {"event": "done", "data": "[DONE]"}

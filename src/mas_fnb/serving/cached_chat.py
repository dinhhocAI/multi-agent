"""Chat service layer: semantic cache in front of the orchestrator plus clause events for TTS."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field

from mas_fnb.orchestrator.agent_orchestrator import AgentOrchestrator
from mas_fnb.serving.clause_streamer import ClauseStreamBuffer
from mas_fnb.serving.semantic_cache import SemanticCache

logger = logging.getLogger(__name__)

Event = dict[str, str]
CACHEABLE_ROUTES = frozenset({"faq"})  # order/consultant answers depend on cart and conversation state


@dataclass
class TurnTrace:
    """What one streamed turn looked like, used to decide whether its answer may be cached."""

    route: str = ""
    parts: list[str] = field(default_factory=list)
    failed: bool = False

    def observe(self, event: Event) -> None:
        {
            "route": lambda data: setattr(self, "route", data),
            "message": self.parts.append,
            "error": lambda _: setattr(self, "failed", True),
            "tool_error": lambda _: setattr(self, "failed", True),
        }.get(event["event"], lambda _: None)(event["data"])

    @property
    def answer(self) -> str:
        return "".join(self.parts).strip()

    @property
    def cacheable(self) -> bool:
        return self.route in CACHEABLE_ROUTES and not self.failed and bool(self.answer)


def clause_events(clauses: list[str]) -> list[Event]:
    return [{"event": "clause", "data": clause} for clause in clauses]


class CachedChatService:
    """Streams a chat turn: instant answer on a semantic cache hit, otherwise the full agent pipeline."""

    def __init__(self, orchestrator: AgentOrchestrator, cache: SemanticCache) -> None:
        self.orchestrator = orchestrator
        self.cache = cache

    async def stream(self, query: str, session_id: str) -> AsyncGenerator[Event, None]:
        hit = await asyncio.to_thread(self.cache.get, query)
        stream = self._replay(hit.response, query, session_id) if hit.hit else self._generate(query, session_id)
        async for event in stream:
            yield event

    async def _replay(self, answer: str, query: str, session_id: str) -> AsyncGenerator[Event, None]:
        logger.info("EVENT cache_hit session_id=%s", session_id)
        session = self.orchestrator.sessions.get_session(session_id)
        session.add_message("user", query)
        session.add_message("assistant", answer)
        self.orchestrator.sessions.save(session)
        buffer = ClauseStreamBuffer()
        yield {"event": "route", "data": "faq (cache)"}
        yield {"event": "message", "data": answer}
        for event in clause_events(buffer.feed(answer) + buffer.flush()):
            yield event
        yield {"event": "done", "data": "[DONE]"}

    async def _generate(self, query: str, session_id: str) -> AsyncGenerator[Event, None]:
        trace, buffer = TurnTrace(), ClauseStreamBuffer()
        async for event in self.orchestrator.stream(query, session_id):
            trace.observe(event)
            finished = event["event"] == "done"
            for clause in clause_events(buffer.flush() if finished else []):
                yield clause
            if finished and trace.cacheable:
                await asyncio.to_thread(self.cache.set, query, trace.answer)
            yield event
            for clause in clause_events(buffer.feed(event["data"]) if event["event"] == "message" else []):
                yield clause

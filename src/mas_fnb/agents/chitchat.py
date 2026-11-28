"""Lightweight Chitchat Subagent handling greetings, identity questions, thanks, and off-topic turns."""

import logging
from typing import AsyncGenerator

from mas_fnb.agents.base import BaseSubAgent
from mas_fnb.agents.prompts import CHITCHAT_SYSTEM_PROMPT
from mas_fnb.memory.session_store import SessionState
from mas_fnb.orchestrator.request_queue import RequestQueue

logger = logging.getLogger(__name__)


class ChitchatAgent(BaseSubAgent):
    """Handles greetings, assistant identity questions, compliments, and off-topic chat naturally via LLM."""

    def __init__(self, request_queue: RequestQueue | None = None) -> None:
        super().__init__(
            name="ChitchatAgent",
            system_prompt=CHITCHAT_SYSTEM_PROMPT,
            request_queue=request_queue,
        )

    async def execute(
        self,
        query: str,
        session: SessionState,
        context: str = "",
    ) -> AsyncGenerator[str, None]:
        logger.debug("ChitchatAgent.execute query=%r", query)
        async for token in self.generate_llm_stream(query, context):
            yield token

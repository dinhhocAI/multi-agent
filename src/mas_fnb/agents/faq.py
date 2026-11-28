import asyncio
import logging
from typing import AsyncGenerator
from mas_fnb.agents.base import BaseSubAgent
from mas_fnb.orchestrator.request_queue import RequestQueue
from mas_fnb.memory.session_store import SessionState
from mas_fnb.agents.prompts import FAQ_SYSTEM_PROMPT
from mas_fnb.retrieval.hybrid_retriever import HybridRetriever

logger = logging.getLogger(__name__)


class FAQAgent(BaseSubAgent):
    """
    FAQ Subagent: Resolves general store inquiries (Wi-Fi, hours, amenities, store policy)
    via strict grounded context.
    """

    def __init__(
        self,
        retriever: HybridRetriever | None = None,
        request_queue: RequestQueue | None = None,
    ):
        super().__init__(
            name="FAQAgent",
            system_prompt=FAQ_SYSTEM_PROMPT,
            request_queue=request_queue,
        )
        self.retriever = retriever or HybridRetriever.from_default_paths()

    async def execute(
        self,
        query: str,
        session: SessionState,
        context: str = "",
    ) -> AsyncGenerator[str, None]:
        logger.debug("FAQAgent.execute start query=%r", query)
        await self.emit_event("tool_start", "hybrid_retriever")
        retrieved_context = await asyncio.to_thread(self.retriever.context_for, query)
        await self.emit_event("tool_end", "hybrid_retriever")
        logger.info("FAQAgent retrieved context length=%d chars", len(retrieved_context))
        grounded_context = "\n\n".join(part for part in (context, retrieved_context) if part)
        token_count = 0
        async for token in self.generate_llm_stream(query, grounded_context):
            token_count += 1
            yield token
        logger.debug("FAQAgent stream finished token_chunks=%d", token_count)

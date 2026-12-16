import logging
from typing import AsyncGenerator

from pydantic import ValidationError

logger = logging.getLogger(__name__)

from mas_fnb.config import MENU_CSV
from mas_fnb.agents.order.schema import (
    OrderNormalizer,
    OrderRequest,
    RawOrderRequest,
)
from mas_fnb.agents.order.service import OrderResult, OrderService, OrderValidationError
from mas_fnb.agents.base import BaseSubAgent
from mas_fnb.orchestrator.request_queue import RequestQueue
from mas_fnb.orchestrator.turn_logger import current_turn_intents
from mas_fnb.memory.session_store import SessionState
from mas_fnb.agents.prompts import ORDER_EXTRACTION_SYSTEM_PROMPT, ORDER_SYSTEM_PROMPT
from mas_fnb.retrieval.menu_repository import MenuRepository


class OrderExtractionError(ValueError):
    """Raised when the LLM response cannot become an order request."""

class OrderAgent(BaseSubAgent):
    """
    Order Subagent: Handles customer orders, cart modifications, and billing summary
    using live LLM generation. No hardcoded regex or keyword tables.
    """

    def __init__(
        self,
        menu: MenuRepository | None = None,
        request_queue: RequestQueue | None = None,
        consultant=None,
    ):
        super().__init__(
            name="OrderAgent",
            system_prompt=ORDER_SYSTEM_PROMPT,
            request_queue=request_queue,
        )
        menu_path = MENU_CSV
        self.menu = menu or MenuRepository(menu_path)
        self.order_service = OrderService(self.menu)
        self.order_normalizer = OrderNormalizer()
        self.consultant = consultant

    async def extract_order_request(
        self,
        query: str,
        session: SessionState | None = None,
        context: str = "",
    ) -> OrderRequest:
        """Extract natural language into a validated domain order request."""
        await self.emit_event("tool_start", "menu_repository")
        catalog = "\n".join(sorted({item.item_name for item in self.menu.all_items()}))
        await self.emit_event("tool_end", "menu_repository")

        cart_info = session.cart.format_summary(lang="vi") if session else "Giỏ hàng trống"
        context_parts = [
            f"MENU CATALOG:\n{catalog}",
            f"CURRENT CART:\n{cart_info}",
        ]
        if context:
            context_parts.append(f"CONVERSATION HISTORY:\n{context}")

        full_context = "\n\n".join(context_parts)

        logger.debug("OrderAgent.extract_order_request query=%r cart=%r", query, cart_info)
        raw_response = (
            await self.generate_llm_text(
                query=query,
                context=full_context,
                system_prompt=ORDER_EXTRACTION_SYSTEM_PROMPT,
                temperature=0.0,
            )
        ).strip()
        raw_response = self._strip_markdown_json_fence(raw_response)
        logger.debug("OrderAgent.raw_llm_response text=%r", raw_response)

        try:
            raw_request = RawOrderRequest.model_validate_json(raw_response)
            normalized = self.order_normalizer.normalize(raw_request)
            logger.info(
                "OrderAgent.normalized_request action=%s items=%s",
                normalized.action,
                [(it.item_name, it.size, it.quantity, it.option) for it in normalized.items],
            )
            return normalized
        except (ValidationError, ValueError) as error:
            logger.error("Failed to parse order JSON. Raw: %r, Error: %s", raw_response, error)
            raise OrderExtractionError(f"Could not parse order: {error}") from error

    @staticmethod
    def _strip_markdown_json_fence(response: str) -> str:
        """Extract JSON block safely even with markdown fences or surrounding chatter."""
        import re
        match = re.search(r"(\{.*\})", response, re.DOTALL)
        return match.group(1).strip() if match else response.strip("` \n\r\t")

    def apply_order_request(
        self,
        request: OrderRequest,
        session: SessionState,
        query: str = "",
        include_follow_up: bool = True,
    ) -> OrderResult:
        """Apply an already extracted order without asking the LLM to do math."""
        return self.order_service.apply(
            request,
            session,
            query=query,
            include_follow_up=include_follow_up,
        )

    async def execute(
        self,
        query: str,
        session: SessionState,
        context: str = "",
    ) -> AsyncGenerator[str, None]:
        try:
            request = await self.extract_order_request(query, session=session, context=context)
            has_consult = bool(request.needs_consultation or request.consultation_question)
            consult_query = request.consultation_question or query
            turn_intents = current_turn_intents.get()
            peer_consultant = "consultant" in turn_intents
            has_trailing_agents = bool(turn_intents and turn_intents[-1] != "order")
            runs_internal_consultant = has_consult and not peer_consultant

            def _resolve_consultant():
                if self.consultant is not None:
                    return self.consultant
                from mas_fnb.agents.consultant import ConsultantAgent
                return ConsultantAgent(request_queue=self.request_queue)

            if runs_internal_consultant and not request.items and not request.payment_method:
                consultant = _resolve_consultant()
                logger.info("OrderAgent handing off budget/consultation query=%r to ConsultantAgent", consult_query)
                async for token in consultant.execute(consult_query, session, context):
                    yield token
                return

            await self.emit_event("tool_start", "order_service")
            result = self.apply_order_request(
                request,
                session,
                query=query,
                include_follow_up=not runs_internal_consultant and not has_trailing_agents,
            )
            await self.emit_event("tool_end", "order_service")
            logger.info("OrderAgent.execute success message=%r total=%d", result.message, result.total_vnd)
            yield result.message

            if runs_internal_consultant:
                consultant = _resolve_consultant()
                logger.info("OrderAgent appending ConsultantAgent answer for compound query=%r", consult_query)
                yield "\n\n"
                async for token in consultant.execute(consult_query, session, context):
                    yield token
        except OrderValidationError as error:
            logger.warning("Order validation warning: %s", error)
            yield str(error)
        except Exception as error:
            logger.warning("Order execution error: %s", error)
            yield "Dạ mình chưa nắm rõ yêu cầu món của bạn. Bạn vui lòng nói rõ tên món và size (nhỏ/vừa/lớn) để mình lên đơn nhé ạ!"

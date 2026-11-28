from __future__ import annotations

import asyncio
import json
import logging
import os
from collections.abc import Callable, Sequence
from urllib import request as urllib_request

from mas_fnb.memory.session_store import SessionSummarizer
from mas_fnb.orchestrator.request_queue import RequestQueue
from mas_fnb.agents.base import ENV_CONFIG

logger = logging.getLogger(__name__)


class GeminiSessionSummarizer(SessionSummarizer):
    """Summarizes older session messages through Gemini."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        requester: Callable[[urllib_request.Request], bytes] | None = None,
        request_queue: RequestQueue | None = None,
    ) -> None:
        self.api_key = api_key or os.getenv(
            "GEMINI_API_KEY",
            ENV_CONFIG.get("GEMINI_API_KEY", ""),
        )
        self.model = model or os.getenv(
            "GEMINI_MODEL",
            "models/gemini-3.1-flash-lite",
        )
        self._requester = requester or self._request
        self.request_queue = request_queue

    async def summarize(
        self,
        previous_summary: str,
        old_messages: Sequence[dict[str, str]],
    ) -> str:
        if not old_messages:
            return previous_summary

        prompt = self._build_prompt(previous_summary, old_messages)
        payload = {
            "contents": [
                {
                    "role": "user",
                    "parts": [{"text": prompt}],
                }
            ],
            "generationConfig": {
                "temperature": 0.1,
                "maxOutputTokens": 180,
            },
        }

        try:
            request = urllib_request.Request(
                self._api_url(),
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            async def request_summary() -> bytes:
                return await asyncio.to_thread(self._requester, request)

            raw_response = (
                await self.request_queue.run(request_summary)
                if self.request_queue
                else await request_summary()
            )
            response = json.loads(raw_response.decode("utf-8"))
            return self._extract_summary(response) or previous_summary
        except (OSError, KeyError, TypeError, ValueError) as exc:
            logger.warning("Session summarization failed: %s", exc)
            return previous_summary

    def _api_url(self) -> str:
        return (
            f"https://generativelanguage.googleapis.com/v1beta/"
            f"{self.model}:generateContent?key={self.api_key}"
        )

    @staticmethod
    def _build_prompt(
        previous_summary: str,
        old_messages: Sequence[dict[str, str]],
    ) -> str:
        messages = "\n".join(
            f"{message['role']}: {message['content']}"
            for message in old_messages
        )
        previous = previous_summary or "(none)"
        return (
            "Summarize the older customer-service conversation compactly. "
            "Keep orders, quantities, sizes, preferences, unresolved questions, "
            "and important facts. Do not invent facts. Return only the summary.\n\n"
            f"Previous summary: {previous}\n\n"
            f"Older messages:\n{messages}"
        )

    @staticmethod
    def _extract_summary(response: dict) -> str:
        candidates = response.get("candidates", [])
        first_candidate = candidates[0]
        parts = first_candidate["content"]["parts"]
        return str(parts[0]["text"]).strip()

    @staticmethod
    def _request(request: urllib_request.Request) -> bytes:
        with urllib_request.urlopen(request, timeout=20) as response:
            return response.read()

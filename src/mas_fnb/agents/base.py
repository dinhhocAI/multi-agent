import asyncio
import json
import logging
import os
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from typing import AsyncGenerator
from urllib import request as urllib_request
from mas_fnb.memory.session_store import SessionState
from mas_fnb.orchestrator.request_queue import RequestQueue

logger = logging.getLogger(__name__)

FALLBACK_MODELS = (
    "models/gemini-3.5-flash-lite",
    "models/gemini-flash-lite-latest",
    "models/gemini-3.5-flash",
    "models/gemini-3.6-flash",
    "models/gemini-3-flash-preview",
)


def load_env_credentials() -> dict:
    """Load API credentials from .env using EAFP (try-except, no if-else branching)."""
    env_vars = {}
    try:
        with open(".env", "r", encoding="utf-8") as f:
            for line in f:
                try:
                    k, v = line.strip().split("=", 1)
                    env_vars[k.strip()] = v.strip()
                except ValueError:
                    continue
    except OSError:
        pass
    return env_vars


ENV_CONFIG = load_env_credentials()


class BaseSubAgent(ABC):
    """
    Abstract Base Class for all specialized subagents (Order, Consultant, FAQ).
    Calls live LLM Generator API directly, eliminating hardcoded rules and regex.
    """

    def __init__(
        self,
        name: str,
        system_prompt: str,
        request_queue: RequestQueue | None = None,
    ):
        self.name: str = name
        self.system_prompt: str = system_prompt
        self.request_queue = request_queue
        self.api_key: str = os.getenv("GEMINI_API_KEY", ENV_CONFIG.get("GEMINI_API_KEY", ""))
        raw_keys = os.getenv("GEMINI_API_KEYS", ENV_CONFIG.get("GEMINI_API_KEYS", ""))
        parsed_keys = [k.strip() for k in raw_keys.split(",") if k.strip()] if raw_keys else []
        self.api_keys: list[str] = list(dict.fromkeys([*(k for k in (self.api_key,) if k), *parsed_keys]))
        self.model: str = os.getenv("GEMINI_MODEL", ENV_CONFIG.get("GEMINI_MODEL", "models/gemini-3.5-flash-lite"))
        raw_fallbacks = os.getenv("GEMINI_FALLBACK_MODELS", ENV_CONFIG.get("GEMINI_FALLBACK_MODELS", ""))
        parsed_fallbacks = tuple(dict.fromkeys(m.strip() for m in raw_fallbacks.split(",") if m.strip()))
        self.fallback_models: tuple[str, ...] = parsed_fallbacks or FALLBACK_MODELS
        self.api_url: str = f"https://generativelanguage.googleapis.com/v1beta/{self.model}:generateContent?key={self.api_key}"
        self._event_sink: Callable[[dict[str, str]], Awaitable[None]] = self._noop_sink

    @staticmethod
    async def _noop_sink(event: dict[str, str]) -> None:
        pass

    def set_event_sink(self, sink: Callable[[dict[str, str]], Awaitable[None]]) -> None:
        self._event_sink = sink

    async def emit_event(self, event: str, data: str) -> None:
        logger.info("EVENT %s agent=%s data=%s", event, self.name, data)
        await self._event_sink({"event": event, "data": data})

    @abstractmethod
    async def execute(
        self,
        query: str,
        session: SessionState,
        context: str = "",
    ) -> AsyncGenerator[str, None]:
        """Mandatory execution interface for all subagents yielding token-level SSE stream."""
        pass

    async def _call_gemini(self, payload: dict, timeout: float = 15.0) -> dict:
        from urllib.error import HTTPError

        models_to_try = list(dict.fromkeys([self.model, *getattr(self, "fallback_models", FALLBACK_MODELS)]))
        keys_to_try = list(dict.fromkeys([*(getattr(self, "api_keys", []) or []), self.api_key]))
        keys_to_try = [k for k in keys_to_try if k] or [""]
        per_attempt_timeout = min(timeout, 15.0)

        def _post(url: str, body: dict) -> urllib_request.Request:
            return urllib_request.Request(
                url,
                data=json.dumps(body).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )

        async def request_generation() -> dict:
            last_exc = None
            for model_name in models_to_try:
                for key in keys_to_try:
                    url = f"https://generativelanguage.googleapis.com/v1beta/{model_name}:generateContent?key={key}"
                    attempt_payload = payload
                    for strip_thinking in (False, True):
                        if strip_thinking:
                            gen_cfg = attempt_payload.get("generationConfig", {})
                            if "thinkingConfig" not in gen_cfg:
                                break
                            attempt_payload = {
                                **attempt_payload,
                                "generationConfig": {k: v for k, v in gen_cfg.items() if k != "thinkingConfig"},
                            }
                        try:
                            logger.debug("llm.request agent=%s model=%s", self.name, model_name)
                            req = _post(url, attempt_payload)
                            response = await asyncio.to_thread(
                                urllib_request.urlopen,
                                req,
                                timeout=per_attempt_timeout,
                            )
                            return json.loads(response.read().decode("utf-8"))
                        except HTTPError as exc:
                            if exc.code == 400 and not strip_thinking and "thinkingConfig" in attempt_payload.get("generationConfig", {}):
                                logger.debug("Model %s rejected thinkingConfig; retrying without it", model_name)
                                last_exc = exc
                                continue
                            logger.warning("LLM call failed for %s (%s); trying next key/fallback...", model_name, exc)
                            last_exc = exc
                            break
                        except Exception as exc:
                            logger.warning("LLM call failed for %s (%s); trying next key/fallback...", model_name, exc)
                            last_exc = exc
                            break
                    # Only rotate keys on 429 rate-limit; non-429 model errors skip to next model
                    if not (isinstance(last_exc, HTTPError) and last_exc.code == 429):
                        break
            if last_exc:
                raise last_exc
            raise RuntimeError("No LLM candidate succeeded")

        if self.request_queue:
            return await self.request_queue.run(request_generation)
        return await request_generation()

    @staticmethod
    def _extract_response_text(data: dict) -> str:
        """Join all non-thought response parts and warn if truncated by token limit."""
        candidate = data["candidates"][0]
        finish_reason = candidate.get("finishReason", "")
        if finish_reason and finish_reason != "STOP":
            logger.warning("LLM response finished with non-STOP reason: %s", finish_reason)
        parts = candidate.get("content", {}).get("parts", [])
        text_parts = [p.get("text", "") for p in parts if not p.get("thought") and p.get("text")]
        if text_parts:
            return "".join(text_parts)
        return parts[0].get("text", "") if parts else ""

    async def generate_llm_text(
        self,
        query: str,
        context: str = "",
        system_prompt: str = "",
        temperature: float = 0.0,
    ) -> str:
        """Direct non-streaming LLM call for machine-to-machine extraction (no word-level delay)."""
        if type(self).generate_llm_stream != BaseSubAgent.generate_llm_stream:
            chunks = [chunk async for chunk in self.generate_llm_stream(query, context, system_prompt)]
            return "".join(chunks)

        try:
            logger.debug("llm.prepare_text agent=%s query=%r context_chars=%d", self.name, query, len(context))
            prompt_template = system_prompt or self.system_prompt
            formatted_prompt = prompt_template.format(context=context)
        except KeyError:
            formatted_prompt = self.system_prompt

        payload = {
            "contents": [
                {
                    "role": "user",
                    "parts": [{"text": f"SYSTEM PROMPT:\n{formatted_prompt}\n\nUSER MESSAGE:\n{query}"}],
                }
            ],
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": 2048,
                "thinkingConfig": {"thinkingBudget": 0},
            },
        }

        try:
            await self.emit_event("tool_start", "gemini.generate_content")
            data = await self._call_gemini(payload, timeout=20.0)
            answer_text = self._extract_response_text(data)
            await self.emit_event("tool_end", "gemini.generate_content")
            logger.debug("llm.response agent=%s chars=%d", self.name, len(answer_text))
            return answer_text
        except Exception as exc:
            await self.emit_event("tool_error", "gemini.generate_content")
            logger.error("LLM API text generation error in %s: %s", self.name, exc)
            raise

    async def generate_llm_stream(
        self,
        query: str,
        context: str = "",
        system_prompt: str = "",
    ) -> AsyncGenerator[str, None]:
        """
        Executes genuine LLM inference with EAFP exception handling.
        """
        try:
            logger.debug("llm.prepare agent=%s query=%r context_chars=%d", self.name, query, len(context))
            prompt_template = system_prompt or self.system_prompt
            formatted_prompt = prompt_template.format(context=context)
        except KeyError:
            formatted_prompt = self.system_prompt

        payload = {
            "contents": [
                {
                    "role": "user",
                    "parts": [{"text": f"SYSTEM PROMPT:\n{formatted_prompt}\n\nUSER MESSAGE:\n{query}"}],
                }
            ],
            "generationConfig": {
                "temperature": 0.7,
                "maxOutputTokens": 4096,
                "thinkingConfig": {"thinkingBudget": 0},
            },
        }

        try:
            await self.emit_event("tool_start", "gemini.generate_content")
            data = await self._call_gemini(payload, timeout=25.0)
            answer_text = self._extract_response_text(data)
            await self.emit_event("tool_end", "gemini.generate_content")
            logger.debug("llm.response agent=%s chars=%d", self.name, len(answer_text))

            for token in answer_text.split(" "):
                yield token + " "
                await asyncio.sleep(0.002)

        except Exception as exc:
            await self.emit_event("tool_error", "gemini.generate_content")
            logger.error(f"LLM API generation error in {self.name}: {exc}")
            yield "Dạ Highlands Coffee đã nhận được yêu cầu của bạn! Nhân viên quán sẽ hỗ trợ bạn ngay nhé ạ!"

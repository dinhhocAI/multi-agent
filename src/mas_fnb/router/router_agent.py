import json
import logging
import os
from typing import Literal
from pydantic import BaseModel, ValidationError

logger = logging.getLogger(__name__)

# ==========================================
# 1. Output Schema Validation with Pydantic
# ==========================================
class Segment(BaseModel):
    intent: Literal["order", "consultant", "faq", "ignore"]
    text: str


class RouterResponse(BaseModel):
    actions: list[Literal["order", "consultant", "faq", "ignore"]] = []
    segments: list[Segment] = []


from mas_fnb.agents.prompts import ROUTER_COMPACT_SYSTEM_PROMPT
from mas_fnb.config import ROUTER_MODEL_PATH

INVALID_SEGMENT_STRINGS = frozenset({"", "...", "..", "."})
ALLOWED_INTENTS = frozenset({"order", "consultant", "faq", "ignore"})

INTENT_SYNONYMS = {
    "order": "order",
    "consultant": "consultant",
    "faq": "faq",
    "ignore": "ignore",
    "checkout": "order",
    "bill": "order",
    "cart": "order",
}


def resolve_intent(raw_intent: str, fallback_action: str = "ignore") -> str:
    cleaned = str(raw_intent).strip().casefold()
    safe_fallback = INTENT_SYNONYMS.get(fallback_action, "faq")
    return INTENT_SYNONYMS.get(cleaned, safe_fallback)


class FallbackLlama:
    def create_chat_completion(self, *args, **kwargs) -> dict:
        return {"choices": [{"message": {"content": '{"action": "ignore"}'}}]}


class RouterAgent:
    def __init__(self, model_path: str = ROUTER_MODEL_PATH):
        self._setup_cuda_path()
        self._cache: dict[str, dict] = {}
        self._cache_capacity = 128
        self.model = self._init_llama_model(model_path)

    @staticmethod
    def _setup_cuda_path() -> None:
        cuda_path = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.1\bin"
        has_cuda = os.path.exists(cuda_path)
        has_cuda and os.environ.update({"PATH": cuda_path + os.pathsep + os.environ.get("PATH", "")})
        has_cuda and hasattr(os, "add_dll_directory") and os.add_dll_directory(cuda_path)

    @staticmethod
    def _init_llama_model(model_path: str):
        try:
            from llama_cpp import Llama
            if os.path.exists(model_path):
                logger.info("Loading Router Model (GGUF) from %s...", model_path)
                return Llama(
                    model_path=model_path,
                    n_gpu_layers=-1,
                    n_ctx=4096,
                    n_batch=512,
                    flash_attn=True,
                    n_threads=4,
                    verbose=False,
                )
        except ImportError:
            logger.warning("llama-cpp-python is unavailable; using fallback router")
        return FallbackLlama()

    @staticmethod
    def _normalize(response: RouterResponse, query: str = "") -> dict:
        def _clean_text(text: str) -> str:
            cleaned = text.strip()
            fallback_needed = not cleaned or cleaned in INVALID_SEGMENT_STRINGS
            return query.strip() * fallback_needed + cleaned * (not fallback_needed)

        valid_segments: list[Segment] = [
            Segment(intent=seg.intent, text=_clean_text(seg.text))
            for seg in response.segments
            if _clean_text(seg.text)
        ]

        if valid_segments:
            actions_from_segments = list(dict.fromkeys(
                seg.intent for seg in valid_segments if seg.intent != "ignore"
            ))
            non_ignore = [seg for seg in valid_segments if seg.intent != "ignore"]
            if query.strip() and len(actions_from_segments) <= 1 and len(non_ignore) <= 1:
                if len(valid_segments) == 1:
                    valid_segments = [Segment(intent=valid_segments[0].intent, text=query.strip())]
                elif len(non_ignore) == 1:
                    valid_segments = [Segment(intent=non_ignore[0].intent, text=query.strip())]
            elif query.strip() and len(valid_segments) >= 2:
                valid_segments = RouterAgent._recover_dropped_spans(query.strip(), valid_segments)
            return {
                "actions": actions_from_segments or ["ignore"],
                "segments": [seg.model_dump() for seg in valid_segments],
            }

        business_actions = [a for a in response.actions if a != "ignore"]
        return {
            "actions": business_actions or ["ignore"],
            "segments": [],
        }

    @staticmethod
    def _recover_dropped_spans(query: str, segments: list[Segment]) -> list[Segment]:
        """Absorb dropped clauses back into adjacent segments when multi-intent splitting drops words."""
        trivial_connectors = frozenset({
            "va", "và", "voi", "với", "ma", "mà", "roi", "rồi", "nhung", "nhưng",
            "a", "à", "oi", "ơi", "nhe", "nhé", "nha", "and", "or", "with", "plus", "also", "then",
        })

        def _is_meaningful_gap(gap: str) -> bool:
            stripped = gap.strip(" \t\r\n,.;:?!-/()\"'")
            if not stripped:
                return False
            words = stripped.split()
            if len(words) == 1 and words[0].casefold() in trivial_connectors:
                return False
            return True

        q_cf = query.casefold()
        spans: list[list[int]] = []
        cursor = 0
        for seg in segments:
            candidate = seg.text.strip().casefold()
            idx = q_cf.find(candidate, cursor) if candidate else -1
            used_len = len(candidate)
            if idx == -1:
                stripped_cand = seg.text.strip(" \t\r\n,.;:?!").casefold()
                idx = q_cf.find(stripped_cand, cursor) if stripped_cand else -1
                used_len = len(stripped_cand)
            if idx == -1:
                return segments
            spans.append([idx, idx + used_len])
            cursor = idx + used_len

        if _is_meaningful_gap(query[: spans[0][0]]):
            spans[0][0] = 0
        for i in range(len(spans) - 1):
            gap = query[spans[i][1] : spans[i + 1][0]]
            if _is_meaningful_gap(gap):
                spans[i][1] = spans[i + 1][0]
        if _is_meaningful_gap(query[spans[-1][1] :]):
            spans[-1][1] = len(query)

        recovered: list[Segment] = []
        for seg, (start, end) in zip(segments, spans):
            chunk = query[start:end].strip(" ,;")
            recovered.append(Segment(intent=seg.intent, text=chunk or seg.text))
        return recovered

    def classify(self, query: str, history: list[dict[str, str]] | None = None) -> dict:
        has_history = bool(history)
        cache_key = query.strip().casefold()
        if not has_history and cache_key in self._cache:
            logger.debug("RouterAgent cache hit for %r -> %s", query, self._cache[cache_key])
            return self._cache[cache_key].copy()

        messages = [{"role": "system", "content": ROUTER_COMPACT_SYSTEM_PROMPT}]
        history_msgs = (history or [])[-6:]
        for msg in history_msgs:
            content = str(msg.get("content", "")).strip()
            is_long_assistant = (msg.get("role") == "assistant" and len(content) > 180)
            formatted_content = (content[:180] + "...") * is_long_assistant + content * (not is_long_assistant)
            formatted_content and messages.append({"role": msg.get("role", "user"), "content": formatted_content})
        messages.append({"role": "user", "content": query})

        logger.debug("RouterAgent calling GGUF model with %d messages", len(messages))
        response = self.model.create_chat_completion(
            messages=messages,
            max_tokens=256,
            temperature=0.0,
            response_format={"type": "json_object"},
        )
        response_text = response["choices"][0]["message"]["content"].strip()
        logger.debug("RouterAgent raw GGUF response text: %r", response_text)

        is_fallback = False
        try:
            data = json.loads(response_text)
            raw_actions = data.get("actions") or ([data["action"]] if "action" in data else [])
            raw_segments = data.get("segments", [])
            if not raw_actions and not raw_segments:
                from mas_fnb.retrieval.menu_repository import normalize_text

                short_order_replies = {
                    "qr", "vietqr", "ma qr", "ck", "momo", "chuyen khoan",
                    "tien mat", "quet the", "the", "s", "m", "l", "nho", "vua", "lon",
                }
                if normalize_text(query) in short_order_replies:
                    raw_actions = ["order"]
                    raw_segments = [{"intent": "order", "text": query.strip()}]
            primary_action = resolve_intent(raw_actions[0], "ignore") if raw_actions else "ignore"
            actions = list(dict.fromkeys(resolve_intent(a, primary_action) for a in raw_actions))

            def _parse_segment(idx: int, item: object) -> dict[str, str]:
                default_intent = actions[idx] if idx < len(actions) else primary_action
                dispatch = {
                    str: lambda s: {"intent": default_intent, "text": str(s)},
                    dict: lambda d: {"intent": resolve_intent(d.get("intent", ""), default_intent), "text": str(d.get("text", ""))},
                }
                parser = dispatch.get(type(item), lambda _: {"intent": default_intent, "text": ""})
                return parser(item)

            normalized_segments = [_parse_segment(i, seg) for i, seg in enumerate(raw_segments)]
            validated = RouterResponse(actions=actions, segments=normalized_segments)
            result = self._normalize(validated, query=query)
        except (json.JSONDecodeError, ValidationError) as err:
            is_fallback = True
            logger.warning("Router parse fallback for query %r: %s", query, err)
            raw_lower = response_text.casefold()
            detected = next((a for a in ("order", "consultant", "faq") if a in raw_lower), "ignore")
            fallback = RouterResponse(actions=[detected], segments=[Segment(intent=detected, text=query)])
            result = self._normalize(fallback, query=query)

        logger.info("RouterAgent classified query %r -> actions=%s segments=%s", query, result.get("actions"), result.get("segments"))

        should_cache = not has_history and not is_fallback
        if should_cache:
            (len(self._cache) >= self._cache_capacity) and self._cache.pop(next(iter(self._cache)))
            self._cache[cache_key] = result
        return result.copy()

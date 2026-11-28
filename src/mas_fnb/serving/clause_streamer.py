"""Clause-level streaming buffer for Text-to-Speech (Module B2.2).

Groups the LLM token stream into speakable clauses (split on ``. , ? ! ; newline``)
so a TTS engine can start speaking while the model is still generating.
"""

from __future__ import annotations

from dataclasses import dataclass

CLAUSE_DELIMITERS = frozenset(".,?!;\n")


class StreamChunk(str):
    """String subclass representing an emitted clause, backwards-compatible with .clause and .token."""

    def __new__(cls, content: str = "", clause: str = "", token: str = "", is_final: bool = False) -> StreamChunk:
        val = clause or content
        instance = super().__new__(cls, val)
        object.__setattr__(instance, "_clause", val)
        object.__setattr__(instance, "_token", token)
        object.__setattr__(instance, "_is_final", is_final)
        return instance

    @property
    def clause(self) -> str:
        return getattr(self, "_clause", str(self))

    @property
    def token(self) -> str:
        return getattr(self, "_token", str(self))

    @property
    def is_final(self) -> bool:
        return getattr(self, "_is_final", False)


class ClauseStreamBuffer:
    """Accumulates tokens and returns each clause as soon as its closing delimiter arrives."""

    def __init__(self, min_words: int = 2, min_clause_words: int | None = None) -> None:
        self.min_words = min_clause_words if min_clause_words is not None else min_words
        self._pending = ""

    def feed(self, token: str) -> list[StreamChunk]:
        """Add one token; return the clauses it completed (usually zero or one)."""
        clauses, self._pending = self._split(self._pending + token)
        return [StreamChunk(clause=c, token=token) for c in clauses]

    def flush(self) -> list[StreamChunk]:
        """Return whatever is left when the stream ends."""
        rest, self._pending = self._pending.strip(), ""
        return [StreamChunk(clause=rest, is_final=True)] if rest else []

    def _split(self, text: str) -> tuple[list[str], str]:
        cuts = [i + 1 for i, char in enumerate(text) if char in CLAUSE_DELIMITERS and not self._is_decimal(text, i)]
        clauses: list[str] = []
        start = 0
        for cut in cuts:
            candidate = text[start:cut].strip()
            if len(candidate.split()) >= self.min_words:
                clauses.append(candidate)
                start = cut
        return clauses, text[start:]

    @staticmethod
    def _is_decimal(text: str, index: int) -> bool:
        """A delimiter between digits (29.000) or right after a digit at the buffer end may be a number."""
        after = text[index + 1 : index + 2]
        return text[index - 1 : index].isdigit() and (after.isdigit() or not after)

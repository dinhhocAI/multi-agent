"""Unit tests for SessionStore and GeminiSessionSummarizer."""

import asyncio
import json
import os
import tempfile
import unittest
from unittest.mock import patch

from mas_fnb.memory.session_store import SessionStore
from mas_fnb.memory.session_summarizer import GeminiSessionSummarizer


class FakeSummarizer:
    def __init__(self):
        self.calls = []

    async def summarize(self, previous_summary, old_messages):
        self.calls.append((previous_summary, old_messages))
        return "Customer previously discussed coffee orders."


class SessionStoreTests(unittest.TestCase):
    def setUp(self):
        self._temp_dir = tempfile.TemporaryDirectory()
        self._patcher = patch.dict(os.environ, {"SESSION_STORAGE_DIR": self._temp_dir.name})
        self._patcher.start()

    def tearDown(self):
        self._patcher.stop()
        self._temp_dir.cleanup()

    def test_reads_context_settings_from_environment(self):
        with patch.dict(
            os.environ,
            {
                "CONTEXT_WINDOW_TOKENS": "8192",
                "SUMMARY_THRESHOLD_RATIO": "0.75",
            },
        ):
            store = SessionStore()

        self.assertEqual(store.context_window_tokens, 8192)
        self.assertEqual(store.summary_threshold_ratio, 0.75)

    def test_summarizes_old_messages_and_keeps_recent_window(self):
        store = SessionStore(context_window_tokens=50)
        summarizer = FakeSummarizer()

        for index in range(21):
            store.add_message("session-1", "user", f"message-{index}")

        summarized = asyncio.run(store.summarize_if_needed("session-1", summarizer))
        session = store.get_session("session-1")

        self.assertTrue(summarized)
        self.assertEqual(len(summarizer.calls), 1)
        self.assertEqual(len(summarizer.calls[0][1]), 11)
        self.assertEqual(session.summary, "Customer previously discussed coffee orders.")
        self.assertEqual(len(session.history), 10)
        self.assertEqual(session.history[0]["content"], "message-11")

    def test_does_not_summarize_short_history(self):
        store = SessionStore(context_window_tokens=50)
        summarizer = FakeSummarizer()
        store.add_message("session-1", "user", "hello")

        summarized = asyncio.run(store.summarize_if_needed("session-1", summarizer))

        self.assertFalse(summarized)
        self.assertEqual(summarizer.calls, [])

    def test_summary_uses_seventy_percent_of_context_window(self):
        store = SessionStore(context_window_tokens=100)
        summarizer = FakeSummarizer()
        for index in range(11):
            store.add_message("session-1", "user", f"message-{index}-" + "x" * 100)

        summarized = asyncio.run(store.summarize_if_needed("session-1", summarizer))
        self.assertTrue(summarized)

    def test_cleanup_expired_removes_only_inactive_sessions(self):
        store = SessionStore(ttl_seconds=1800)
        expired = store.get_session("expired")
        active = store.get_session("active")
        expired.last_active -= 1801

        removed = store.cleanup_expired()

        self.assertEqual(removed, 1)
        self.assertEqual(store.session_count(), 1)
        self.assertEqual(store.get_session("active").session_id, active.session_id)

    def test_session_persists_across_store_instances(self):
        store_a = SessionStore()
        session_a = store_a.get_session("persist-test")
        session_a.add_message("user", "cho 1 tra dao")
        session_a.cart.add_item("Trà Thanh Đào", "Lớn", 65000, 2)
        store_a.save(session_a)

        store_b = SessionStore()
        session_b = store_b.get_session("persist-test")

        self.assertEqual(session_b.cart.get_total(), 130000)
        self.assertEqual(len(session_b.history), 1)
        self.assertEqual(session_b.history[0]["content"], "cho 1 tra dao")


class SessionSummarizerTests(unittest.TestCase):
    def test_summarizes_messages_from_gemini_response(self):
        requests = []

        def requester(request):
            requests.append(request)
            return json.dumps(
                {
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {"text": "Customer ordered coffee."}
                                ]
                            }
                        }
                    ]
                }
            ).encode("utf-8")

        summarizer = GeminiSessionSummarizer(
            api_key="test-key",
            requester=requester,
        )
        result = asyncio.run(
            summarizer.summarize(
                previous_summary="",
                old_messages=[
                    {"role": "user", "content": "I want coffee."},
                    {"role": "assistant", "content": "Sure."},
                ],
            )
        )

        self.assertEqual(result, "Customer ordered coffee.")
        self.assertEqual(len(requests), 1)
        self.assertIn("I want coffee.", requests[0].data.decode("utf-8"))

    def test_returns_previous_summary_when_gemini_fails(self):
        def requester(request):
            raise OSError("network unavailable")

        summarizer = GeminiSessionSummarizer(
            api_key="test-key",
            requester=requester,
        )
        result = asyncio.run(
            summarizer.summarize(
                previous_summary="Existing summary.",
                old_messages=[],
            )
        )
        self.assertEqual(result, "Existing summary.")


if __name__ == "__main__":
    unittest.main()


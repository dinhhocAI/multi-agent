"""Unit tests for RouterAgent intent classification and normalization."""

import unittest
from unittest.mock import patch

from mas_fnb.router.router_agent import RouterAgent

MULTI = (
    '{"actions":["faq","order"],"segments":['
    '{"intent":"ignore","text":"Hello ban iu,"},'
    '{"intent":"faq","text":"wifi password la gi?"},'
    '{"intent":"order","text":"chot 1 Tra Thanh Dao it ngot."}]}'
)


class FakeRouterModel:
    def __init__(self, response: str = '{"actions":["faq"],"segments":[]}'):
        self.response = response
        self.calls = []

    def create_chat_completion(self, **kwargs):
        self.calls.append(kwargs)
        return {"choices": [{"message": {"content": self.response}}]}


class RouterAgentTests(unittest.TestCase):
    def build_router(self, model: FakeRouterModel) -> RouterAgent:
        router = RouterAgent.__new__(RouterAgent)
        router.model = model
        router._cache = {}
        router._cache_capacity = 128
        return router

    def test_model_ignore_intent_is_preserved_for_greeting(self):
        router = self.build_router(FakeRouterModel('{"actions":["ignore"],"segments":[]}'))
        self.assertEqual(router.classify("xin chao")["actions"], ["ignore"])

    def test_legacy_single_action_output_is_still_accepted(self):
        router = self.build_router(FakeRouterModel('{"action":"order"}'))
        self.assertEqual(router.classify("thanh toan")["actions"], ["order"])

    def test_multi_intent_segments_are_parsed_and_ignore_dropped_from_actions(self):
        router = self.build_router(FakeRouterModel(MULTI))
        result = router.classify("Hello ban iu, wifi password la gi? chot 1 Tra Thanh Dao it ngot.")
        self.assertEqual(result["actions"], ["faq", "order"])
        self.assertEqual([s["intent"] for s in result["segments"]], ["ignore", "faq", "order"])

    def test_missing_llama_cpp_uses_safe_fallback(self):
        with patch.dict("sys.modules", {"llama_cpp": None}):
            router = RouterAgent(model_path="models/missing-router.gguf")
        result = router.classify("hello")
        self.assertEqual(result["actions"], ["ignore"])
        self.assertEqual(result["segments"], [])

    def test_invalid_json_falls_back_to_ignore(self):
        router = self.build_router(FakeRouterModel("not json"))
        self.assertEqual(router.classify("hello")["actions"], ["ignore"])

    def test_empty_json_for_short_payment_reply_qr_falls_back_to_order(self):
        router = self.build_router(FakeRouterModel("{}"))
        res = router.classify("QR")
        self.assertEqual(res["actions"], ["order"])
        self.assertEqual(res["segments"], [{"intent": "order", "text": "QR"}])

    def test_classification_uses_json_generation_with_room_for_segments(self):
        model = FakeRouterModel()
        router = self.build_router(model)
        result = router.classify("Wifi pass la gi?")
        self.assertEqual(result["actions"], ["faq"])
        completion = model.calls[0]
        self.assertGreaterEqual(completion["max_tokens"], 128)
        self.assertEqual(completion["response_format"], {"type": "json_object"})

    def test_repeated_query_uses_router_cache(self):
        model = FakeRouterModel()
        router = self.build_router(model)
        first = router.classify("Cho minh mot tra dao")
        second = router.classify("Cho minh mot tra dao")
        self.assertEqual(first, second)
        self.assertEqual(len(model.calls), 1)

    def test_empty_segment_text_falls_back_to_original_query(self):
        model = FakeRouterModel('{"actions":["consultant"],"segments":[{"intent":"consultant","text":"..."}]}')
        router = self.build_router(model)
        result = router.classify("Tập gym xong uống gì?")
        self.assertEqual(result["actions"], ["consultant"])
        self.assertEqual(result["segments"], [{"intent": "consultant", "text": "Tập gym xong uống gì?"}])

    def test_intent_synonyms_and_duplicate_actions_are_normalized(self):
        model = FakeRouterModel(
            '{"actions":["checkout","faq","bill"],"segments":['
            '{"intent":"checkout","text":"tính tiền"},'
            '{"intent":"faq","text":"pass wifi là gì"},'
            '{"intent":"bill","text":"xem hóa đơn"}]}'
        )
        router = self.build_router(model)
        result = router.classify("tính tiền, pass wifi là gì, xem hóa đơn")
        self.assertEqual(result["actions"], ["order", "faq"])
        self.assertEqual([s["intent"] for s in result["segments"]], ["order", "faq", "order"])

    def test_history_is_passed_without_polluting_cache(self):
        model = FakeRouterModel('{"actions":["order"],"segments":[{"intent":"order","text":"size L đi"}]}')
        router = self.build_router(model)
        history = [{"role": "user", "content": "cho tôi trà sen vàng"}, {"role": "assistant", "content": "Bạn chọn size nào?"}]
        res1 = router.classify("size L đi", history=history)
        res2 = router.classify("size L đi", history=history)
        self.assertEqual(res1["actions"], ["order"])
        self.assertEqual(res2["actions"], ["order"])
        self.assertEqual(len(model.calls), 2)
        self.assertGreater(len(model.calls[0]["messages"]), 2)

    def test_single_intent_preserves_verbatim_query_without_model_typo_rewrites(self):
        model = FakeRouterModel(
            '{"actions":["order"],"segments":[{"intent":"order","text":"Lấy thêm 1 nâu đá vừa ít ngọt với 1 Trà Xanh Đào đi, rồi chuyển khoản nhá"}]}'
        )
        router = self.build_router(model)
        orig = "Lấy thêm 1 nâu đá vừa ít ngọt với 1 triramisu đi, rồi chuyển khoán nhá"
        res = router.classify(orig)
        self.assertEqual(res["actions"], ["order"])
        self.assertEqual(res["segments"], [{"intent": "order", "text": orig}])

    def test_multi_intent_recovers_dropped_middle_clause(self):
        model = FakeRouterModel(
            '{"actions":["order","faq"],"segments":['
            '{"intent":"order","text":"cho anh 1 ly cà phê muối size L"},'
            '{"intent":"faq","text":"hỏi pass wifi quán là gì, à quán mở cửa tới mấy giờ vậy em"}]}'
        )
        router = self.build_router(model)
        query = "cho anh 1 ly cà phê muối size L, 1 bánh triramisu với hỏi pass wifi quán là gì, à quán mở cửa tới mấy giờ vậy em?"
        res = router.classify(query)
        self.assertEqual(res["actions"], ["order", "faq"])
        order_seg = next(s["text"] for s in res["segments"] if s["intent"] == "order")
        faq_seg = next(s["text"] for s in res["segments"] if s["intent"] == "faq")
        self.assertIn("triramisu", order_seg)
        self.assertNotIn("triramisu", faq_seg)

    def test_multi_intent_keeps_clean_segments_separated_by_connector(self):
        model = FakeRouterModel(
            '{"actions":["order","faq"],"segments":['
            '{"intent":"order","text":"Cho tôi 1 Phin Sữa Đá vừa"},'
            '{"intent":"faq","text":"hỏi pass wifi là gì"}]}'
        )
        router = self.build_router(model)
        res = router.classify("Cho tôi 1 Phin Sữa Đá vừa với hỏi pass wifi là gì?")
        self.assertEqual(
            res["segments"],
            [
                {"intent": "order", "text": "Cho tôi 1 Phin Sữa Đá vừa"},
                {"intent": "faq", "text": "hỏi pass wifi là gì"},
            ],
        )


if __name__ == "__main__":
    unittest.main()


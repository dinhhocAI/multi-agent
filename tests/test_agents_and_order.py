"""Unit tests for Order schema, normalizer, extraction, and OrderService."""

import unittest

from mas_fnb.config import MENU_CSV
from mas_fnb.agents.order.agent import OrderAgent
from mas_fnb.agents.order.schema import (
    OrderAction,
    OrderNormalizer,
    OrderRequest,
    RawOrderRequest,
)
from mas_fnb.agents.order.service import OrderService, OrderValidationError
from mas_fnb.memory.session_store import SessionState
from mas_fnb.retrieval.menu_repository import MenuRepository


class OrderNormalizerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.normalizer = OrderNormalizer()

    def test_normalizes_natural_language_action_and_size(self) -> None:
        raw = RawOrderRequest.model_validate(
            {
                "action": "thêm món",
                "items": [
                    {
                        "item_name": "Phin Sữa Đá",
                        "size": "cỡ vừa",
                        "quantity": 1,
                        "option": "ít đá",
                    }
                ],
            }
        )
        request = self.normalizer.normalize(raw)
        self.assertEqual(request.action, OrderAction.ADD)
        self.assertEqual(request.items[0].size, "M")
        self.assertEqual(request.items[0].option, "ít đá")

    def test_normalizes_english_large_action(self) -> None:
        raw = RawOrderRequest.model_validate(
            {
                "action": "add",
                "items": [{"item_name": "Americano", "size": "large"}],
            }
        )
        request = self.normalizer.normalize(raw)
        self.assertEqual(request.action, OrderAction.ADD)
        self.assertEqual(request.items[0].size, "L")


class FakeOrderAgent(OrderAgent):
    def __init__(self, response: str) -> None:
        super().__init__()
        self.response = response

    async def generate_llm_stream(self, *args, **kwargs):
        yield self.response


class CheckoutOrderAgent(OrderAgent):
    async def extract_order_request(
        self,
        query: str,
        session: SessionState | None = None,
        context: str = "",
    ):
        return OrderRequest.model_validate({"action": "checkout", "items": []})


class OrderExtractionTests(unittest.IsolatedAsyncioTestCase):
    async def test_extracts_raw_llm_json_into_domain_request(self) -> None:
        agent = FakeOrderAgent(
            '{"action":"thêm món","items":[{"item_name":"Phin Sữa Đá",'
            '"size":"vừa","quantity":1,"option":""}]}'
        )
        request = await agent.extract_order_request("Cho mình một phin sữa đá cỡ vừa")
        self.assertEqual(request.action, OrderAction.ADD)
        self.assertEqual(request.items[0].size, "M")

    async def test_checkout_response_lists_current_cart_and_total(self) -> None:
        agent = CheckoutOrderAgent()
        session = SessionState(session_id="checkout-test")
        agent.order_service.apply(
            OrderRequest.model_validate(
                {
                    "action": "add",
                    "items": [{"item_name": "Tiramisu", "quantity": 2}],
                }
            ),
            session,
        )
        response = "".join([token async for token in agent.execute("tong bill", session)])
        self.assertIn("2x Tiramisu", response)
        self.assertIn("70,000 VND", response)

    async def test_extracts_json_wrapped_in_markdown_code_fence(self) -> None:
        agent = FakeOrderAgent(
            '```json\n{"action":"add","items":[{"item_name":"Bạc Xỉu",'
            '"size":"M","quantity":1,"option":""}]}\n```'
        )
        request = await agent.extract_order_request("Thêm bạc xỉu size M")
        self.assertEqual(request.action, OrderAction.ADD)
        self.assertEqual(request.items[0].item_name, "Bạc Xỉu")
        self.assertEqual(request.items[0].size, "M")

    async def test_compound_order_with_consultation_runs_both_order_and_consultant(self) -> None:
        class FakeConsultant:
            def __init__(self) -> None:
                self.received_query = ""

            async def execute(self, query: str, session: SessionState, context: str = ""):
                self.received_query = query
                yield "Bạc Xỉu ngọt hơn Phin Sữa Đá."

        fake_consultant = FakeConsultant()
        agent = FakeOrderAgent(
            '{"action":"add","show_bill":false,"is_dispute":false,"check_payment_status":false,'
            '"needs_consultation":true,'
            '"consultation_question":"bạc xỉu với phin sữa đá ly nào ngọt hơn zậy?",'
            '"payment_method":"",'
            '"items":[{"item_name":"Phin Sữa Đá","size":"M","quantity":1,"option":""},'
            '{"item_name":"Bánh mì que Patê","size":"","quantity":1,"option":""}]}'
        )
        agent.consultant = fake_consultant
        session = SessionState(session_id="compound-consult-test")
        response = "".join([
            token
            async for token in agent.execute(
                "lấy mình 1 phin sữa đá vừa với 1 bánh mì que pate nhé, à tiện hỏi luôn bạc xỉu với phin sữa đá ly nào ngọt hơn zậy?",
                session,
            )
        ])
        self.assertIn("Phin Sữa Đá", response)
        self.assertIn("Bánh mì que Patê", response)
        self.assertIn("Combo Hứng Khởi", response)
        self.assertNotIn("Bạn muốn dùng thêm món gì nữa không, hay muốn thanh toán luôn", response)
        self.assertIn("Bạc Xỉu ngọt hơn Phin Sữa Đá.", response)
        self.assertEqual(fake_consultant.received_query, "bạc xỉu với phin sữa đá ly nào ngọt hơn zậy?")

    def test_consultant_prompt_enforces_faq_and_order_boundaries(self) -> None:
        from mas_fnb.agents.prompts import CONSULTANT_SYSTEM_PROMPT

        self.assertIn("STRICT MULTI-AGENT BOUNDARY", CONSULTANT_SYSTEM_PROMPT)
        self.assertIn("FAQAgent", CONSULTANT_SYSTEM_PROMPT)
        self.assertIn("OrderAgent", CONSULTANT_SYSTEM_PROMPT)


class OrderServiceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.service = OrderService(MenuRepository(MENU_CSV))
        self.session = SessionState(session_id="order-test")

    def test_add_m_size_resolves_to_menu_price_and_updates_cart(self) -> None:
        request = OrderRequest.model_validate(
            {
                "action": "add",
                "items": [{"item_name": "Phin Sữa Đá", "size": "M", "quantity": 1}],
            }
        )
        result = self.service.apply(request, self.session)
        self.assertEqual(result.total_vnd, 39000)
        self.assertEqual(self.session.cart.get_total(), 39000)
        self.assertEqual(self.session.cart.items["Phin Sữa Đá_Vừa 12oz"].quantity, 1)

    def test_remove_item_updates_cart(self) -> None:
        self.service.apply(
            OrderRequest.model_validate(
                {
                    "action": "add",
                    "items": [{"item_name": "Bạc Xỉu", "size": "M", "quantity": 1}],
                }
            ),
            self.session,
        )
        self.service.apply(
            OrderRequest.model_validate(
                {
                    "action": "remove",
                    "items": [{"item_name": "Bạc Xỉu", "size": "M"}],
                }
            ),
            self.session,
        )
        self.assertEqual(self.session.cart.get_total(), 0)
        self.assertEqual(self.session.cart.items, {})

    def test_unavailable_xl_does_not_change_cart(self) -> None:
        request = OrderRequest.model_validate(
            {
                "action": "add",
                "items": [{"item_name": "Phin Sữa Đá", "size": "XL"}],
            }
        )
        with self.assertRaises(OrderValidationError):
            self.service.apply(request, self.session)
        self.assertEqual(self.session.cart.items, {})

    def test_adds_item_without_size_when_menu_has_one_row(self) -> None:
        request = OrderRequest.model_validate(
            {
                "action": "add",
                "items": [{"item_name": "Tiramisu"}],
            }
        )
        result = self.service.apply(request, self.session)
        self.assertEqual(result.total_vnd, 35000)
        self.assertEqual(self.session.cart.items["Tiramisu_Không ghi size"].price, 35000)

    def test_removes_all_sizes_when_size_is_not_given(self) -> None:
        request = OrderRequest.model_validate(
            {
                "action": "add",
                "items": [{"item_name": "Bạc Xỉu", "size": "M"}],
            }
        )
        self.service.apply(request, self.session)
        remove_request = OrderRequest.model_validate(
            {
                "action": "remove",
                "items": [{"item_name": "Bạc Xỉu"}],
            }
        )
        self.service.apply(remove_request, self.session)
        self.assertEqual(self.session.cart.items, {})

    def _order(self, action: str, **item) -> str:
        raw = RawOrderRequest.model_validate({"action": action, "items": [{"item_name": "Phin Sữa Đá", **item}]})
        return self.service.apply(OrderNormalizer().normalize(raw), self.session).message

    def test_removing_one_cup_keeps_the_other(self) -> None:
        self._order("add", size="M", quantity=2)
        self._order("remove", size="M", quantity=1)
        self.assertEqual(self.session.cart.items["Phin Sữa Đá_Vừa 12oz"].quantity, 1)

    def test_removing_without_quantity_clears_the_line(self) -> None:
        self._order("add", size="M", quantity=2)
        self._order("remove", size="M")
        self.assertEqual(self.session.cart.items, {})

    def test_change_size_replaces_the_line_instead_of_adding(self) -> None:
        self._order("add", size="M")
        self._order("change_size", size="L")
        self.assertEqual(list(self.session.cart.items), ["Phin Sữa Đá_Lớn 16oz"])
        self.assertEqual(self.session.cart.get_total(), 45000)

    def test_change_size_can_move_only_some_cups(self) -> None:
        self._order("add", size="M", quantity=2)
        self._order("change_size", size="L", from_size="M", quantity=1)
        self.assertEqual(self.session.cart.get_total(), 39000 + 45000)

    def test_change_size_asks_when_two_lines_could_match(self) -> None:
        self._order("add", size="S")
        self._order("add", size="M")
        message = self._order("change_size", size="L")
        self.assertIn("đổi ly/món nào", message)
        self.assertEqual(self.session.cart.get_total(), 29000 + 39000)

    def test_cart_summary_contains_items_quantities_and_subtotals(self) -> None:
        self.service.apply(
            OrderRequest.model_validate(
                {
                    "action": "add",
                    "items": [{"item_name": "Bạc Xỉu", "size": "M", "quantity": 2}],
                }
            ),
            self.session,
        )
        summary = self.session.cart.format_summary(lang="vi")
        self.assertIn("2x Bạc Xỉu", summary)
        self.assertIn("78,000 VND", summary)

    def test_add_unavailable_item_returns_polite_message(self) -> None:
        request = OrderRequest.model_validate(
            {
                "action": "add",
                "items": [{"item_name": "cà phê muối"}],
            }
        )
        result = self.service.apply(request, self.session)
        self.assertIn("cà phê muối", result.message)
        self.assertIn("không có món", result.message)
        self.assertEqual(self.session.cart.items, {})

    def test_add_mixed_valid_and_unavailable_items(self) -> None:
        request = OrderRequest.model_validate(
            {
                "action": "add",
                "items": [
                    {"item_name": "Phin Sữa Đá", "size": "L"},
                    {"item_name": "cà phê muối"},
                ],
            }
        )
        result = self.service.apply(request, self.session)
        self.assertIn("1x Phin Sữa Đá", result.message)
        self.assertIn("cà phê muối", result.message)
        self.assertIn("Phin Sữa Đá_Lớn 16oz", self.session.cart.items)

    def test_checkout_with_new_item_adds_and_summarizes(self) -> None:
        self.service.apply(
            OrderRequest.model_validate(
                {
                    "action": "add",
                    "items": [{"item_name": "Freeze Trà Xanh", "size": "L", "quantity": 1}],
                }
            ),
            self.session,
        )
        self.assertEqual(self.session.cart.get_total(), 69000)

        checkout_req = OrderRequest.model_validate(
            {
                "action": "checkout",
                "items": [{"item_name": "bánh mousse đào", "quantity": 1}],
            }
        )
        res = self.service.apply(checkout_req, self.session)
        self.assertEqual(res.total_vnd, 104000)
        self.assertIn("1x Mousse Đào", res.message)
        self.assertIn("Freeze Trà Xanh", res.message)
        self.assertIn("104,000 VND", res.message)

    def test_find_menu_items_with_common_prefixes(self) -> None:
        mousse = self.service._find_menu_items("bánh mousse đào")
        self.assertTrue(len(mousse) > 0)
        self.assertEqual(mousse[0].item_name, "Mousse Đào")

        freeze = self.service._find_menu_items("ly freeze trà xanh")
        self.assertTrue(len(freeze) > 0)
        self.assertEqual(freeze[0].item_name, "Freeze Trà Xanh")

    def test_cheesecake_alias_maps_to_pho_mai_items(self) -> None:
        items = self.service._find_menu_items("bánh cheesecake")
        self.assertTrue(len(items) > 0)
        self.assertTrue(any("Phô Mai" in m.item_name for m in items))

    def test_culinary_aliases_map_across_beverages_and_food(self) -> None:
        tra_dao = self.service._find_menu_items("trà đào")
        self.assertTrue(len(tra_dao) > 0)
        self.assertTrue(any("Đào" in m.item_name for m in tra_dao))

        ca_phe_sua = self.service._find_menu_items("cà phê sữa")
        self.assertTrue(len(ca_phe_sua) > 0)
        self.assertTrue(any("Phin Sữa Đá" in m.item_name for m in ca_phe_sua))

    def test_billing_dispute_query_clarifies_zero_vnd_for_unserved_items(self) -> None:
        self.service.apply(
            OrderRequest.model_validate(
                {
                    "action": "add",
                    "items": [{"item_name": "Freeze Trà Xanh", "size": "L", "quantity": 1}],
                }
            ),
            self.session,
        )
        self.assertEqual(self.session.cart.get_total(), 69000)

        checkout_req = OrderRequest.model_validate({"action": "checkout", "items": [], "is_dispute": True})
        res = self.service.apply(
            checkout_req,
            self.session,
            query="không phục vụ món đó mà tính tiền bill tôi à ?",
        )
        self.assertIn("KHÔNG tính tiền", res.message)
        self.assertIn("69,000 VND", res.message)
        self.assertIn("Freeze Trà Xanh", res.message)

        res_en = self.service.apply(
            checkout_req,
            self.session,
            query="Why did you charge for the unavailable cake?",
        )
        self.assertIn("NEVER charge", res_en.message)
        self.assertIn("69,000 VND", res_en.message)

    def test_checkout_lists_payment_methods_and_generates_momo_qr_for_bank_selection(self) -> None:
        self.service.apply(
            OrderRequest.model_validate(
                {
                    "action": "add",
                    "items": [
                        {"item_name": "Trà Sen Vàng", "size": "L", "quantity": 1},
                        {"item_name": "Mousse Cacao", "quantity": 1},
                    ],
                }
            ),
            self.session,
        )
        self.assertEqual(self.session.cart.get_total(), 100000)

        checkout_req = OrderRequest.model_validate({"action": "checkout", "items": []})
        res_methods = self.service.apply(checkout_req, self.session, query="tôi muốn thanh toán luôn á")
        self.assertIn("Chuyển khoản Ngân hàng / Ví MoMo", res_methods.message)
        self.assertIn("Tiền mặt tại quầy", res_methods.message)
        self.assertIn("Quẹt thẻ", res_methods.message)

        from mas_fnb.config import PAYMENT_ACCOUNT_NAME, PAYMENT_ACCOUNT_NO, PAYMENT_BANK_BIN

        res_qr = self.service.apply(
            OrderRequest.model_validate({"action": "checkout", "items": [], "payment_method": "bank_transfer"}),
            self.session,
            query="tôi chọn thanh toán ngân hàng",
        )
        self.assertIn(PAYMENT_ACCOUNT_NAME, res_qr.message)
        self.assertIn(PAYMENT_ACCOUNT_NO, res_qr.message)
        self.assertIn(PAYMENT_BANK_BIN, res_qr.message)
        self.assertIn("100,000 VND", res_qr.message)
        self.assertIn("![Mã QR Thanh Toán BIDV 100,000 VND]", res_qr.message)
        self.assertTrue(self.session.pending_payment_code.startswith("HL"))
        self.assertEqual(self.session.payment_status, "PENDING")

        llm_pm_req = OrderRequest.model_validate(
            {"action": "checkout", "items": [], "payment_method": "bank_transfer"}
        )
        res_llm_qr = self.service.apply(llm_pm_req, self.session, query="chuyển khoán nhé")
        self.assertIn(PAYMENT_ACCOUNT_NO, res_llm_qr.message)
        self.assertIn("100,000 VND", res_llm_qr.message)

    def test_extract_response_text_skips_thought_parts_and_joins_answer_parts(self) -> None:
        from mas_fnb.agents.base import BaseSubAgent

        payload = {
            "candidates": [
                {
                    "finishReason": "STOP",
                    "content": {
                        "parts": [
                            {"text": "internal thought", "thought": True},
                            {"text": "Phần 1. "},
                            {"text": "Phần 2."},
                        ]
                    },
                }
            ]
        }
        self.assertEqual(BaseSubAgent._extract_response_text(payload), "Phần 1. Phần 2.")

    def test_generic_category_order_asks_specific_item_and_consecutive_orders_keep_history(self) -> None:
        # 1. Generic "cà phê" (with or without size) must list coffee options, not match Phô Mai Cà Phê or guess 1 drink
        generic_no_size = self.service.apply(
            OrderRequest.model_validate({"action": "add", "items": [{"item_name": "cà phê", "quantity": 1}]}),
            self.session,
        )
        self.assertIn("Phin Sữa Đá", generic_no_size.message)
        self.assertIn("Phin Đen Đá", generic_no_size.message)
        self.assertIn("Bạc Xỉu", generic_no_size.message)

        generic_req = OrderRequest.model_validate(
            {"action": "add", "items": [{"item_name": "cà phê", "size": "M", "quantity": 1}]}
        )
        res_generic = self.service.apply(generic_req, self.session)
        self.assertIn("Phin Sữa Đá", res_generic.message)
        self.assertNotIn("Phô Mai Cà Phê", res_generic.message)

        # 2. Two consecutive cash checkouts preserve both distinct order codes
        self.service.apply(
            OrderRequest.model_validate({"action": "add", "items": [{"item_name": "Phin Sữa Đá", "size": "M", "quantity": 1}]}),
            self.session,
        )
        res_cash1 = self.service.apply(
            OrderRequest.model_validate({"action": "checkout", "items": [], "payment_method": "cash"}),
            self.session,
            query="tiền mặt",
        )
        self.service.apply(
            OrderRequest.model_validate({"action": "add", "items": [{"item_name": "Bánh mì que Bò Xốt Phô Mai", "quantity": 1}]}),
            self.session,
        )
        res_cash2 = self.service.apply(
            OrderRequest.model_validate({"action": "checkout", "items": [], "payment_method": "cash"}),
            self.session,
            query="tiền mặt",
        )
        self.assertEqual(len(self.session.orders), 2)
        self.assertNotEqual(self.session.orders[0]["order_code"], self.session.orders[1]["order_code"])
        self.assertIn(self.session.orders[0]["order_code"], res_cash1.message)
        self.assertIn(self.session.orders[1]["order_code"], res_cash2.message)

        # 3. check_payment_status=True checks real status (PENDING_COUNTER vs PAID)
        res_unpaid = self.service.apply(
            OrderRequest.model_validate({"action": "checkout", "items": [], "check_payment_status": True}),
            self.session,
            query="tôi thanh toán rồi nhá",
        )
        self.assertIn("chờ nhân viên thu ngân xác nhận", res_unpaid.message)

        self.session.orders[-1]["payment_status"] = "PAID"
        res_paid = self.service.apply(
            OrderRequest.model_validate({"action": "checkout", "items": [], "check_payment_status": True}),
            self.session,
            query="tôi thanh toán rồi nhá",
        )
        self.assertIn("cảm ơn bạn", res_paid.message.lower())
        self.assertIn("đã được thanh toán thành công", res_paid.message)

    def test_loose_items_trigger_smart_combo_savings_hint(self) -> None:
        self.service.apply(
            OrderRequest.model_validate(
                {"action": "add", "items": [{"item_name": "Phin Sữa Đá", "size": "S", "quantity": 1}]}
            ),
            self.session,
        )
        res = self.service.apply(
            OrderRequest.model_validate(
                {"action": "add", "items": [{"item_name": "Bánh mì que Patê", "quantity": 1}]}
            ),
            self.session,
        )
        self.assertIn("Combo Hứng Khởi", res.message)
        self.assertIn("9,000 VND", res.message)

    def test_combo_and_new_official_menu_items_resolve_correctly(self) -> None:
        res_combo = self.service.apply(
            OrderRequest.model_validate(
                {"action": "add", "items": [{"item_name": "Combo Hứng Khởi", "size": "M", "quantity": 1}]}
            ),
            self.session,
        )
        self.assertEqual(res_combo.total_vnd, 47000)
        res_cake = self.service.apply(
            OrderRequest.model_validate(
                {"action": "add", "items": [{"item_name": "Bánh Chuối", "quantity": 1}]}
            ),
            self.session,
        )
        self.assertEqual(res_cake.total_vnd, 76000)
        res_pate = self.service.apply(
            OrderRequest.model_validate(
                {"action": "add", "items": [{"item_name": "Bánh mì que Patê", "quantity": 1}]}
            ),
            self.session,
        )
        self.assertEqual(res_pate.total_vnd, 95000)

    def test_clear_cart_string_normalizes_and_clears_cart(self) -> None:
        self.service.apply(
            OrderRequest.model_validate(
                {"action": "add", "items": [{"item_name": "Phin Sữa Đá", "size": "M", "quantity": 1}]}
            ),
            self.session,
        )
        req = OrderNormalizer().normalize(RawOrderRequest.model_validate({"action": "clear_cart", "items": []}))
        self.assertEqual(req.action, OrderAction.CLEAR_CART)
        res = self.service.apply(req, self.session, query="tôi không lấy nữa bạn hủy giúp tôi")
        self.assertEqual(self.session.cart.items, {})
        self.assertEqual(res.total_vnd, 0)

    def test_add_with_bank_transfer_immediately_generates_vietqr(self) -> None:
        req = OrderRequest.model_validate(
            {
                "action": "add",
                "payment_method": "bank_transfer",
                "items": [
                    {"item_name": "Phin Sữa Đá", "size": "M", "quantity": 1},
                    {"item_name": "Tiramisu", "quantity": 1},
                ],
            }
        )
        res = self.service.apply(req, self.session, query="Lấy 1 nâu đá vừa với 1 Tiramisu, chuyển khoản nhé")
        self.assertEqual(res.total_vnd, 74000)
        self.assertIn("![Mã QR Thanh Toán BIDV 74,000 VND]", res.message)

    def test_unavailable_size_error_is_polite_vietnamese(self) -> None:
        req = OrderRequest.model_validate(
            {"action": "add", "items": [{"item_name": "Phin Sữa Đá", "size": "XL", "quantity": 1}]}
        )
        with self.assertRaises(OrderValidationError) as ctx:
            self.service.apply(req, self.session)
        msg = str(ctx.exception)
        self.assertIn("hiện không có size XL", msg)
        self.assertIn("Vừa 12oz", msg)

    def test_needs_consultation_flag_hands_off_to_consultant_agent(self) -> None:
        import asyncio

        class FakeConsultant:
            async def execute(self, query, session, context=""):
                yield f"consulted:{query}"

        class HandoffOrderAgent(OrderAgent):
            async def extract_order_request(self, query, session=None, context=""):
                return OrderRequest.model_validate(
                    {"action": "checkout", "items": [], "needs_consultation": True}
                )

        agent = HandoffOrderAgent(consultant=FakeConsultant())
        reply = asyncio.run(self._collect(agent.execute("Trong túi còn 50k uống gì?", self.session)))
        self.assertEqual(reply, "consulted:Trong túi còn 50k uống gì?")

    @staticmethod
    async def _collect(stream) -> str:
        return "".join([chunk async for chunk in stream])


if __name__ == "__main__":
    unittest.main()


"""Deterministic order operations kept outside the LLM layer."""

import logging
from dataclasses import dataclass

from mas_fnb.agents.order.schema import OrderAction, OrderItemRequest, OrderRequest, SizeCode
from mas_fnb.memory.session_store import SessionState
from mas_fnb.retrieval.menu_repository import MenuItem, MenuRepository, normalize_text

logger = logging.getLogger(__name__)


class OrderValidationError(ValueError):
    """Raised when an order cannot be validated against the menu."""


@dataclass(frozen=True)
class OrderResult:
    action: OrderAction
    total_vnd: int
    message: str


class OrderService:
    """Validate structured orders, update a cart, and calculate totals."""

    SIZE_LABELS = {
        SizeCode.S: "nhỏ",
        SizeCode.M: "vừa",
        SizeCode.L: "lớn",
        SizeCode.XL: "__unsupported_xl__",
        SizeCode.NO_SIZE: "",
    }

    def __init__(self, menu: MenuRepository) -> None:
        self.menu = menu
        self._handlers = {
            OrderAction.ADD: self._add,
            OrderAction.REMOVE: self._remove,
            OrderAction.CHECKOUT: self._checkout,
            OrderAction.CLEAR_CART: self._clear_cart,
            OrderAction.CHANGE_SIZE: self._change_size,
        }

    CULINARY_SYNONYMS: dict[str, str] = {
        "cheesecake": "pho mai",
        "cheese": "pho mai",
        "matcha": "tra xanh",
        "coffee": "ca phe",
        "cafe": "ca phe",
        "chocolate": "so-co-la",
        "choco": "so-co-la",
        "cacao": "cacao",
        "da xay": "freeze",
        "da say": "freeze",
        "ice blended": "freeze",
        "frappe": "freeze",
        "ca phe sua": "phin sua da",
        "ca phe den": "phin den da",
        "den da": "phin den da",
        "sua da": "phin sua da",
        "nau da": "phin sua da",
        "pate": "banh mi que pate",
        "ga pho mai": "banh mi que ga pho mai",
        "bo xot pho mai": "banh mi que bo xot pho mai",
        "bo sot pho mai": "banh mi que bo xot pho mai",
        "triramisu": "tiramisu",
    }

    def apply(
        self,
        request: OrderRequest,
        session: SessionState,
        query: str = "",
        include_follow_up: bool = True,
    ) -> OrderResult:
        logger.debug("OrderService.apply action=%s items=%s query=%r", request.action, [(it.item_name, it.size, it.quantity) for it in request.items], query)
        if request.action == OrderAction.CHECKOUT or (request.action == OrderAction.ADD and request.payment_method):
            result = self._checkout(request, session, query=query)
            if request.payment_method:
                return result
        else:
            result = self._handlers[request.action](request, session)
        if request.action == OrderAction.CHECKOUT and request.is_dispute:
            q_cf = query.casefold()
            is_en = any(w in q_cf.split() for w in ("why", "what", "is", "are", "charge", "charged"))
            if is_en:
                dispute_clarification = (
                    "Highlands Coffee clarifies that we NEVER charge for any unserved or unavailable items (0 VND). "
                    "Your current total strictly includes only the confirmed items in your cart!\n\n"
                )
            else:
                dispute_clarification = (
                    "Dạ không phải đâu bạn ơi! Quán hoàn toàn KHÔNG tính tiền món chưa phục vụ ạ (0đ). "
                    "Hóa đơn hiện tại chỉ tính đúng các món có trong đơn hàng của bạn thôi ạ!\n\n"
                )
            return OrderResult(result.action, result.total_vnd, dispute_clarification + result.message)
        return self._post_process_result(request, session, result, include_follow_up=include_follow_up)

    def _combo_savings_hint(self, session: SessionState) -> str:
        """Suggest switching loose items to Combo Hứng Khởi / Combo Chuyện Trò when cheaper."""
        cart_entries: list[tuple[str, object]] = []
        for item in session.cart.items.values():
            matches = self.menu.search(item.name, item.size) or self.menu.search(item.name)
            cat = matches[0].category if matches else ""
            cart_entries.append((cat, item))

        if any(cat == "Combo" for cat, _ in cart_entries):
            return ""

        def _combo_size_for(size_label: str) -> str:
            low = size_label.casefold()
            if "nhỏ" in low or "nho" in low:
                return "Combo Nhỏ"
            if "vừa" in low or "vua" in low:
                return "Combo Vừa"
            if "lớn" in low or "lon" in low:
                return "Combo Lớn"
            return "Combo Vừa"

        phin_sua = next((it for _, it in cart_entries if it.name == "Phin Sữa Đá"), None)
        bmq = next((it for cat, it in cart_entries if cat == "Bánh mì que"), None)
        if phin_sua and bmq:
            combo_size = _combo_size_for(phin_sua.size)
            combo_rows = self.menu.search("Combo Hứng Khởi", combo_size)
            if combo_rows:
                savings = (phin_sua.price + bmq.price) - combo_rows[0].price_vnd
                if savings > 0:
                    return (
                        f"\n\n💡 *Mẹo tiết kiệm:* **Phin Sữa Đá** + **{bmq.name}** đổi sang "
                        f"**Combo Hứng Khởi ({combo_size})** chỉ còn **{combo_rows[0].price_vnd:,} VND** "
                        f"(tiết kiệm **{savings:,} VND**) đó ạ!"
                    )

        tea = next((it for cat, it in cart_entries if cat == "Trà"), None)
        cake = next((it for cat, it in cart_entries if cat == "Bánh"), None)
        if tea and cake:
            combo_size = _combo_size_for(tea.size)
            combo_rows = self.menu.search("Combo Chuyện Trò", combo_size)
            if combo_rows:
                savings = (tea.price + cake.price) - combo_rows[0].price_vnd
                if savings > 0:
                    return (
                        f"\n\n💡 *Mẹo tiết kiệm:* **{tea.name}** + **{cake.name}** ghép thành "
                        f"**Combo Chuyện Trò ({combo_size})** chỉ còn **{combo_rows[0].price_vnd:,} VND** "
                        f"(tiết kiệm **{savings:,} VND**) đó ạ!"
                    )
        return ""

    def _post_process_result(
        self,
        request: OrderRequest,
        session: SessionState,
        result: OrderResult,
        include_follow_up: bool = True,
    ) -> OrderResult:
        combo_hint = self._combo_savings_hint(session) if session.cart.items else ""
        if request.action == OrderAction.ADD and "Đã thêm" in result.message:
            if request.show_bill and session.cart.items:
                details = "\n".join(
                    f"- {item.quantity}x {item.name} ({item.size}): {item.get_subtotal():,} VND"
                    for item in session.cart.items.values()
                )
                total = session.cart.get_total()
                prefix = result.message.partition(" Tổng cộng:")[0]
                trailing_note = result.message.partition("VND.")[2]
                bill_msg = (
                    f"{prefix}\n\n"
                    f"Chi tiết đơn hàng của bạn:\n{details}\n"
                    f"Tổng cộng: {total:,} VND. Bạn muốn thanh toán luôn hay dùng thêm gì nữa ạ?"
                    f"{trailing_note}"
                    f"{combo_hint}"
                )
                return OrderResult(result.action, total, bill_msg)
            follow_up = (
                "\n\nBạn muốn dùng thêm món gì nữa không, hay muốn thanh toán luôn (Chuyển khoản QR / Tiền mặt / Quẹt thẻ) ạ?"
                if include_follow_up
                else ""
            )
            return OrderResult(result.action, result.total_vnd, result.message + combo_hint + follow_up)
        if (
            request.action in (OrderAction.REMOVE, OrderAction.CHANGE_SIZE)
            and request.show_bill
            and session.cart.items
            and result.message.startswith("Đã ")
        ):
            details = "\n".join(
                f"- {item.quantity}x {item.name} ({item.size}): {item.get_subtotal():,} VND"
                for item in session.cart.items.values()
            )
            total = session.cart.get_total()
            prefix = result.message.partition(" Tổng cộng")[0]
            bill_msg = (
                f"{prefix}\n\n"
                f"Chi tiết đơn hàng của bạn:\n{details}\n"
                f"Tổng cộng: {total:,} VND. Bạn muốn thanh toán luôn hay dùng thêm gì nữa ạ?"
            )
            return OrderResult(result.action, total, bill_msg)
        return result

    def _find_menu_items(self, item_name: str) -> list[MenuItem]:
        """Find menu items by exact name, falling back to smart token / subset / alias matching."""
        exact_matches = list(self.menu.search(item_name))
        if exact_matches:
            return exact_matches

        q_norm = normalize_text(item_name)
        for alias, canonical in self.CULINARY_SYNONYMS.items():
            if alias in q_norm:
                q_norm = q_norm.replace(alias, canonical)

        words = q_norm.split()
        clean_words = [w for w in words if w not in {"banh", "ly", "coc", "phan", "mon", "mot", "1", "cho", "toi", "lay"}]
        clean_q = " ".join(clean_words)
        clean_set = set(clean_words)

        candidates: list[tuple[int, MenuItem]] = []
        for m in self.menu.all_items():
            m_norm = normalize_text(m.item_name)
            m_words = m_norm.split()
            m_set = set(m_words)
            score = 0
            if m_norm == q_norm or (clean_q and m_norm == clean_q):
                score = 100
            elif clean_q and clean_q in m_norm:
                score = 80 + len(clean_q)
            elif clean_set and clean_set.issubset(m_set):
                score = 85 + len(clean_set) * 2
            elif clean_q and m_norm in clean_q:
                coverage = len(m_words) / max(len(clean_words), 1)
                if coverage >= 0.6:
                    score = 80 + int(coverage * 20)
            elif q_norm in m_norm:
                score = 60

            if score > 0:
                candidates.append((score, m))

        if not candidates:
            return []

        candidates.sort(key=lambda x: x[0], reverse=True)
        best_score = candidates[0][0]
        best_items = [m for s, m in candidates if s >= best_score - 5]

        unique_items: list[MenuItem] = []
        seen = set()
        for m in best_items:
            key = (m.item_name, m.size)
            if key not in seen:
                seen.add(key)
                unique_items.append(m)

        logger.debug(
            "OrderService.lookup item=%r matches=%d (exact=%d fallback=%d)",
            item_name,
            len(unique_items),
            len(exact_matches),
            len(unique_items),
        )
        return unique_items

    def _format_unavailable_note(self, unavailable_items: list[str]) -> str:
        names = ", ".join(f"'{n}'" for n in unavailable_items)
        return (
            f"\n\n(Lưu ý: Quán hiện chưa phục vụ món {names} nên hoàn toàn KHÔNG tính tiền món này (0đ) ạ. "
            "Tổng bill chỉ tính đúng các món đã lên đơn thành công ở trên)."
        ) * bool(unavailable_items)

    GENERIC_CATEGORY_ALIASES: dict[str, tuple[str, ...]] = {
        "ca phe": ("Cà phê phin", "PhinDi"),
        "cafe": ("Cà phê phin", "PhinDi"),
        "coffee": ("Cà phê phin", "PhinDi"),
        "tra": ("Trà",),
        "tea": ("Trà",),
        "freeze": ("Freeze",),
        "da xay": ("Freeze",),
        "banh": ("Bánh", "Bánh mì que"),
        "banh ngot": ("Bánh",),
        "banh mi": ("Bánh mì que",),
        "banh mi que": ("Bánh mì que",),
        "combo": ("Combo",),
    }

    def _generic_category_prompt(self, item_name: str) -> str | None:
        """If the customer ordered a generic category (e.g. 'cà phê'), ask which specific item."""
        words = [
            w for w in normalize_text(item_name).split()
            if w not in {"ly", "coc", "phan", "mon", "mot", "1", "cho", "toi", "lay", "da", "nong"}
        ]
        clean_q = " ".join(words)
        cats = self.GENERIC_CATEGORY_ALIASES.get(clean_q)
        if not cats:
            return None
        seen: list[str] = []
        for m in self.menu.all_items():
            if m.category in cats and m.item_name not in seen:
                seen.append(m.item_name)
                if len(seen) >= 4:
                    break
        if not seen:
            return None
        options = ", ".join(f"**{name}**" for name in seen)
        return f"Dạ quán có nhiều loại {item_name.strip()} như: {options}... Bạn muốn dùng cụ thể món nào để mình lên đơn chính xác nhé ạ?"

    def _add(self, request: OrderRequest, session: SessionState) -> OrderResult:
        if not request.items:
            logger.info("OrderService._add empty items list in request")
            return OrderResult(request.action, session.cart.get_total(), "Dạ bạn muốn dùng thêm món gì để mình lên đơn nhé ạ?")

        for it in request.items:
            clarification = self._generic_category_prompt(it.item_name)
            if clarification:
                return OrderResult(request.action, session.cart.get_total(), clarification)

        unavailable_items = [
            it.item_name
            for it in request.items
            if not self._find_menu_items(it.item_name)
        ]
        available_pairs = [
            (it, self._find_menu_items(it.item_name))
            for it in request.items
            if self._find_menu_items(it.item_name)
        ]

        if unavailable_items and not available_pairs:
            logger.info("OrderService._add only unavailable items requested: %s", unavailable_items)
            names_str = ", ".join(f"'{name}'" for name in unavailable_items)
            return OrderResult(
                request.action,
                session.cart.get_total(),
                f"Dạ Highlands Coffee rất tiếc hiện tại quán không có món {names_str} trong menu ạ. Bạn có thể tham khảo các món cà phê phin đậm đà như Phin Sữa Đá, Bạc Xỉu hoặc xem thêm menu giúp mình nhé ạ!",
            )

        needs_size_items = [
            (matches[0].item_name, matches)
            for it, matches in available_pairs
            if it.size == SizeCode.NO_SIZE and len({m.size: m.price_vnd for m in matches}) > 1
        ]
        valid_items = [
            (it, self._resolve_single(matches[0].item_name, it.size))
            for it, matches in available_pairs
            if not (it.size == SizeCode.NO_SIZE and len({m.size: m.price_vnd for m in matches}) > 1)
        ]

        if needs_size_items:
            logger.info("OrderService._add size clarification needed for: %s", [name for name, _ in needs_size_items])
            questions = [self._format_size_inquiry(name, items) for name, items in needs_size_items]
            msg = "\n\n".join(questions) + self._format_unavailable_note(unavailable_items)
            return OrderResult(request.action, session.cart.get_total(), msg)

        for item, menu_item in valid_items:
            session.cart.add_item(
                name=menu_item.item_name,
                size=menu_item.size,
                price=menu_item.price_vnd,
                quantity=item.quantity,
                note=item.option or "",
            )

        added_descriptions = [
            f"{it.quantity}x {mi.item_name} ({mi.size})" + (f" [{it.option}]" * bool(it.option))
            for it, mi in valid_items
        ]
        logger.info("OrderService._add successfully added items=%s | cart_total=%d VND", added_descriptions, session.cart.get_total())
        msg = f"Đã thêm {', '.join(added_descriptions)} vào đơn. Tổng cộng: {session.cart.get_total():,} VND."
        msg += self._format_unavailable_note(unavailable_items)
        return OrderResult(request.action, session.cart.get_total(), msg)

    @staticmethod
    def _format_size_inquiry(name: str, items: list[MenuItem]) -> str:
        sizes_info = {m.size: m.price_vnd for m in items}
        size_lines = "\n".join(f"- {s}: {p:,} VND" for s, p in sizes_info.items())
        return f"Dạ món {name} quán có các size:\n{size_lines}\nBạn muốn chọn size nào để mình lên đơn nhé ạ?"

    @staticmethod
    def _cart_lines(session: SessionState, item_name: str, matches: list[MenuItem], size: str) -> list[tuple]:
        """(key, line) pairs matching the spoken name, else the menu names it resolves to."""

        def _pick(names: list[str]) -> list[tuple]:
            return [
                (key, line)
                for key, line in session.cart.items.items()
                if any(name in line.name.casefold() for name in names)
                and (not size or line.size.casefold() == size.casefold())
            ]

        return _pick([item_name.casefold()]) or _pick([m.item_name.casefold() for m in matches])

    @staticmethod
    def _which_line(request: OrderRequest, session: SessionState, lines: list[tuple]) -> OrderResult:
        options = ", ".join(f"{line.quantity}x {line.name} ({line.size})" for _, line in lines)
        return OrderResult(
            request.action,
            session.cart.get_total(),
            f"Dạ trong giỏ đang có: {options}. Bạn muốn {'đổi' if request.action == OrderAction.CHANGE_SIZE else 'bỏ'} ly/món nào ạ?",
        )

    def _remove(self, request: OrderRequest, session: SessionState) -> OrderResult:
        planned = []
        for item in request.items:
            matches = self._resolve(item.item_name, item.size)
            size = matches[0].size * (item.size != SizeCode.NO_SIZE)
            lines = self._cart_lines(session, item.item_name, matches, size)
            stated = "quantity" in item.model_fields_set
            if stated and len(lines) > 1:
                return self._which_line(request, session, lines)
            planned += [(key, item.quantity if stated else None) for key, _ in lines]

        for key, quantity in planned:
            line = session.cart.items.get(key)
            if line is None:
                continue
            if quantity is None or quantity >= line.quantity:
                session.cart.items.pop(key)
            else:
                line.quantity -= quantity
        logger.info("OrderService._remove removed=%s | remaining_total=%d", [it.item_name for it in request.items], session.cart.get_total())
        return OrderResult(request.action, session.cart.get_total(), f"Đã xóa món khỏi đơn. Tổng cộng còn: {session.cart.get_total():,} VND.")

    def _change_size(self, request: OrderRequest, session: SessionState) -> OrderResult:
        total = session.cart.get_total()
        if not request.items or any(item.size == SizeCode.NO_SIZE for item in request.items):
            return OrderResult(request.action, total, "Dạ bạn muốn đổi món nào sang size nào (nhỏ/vừa/lớn) ạ?")

        planned = []
        for item in request.items:
            target = self._resolve_single(item.item_name, item.size)
            old_label = self.SIZE_LABELS.get(item.from_size, "")
            lines = [
                (key, line)
                for key, line in session.cart.items.items()
                if line.name == target.item_name
                and line.size != target.size
                and (not old_label or old_label in line.size.casefold())
            ]
            if not lines:
                return OrderResult(
                    request.action,
                    total,
                    f"Dạ trong giỏ chưa có {target.item_name} nào cần đổi sang size {target.size} ạ.",
                )
            if len(lines) > 1:
                return self._which_line(request, session, lines)
            planned.append((item, lines[0][0], target))

        changed = []
        for item, key, target in planned:
            line = session.cart.items.get(key)
            if line is None:
                continue
            quantity = min(item.quantity, line.quantity) if "quantity" in item.model_fields_set else line.quantity
            if quantity == line.quantity:
                session.cart.items.pop(key)
            else:
                line.quantity -= quantity
            session.cart.add_item(
                name=target.item_name,
                size=target.size,
                price=target.price_vnd,
                quantity=quantity,
                note=item.option or line.note,
            )
            changed.append(f"{quantity}x {target.item_name} sang size {target.size}")
        total = session.cart.get_total()
        return OrderResult(request.action, total, f"Đã đổi {', '.join(changed)}. Tổng cộng: {total:,} VND.")

    def _resolve(
        self,
        item_name: str,
        size: SizeCode,
    ) -> list[MenuItem]:
        matches = self._find_menu_items(item_name)
        if not matches:
            raise OrderValidationError(f"Item is not available: {item_name}")

        label = self.SIZE_LABELS.get(size, "")
        size_matches = [m for m in matches if not label or label in m.size.casefold()]
        if not size_matches:
            size_label = str(size.value)
            available = ", ".join(f"{m.size} ({m.price_vnd:,} VND)" for m in matches)
            raise OrderValidationError(
                f"Dạ món **{matches[0].item_name}** hiện không có size {size_label} ạ. "
                f"Quán hiện có các size: {available}. Bạn muốn chọn size nào để mình lên đơn nhé ạ?"
            )
        return size_matches

    def _resolve_single(self, item_name: str, size: SizeCode) -> MenuItem:
        matches = self._resolve(item_name, size)
        label = self.SIZE_LABELS.get(size, "")
        filtered = [m for m in matches if label and label in m.size.casefold()]
        return (filtered or matches)[0]

    @staticmethod
    def _ensure_payment_code(session: SessionState, amount_vnd: int) -> str:
        import uuid

        if (
            session.payment_status == "PENDING"
            and session.pending_payment_code
            and session.pending_payment_amount == amount_vnd
        ):
            return session.pending_payment_code
        code = f"HL{uuid.uuid4().hex[:6].upper()}"
        session.pending_payment_code = code
        session.pending_payment_amount = amount_vnd
        session.payment_status = "PENDING"
        return code

    @classmethod
    def _build_vietqr_markdown(cls, amount_vnd: int, order_code: str) -> str:
        import urllib.parse
        from mas_fnb.config import PAYMENT_ACCOUNT_NAME, PAYMENT_ACCOUNT_NO, PAYMENT_BANK_BIN

        memo = urllib.parse.quote(order_code)
        account_name = urllib.parse.quote(PAYMENT_ACCOUNT_NAME)
        qr_url = (
            f"https://img.vietqr.io/image/{PAYMENT_BANK_BIN}-{PAYMENT_ACCOUNT_NO}-compact2.svg"
            f"?amount={amount_vnd}&addInfo={memo}&accountName={account_name}"
        )
        return (
            f"💳 **Thông tin chuyển khoản Ngân hàng BIDV (VietQR):**\n"
            f"- Chủ tài khoản: **{PAYMENT_ACCOUNT_NAME}**\n"
            f"- Số tài khoản (VA): **`{PAYMENT_ACCOUNT_NO}`**\n"
            f"- Số tiền: **{amount_vnd:,} VND**\n"
            f"- Nội dung chuyển khoản: **`{order_code}`**\n\n"
            f"![Mã QR Thanh Toán BIDV {amount_vnd:,} VND]({qr_url})\n\n"
            f"Bạn vui lòng quét mã QR trên bằng app Ngân hàng hoặc MoMo để thanh toán đúng **{amount_vnd:,} VND** nhé ạ! "
            f"Hệ thống sẽ tự động xác nhận ngay khi nhận được tiền."
        )

    def _checkout(self, request: OrderRequest, session: SessionState, query: str = "") -> OrderResult:
        note_prefix = ""
        if request.items:
            add_result = self._add(request, session)
            if "quán có các size:" in add_result.message:
                return add_result
            if "Đã thêm" in add_result.message:
                note_prefix = add_result.message.partition(". Tổng cộng:")[0] + ".\n\n"
            elif not session.cart.items:
                return add_result

        cart_empty_msg = "Dạ giỏ hàng của bạn hiện đang trống. Bạn muốn thưởng thức món gì để mình lên đơn nhé ạ?"
        if not session.cart.items:
            latest_order = session.orders[-1] if session.orders else None
            latest_code = str(latest_order.get("order_code", "")) if latest_order else session.pending_payment_code
            latest_status = str(latest_order.get("payment_status", "")) if latest_order else session.payment_status
            latest_method = str(latest_order.get("payment_method", "")) if latest_order else session.payment_method
            latest_amount = int(latest_order.get("amount", 0) or 0) if latest_order else session.pending_payment_amount

            if request.check_payment_status and latest_code:
                if latest_status == "PAID":
                    return OrderResult(
                        request.action,
                        0,
                        f"Dạ cảm ơn bạn nhiều ạ! Đơn hàng **`{latest_code}`** (**{latest_amount:,} VND**) của bạn đã được thanh toán thành công và quầy đang chuẩn bị đồ uống cho bạn rồi ạ. Chúc bạn ngon miệng nhé! 😊",
                    )
                if latest_method == "bank_transfer":
                    return OrderResult(
                        request.action,
                        latest_amount,
                        f"Dạ hệ thống hiện **chưa ghi nhận** giao dịch chuyển khoản cho mã đơn **`{latest_code}`** (**{latest_amount:,} VND**). Bạn vui lòng kiểm tra lại giao dịch hoặc đợi vài giây để ngân hàng cập nhật nhé ạ!",
                    )
                return OrderResult(
                    request.action,
                    latest_amount,
                    f"Dạ mã đơn **`{latest_code}`** (**{latest_amount:,} VND**) hiện đang **chờ nhân viên thu ngân xác nhận tại quầy**. Bạn vui lòng đưa mã đơn **`{latest_code}`** cho thu ngân để xác nhận thanh toán và nhận đồ uống nhé ạ!",
                )
            return OrderResult(request.action, 0, cart_empty_msg)

        details = "\n".join(
            f"- {item.quantity}x {item.name} ({item.size}): {item.get_subtotal():,} VND"
            for item in session.cart.items.values()
        )
        total = session.cart.get_total()
        pm = request.payment_method
        is_qr_or_bank = pm == "bank_transfer"
        is_cash = pm == "cash"
        is_card = pm == "card"

        import time as _time
        items_snapshot = [
            {
                "name": item.name,
                "size": item.size,
                "quantity": item.quantity,
                "subtotal": item.get_subtotal(),
                "note": item.note,
            }
            for item in session.cart.items.values()
        ]

        if is_qr_or_bank:
            order_code = self._ensure_payment_code(session, total)
            session.payment_method = "bank_transfer"
            session.kitchen_status = "PENDING_PAYMENT"
            session.last_order_items = items_snapshot
            session.upsert_order(
                {
                    "order_code": order_code,
                    "amount": total,
                    "payment_method": "bank_transfer",
                    "payment_status": "PENDING",
                    "kitchen_status": "PENDING_PAYMENT",
                    "items": items_snapshot,
                    "created_at": _time.time(),
                }
            )
            qr_block = self._build_vietqr_markdown(total, order_code)
            msg = f"{note_prefix}Chi tiết đơn hàng của bạn:\n{details}\nTổng cộng: **{total:,} VND**\n\n{qr_block}"
            return OrderResult(request.action, total, msg)

        if is_cash or is_card:
            import uuid
            order_code = f"HL{uuid.uuid4().hex[:6].upper()}"
            session.pending_payment_code = order_code
            session.pending_payment_amount = total
            session.payment_method = pm
            session.payment_status = "PENDING_COUNTER"
            session.kitchen_status = "PENDING_PAYMENT"
            session.last_order_items = items_snapshot
            session.upsert_order(
                {
                    "order_code": order_code,
                    "amount": total,
                    "payment_method": pm,
                    "payment_status": "PENDING_COUNTER",
                    "kitchen_status": "PENDING_PAYMENT",
                    "items": items_snapshot,
                    "created_at": _time.time(),
                }
            )
            session.cart.items.clear()
            if is_cash:
                pay_note = (
                    f"🧾 **Phiếu Đơn Hàng — Mã đơn: `{order_code}`**\n"
                    f"💵 Bạn đã chọn thanh toán bằng **Tiền mặt**. Vui lòng mang mã đơn **`{order_code}`** "
                    f"ra quầy thu ngân thanh toán **{total:,} VND** để quầy pha chế làm đồ uống cho bạn nhé ạ!"
                )
            else:
                pay_note = (
                    f"🧾 **Phiếu Đơn Hàng — Mã đơn: `{order_code}`**\n"
                    f"💳 Bạn đã chọn thanh toán bằng **Thẻ (ATM/Visa/Mastercard)**. Vui lòng mang mã đơn **`{order_code}`** "
                    f"ra quầy quẹt thẻ POS với số tiền **{total:,} VND** để quầy pha chế làm đồ uống cho bạn nhé ạ!"
                )
            msg = f"{note_prefix}Chi tiết đơn hàng của bạn:\n{details}\nTổng cộng: **{total:,} VND**\n\n{pay_note}"
            return OrderResult(request.action, total, msg)

        payment_methods_msg = (
            "Vui lòng chọn phương thức thanh toán:\n"
            "1. **Chuyển khoản Ngân hàng / Ví MoMo (Quét mã QR)**\n"
            "2. **Tiền mặt tại quầy**\n"
            "3. **Quẹt thẻ (ATM / Visa / Mastercard)**\n\n"
            "Bạn muốn thanh toán bằng hình thức nào ạ?"
        )
        cart_summary_msg = f"{note_prefix}Chi tiết đơn hàng của bạn:\n{details}\nTổng cộng: {total:,} VND.\n\n{payment_methods_msg}"
        return OrderResult(request.action, total, cart_summary_msg)

    def _clear_cart(self, request: OrderRequest, session: SessionState) -> OrderResult:
        had_cart_items = bool(session.cart.items)
        session.cart.items.clear()
        cancelled_codes: list[str] = []
        has_active_paid = False

        for order in session.orders:
            p_status = str(order.get("payment_status", "")).upper()
            k_status = str(order.get("kitchen_status", "")).upper()
            if k_status in ("CANCELLED", "COMPLETED", "ARCHIVED"):
                continue
            if p_status == "PAID":
                has_active_paid = True
                continue
            order["payment_status"] = "CANCELLED"
            order["kitchen_status"] = "CANCELLED"
            if order.get("order_code"):
                cancelled_codes.append(str(order["order_code"]).upper())

        if session.payment_status != "PAID":
            if session.pending_payment_code:
                legacy_code = session.pending_payment_code.upper()
                if legacy_code not in cancelled_codes and session.kitchen_status not in (
                    "CANCELLED",
                    "COMPLETED",
                    "ARCHIVED",
                    "",
                ):
                    cancelled_codes.append(legacy_code)
            session.pending_payment_code = ""
            session.pending_payment_amount = 0
            session.payment_status = ""
            session.kitchen_status = ""
            session.last_order_items = []

        if cancelled_codes:
            codes_str = ", ".join(f"`{c}`" for c in cancelled_codes)
            msg = f"Đã hủy đơn {codes_str} (đã đồng bộ hủy trên màn hình quầy) và xóa toàn bộ giỏ hàng."
            if has_active_paid:
                msg += (
                    "\nLưu ý: Các đơn đã thanh toán trước đó không thể tự hủy qua chat, "
                    "bạn vui lòng báo trực tiếp nhân viên tại quầy để được hỗ trợ nhé ạ!"
                )
            return OrderResult(request.action, 0, msg)

        if has_active_paid and not had_cart_items:
            return OrderResult(
                request.action,
                0,
                "Đơn hàng của bạn đã được thanh toán và đang pha chế nên không thể tự hủy qua chat. "
                "Bạn vui lòng liên hệ trực tiếp nhân viên tại quầy để được hỗ trợ nhé ạ!",
            )

        return OrderResult(request.action, 0, "Đã hủy đơn và xóa toàn bộ giỏ hàng.")

"""Structured order contracts and normalizer for the Order Subagent."""

from enum import StrEnum
from pydantic import BaseModel, Field

from mas_fnb.retrieval.menu_repository import normalize_text


class OrderAction(StrEnum):
    ADD = "add"
    REMOVE = "remove"
    CHECKOUT = "checkout"
    CLEAR_CART = "clear_cart"
    CHANGE_SIZE = "change_size"


class SizeCode(StrEnum):
    S = "S"
    M = "M"
    L = "L"
    XL = "XL"
    NO_SIZE = "NO_SIZE"


class RawOrderItem(BaseModel):
    item_name: str = Field(min_length=1)
    size: str = ""
    from_size: str = ""
    quantity: int = Field(default=1, ge=1)
    option: str = ""


class RawOrderRequest(BaseModel):
    action: str = "add"
    items: list[RawOrderItem] = Field(default_factory=list)
    show_bill: bool = False
    is_dispute: bool = False
    check_payment_status: bool = False
    needs_consultation: bool = False
    consultation_question: str = ""
    payment_method: str = ""


class OrderItemRequest(BaseModel):
    item_name: str = Field(min_length=1)
    size: SizeCode = SizeCode.NO_SIZE
    from_size: SizeCode = SizeCode.NO_SIZE
    quantity: int = Field(default=1, ge=1)
    option: str = ""


class OrderRequest(BaseModel):
    action: OrderAction
    items: list[OrderItemRequest] = Field(default_factory=list)
    show_bill: bool = False
    is_dispute: bool = False
    check_payment_status: bool = False
    needs_consultation: bool = False
    consultation_question: str = ""
    payment_method: str = ""


class OrderNormalizer:
    ACTION_ALIASES = {
        "add": OrderAction.ADD,
        "them": OrderAction.ADD,
        "them mon": OrderAction.ADD,
        "order": OrderAction.ADD,
        "dat": OrderAction.ADD,
        "dat mon": OrderAction.ADD,
        "chot": OrderAction.ADD,
        "chot don": OrderAction.ADD,
        "lay": OrderAction.ADD,
        "lay mon": OrderAction.ADD,
        "cho": OrderAction.ADD,
        "goi": OrderAction.ADD,
        "goi mon": OrderAction.ADD,
        "mua": OrderAction.ADD,
        "uong": OrderAction.ADD,
        "remove": OrderAction.REMOVE,
        "xoa": OrderAction.REMOVE,
        "bo mon": OrderAction.REMOVE,
        "huy mon": OrderAction.REMOVE,
        "checkout": OrderAction.CHECKOUT,
        "tinh tien": OrderAction.CHECKOUT,
        "thanh toan": OrderAction.CHECKOUT,
        "xem bill": OrderAction.CHECKOUT,
        "bill": OrderAction.CHECKOUT,
        "clear cart": OrderAction.CLEAR_CART,
        "xoa gio hang": OrderAction.CLEAR_CART,
        "huy gio hang": OrderAction.CLEAR_CART,
        "xoa het": OrderAction.CLEAR_CART,
        "huy": OrderAction.CLEAR_CART,
        "huy don": OrderAction.CLEAR_CART,
        "cancel": OrderAction.CLEAR_CART,
        "change size": OrderAction.CHANGE_SIZE,
        "doi size": OrderAction.CHANGE_SIZE,
    }

    SIZE_ALIASES = {
        "": SizeCode.NO_SIZE,
        "no size": SizeCode.NO_SIZE,
        "khong size": SizeCode.NO_SIZE,
        "s": SizeCode.S,
        "size s": SizeCode.S,
        "small": SizeCode.S,
        "nho": SizeCode.S,
        "co nho": SizeCode.S,
        "m": SizeCode.M,
        "size m": SizeCode.M,
        "medium": SizeCode.M,
        "vua": SizeCode.M,
        "co vua": SizeCode.M,
        "l": SizeCode.L,
        "size l": SizeCode.L,
        "large": SizeCode.L,
        "lon": SizeCode.L,
        "co lon": SizeCode.L,
        "xl": SizeCode.XL,
        "size xl": SizeCode.XL,
        "extra large": SizeCode.XL,
    }

    def normalize(self, raw: RawOrderRequest) -> OrderRequest:
        action_key = normalize_text(raw.action).replace("_", " ")
        fallback_action = OrderAction.ADD if raw.items else OrderAction.CHECKOUT
        action = self.ACTION_ALIASES.get(action_key, fallback_action)

        items = [
            OrderItemRequest(
                item_name=item.item_name.strip(),
                size=self._normalize_size(item.size),
                from_size=self._normalize_size(item.from_size),
                option=item.option.strip(),
                # Only pass a quantity the customer stated: remove/change_size treat
                # a missing quantity as "the whole cart line".
                **({"quantity": item.quantity} if "quantity" in item.model_fields_set else {}),
            )
            for item in raw.items
        ]
        return OrderRequest(
            action=action,
            items=items,
            show_bill=raw.show_bill or (action == OrderAction.CHECKOUT),
            is_dispute=raw.is_dispute,
            check_payment_status=raw.check_payment_status,
            needs_consultation=raw.needs_consultation,
            consultation_question=raw.consultation_question.strip(),
            payment_method=self._normalize_payment_method(raw.payment_method),
        )

    @staticmethod
    def _normalize_payment_method(raw_method: str) -> str:
        key = normalize_text(raw_method)
        if key in {"bank_transfer", "bank", "transfer", "momo", "qr", "chuyen khoan", "ngan hang", "quet ma"}:
            return "bank_transfer"
        if key in {"cash", "tien mat"}:
            return "cash"
        if key in {"card", "quet the", "the", "visa", "mastercard", "atm"}:
            return "card"
        return ""

    def _normalize_size(self, raw_size: str) -> SizeCode:
        size_key = normalize_text(raw_size)
        return self.SIZE_ALIASES.get(size_key, SizeCode.NO_SIZE)

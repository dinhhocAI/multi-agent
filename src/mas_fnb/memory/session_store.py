from __future__ import annotations

import asyncio
import logging
import math
import os
import time
from collections.abc import Sequence
from pathlib import Path
from typing import ClassVar, Protocol

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class OrderItem(BaseModel):
    name: str
    size: str = "M"
    quantity: int = Field(default=1, ge=1)
    price: int = Field(default=0, ge=0)
    note: str = ""

    def get_subtotal(self) -> int:
        return self.price * self.quantity


class Cart(BaseModel):
    items: dict[str, OrderItem] = Field(default_factory=dict)

    def add_item(
        self,
        name: str,
        size: str = "M",
        price: int = 0,
        quantity: int = 1,
        note: str = "",
    ) -> None:
        key = f"{name}_{size}"

        if key in self.items:
            existing = self.items[key]
            self.items[key] = OrderItem(
                name=existing.name,
                size=existing.size,
                quantity=existing.quantity + quantity,
                price=existing.price,
                note=existing.note or note,
            )
            return

        self.items[key] = OrderItem(
            name=name,
            size=size,
            quantity=quantity,
            price=price,
            note=note,
        )

    def remove_item(self, name: str, size: str = "") -> None:
        normalized_name = name.casefold()
        normalized_size = size.casefold()

        matched_keys = [
            key
            for key, item in self.items.items()
            if normalized_name in item.name.casefold()
            and (
                not normalized_size
                or item.size.casefold() == normalized_size
            )
        ]

        for key in matched_keys:
            self.items.pop(key)

    def get_total(self) -> int:
        return sum(item.get_subtotal() for item in self.items.values())

    def format_summary(self, lang: str = "en") -> str:
        if not self.items:
            return "Empty cart" if lang == "en" else "Giỏ hàng trống"

        item_summaries = [
            (
                f"{item.quantity}x {item.name} "
                f"({item.size}) - {item.get_subtotal():,} VND"
            )
            for item in self.items.values()
        ]

        return ", ".join(item_summaries)


class SessionSummarizer(Protocol):
    async def summarize(
        self,
        previous_summary: str,
        old_messages: Sequence[dict[str, str]],
    ) -> str:
        """Create a compact summary from old conversation messages."""
        ...


class SessionState(BaseModel):
    HISTORY_WINDOW: ClassVar[int] = 10
    CHARS_PER_TOKEN_ESTIMATE: ClassVar[int] = 4
    SUMMARY_MESSAGE_THRESHOLD: ClassVar[int] = 20

    session_id: str
    summary: str = ""
    history: list[dict[str, str]] = Field(default_factory=list)
    cart: Cart = Field(default_factory=Cart)
    pending_payment_code: str = ""
    pending_payment_amount: int = 0
    payment_status: str = ""
    payment_method: str = ""
    kitchen_status: str = ""
    last_order_items: list[dict[str, object]] = Field(default_factory=list)
    orders: list[dict[str, object]] = Field(default_factory=list)
    last_active: float = Field(default_factory=time.time)

    def upsert_order(self, order_record: dict[str, object]) -> None:
        """Insert or update an order record by order_code without losing previous orders."""
        code = str(order_record.get("order_code", "")).upper()
        for idx, existing in enumerate(self.orders):
            if str(existing.get("order_code", "")).upper() == code:
                self.orders[idx] = order_record
                return
        self.orders.append(order_record)

    def get_order(self, order_code: str) -> dict[str, object] | None:
        target = order_code.strip().upper()
        for order in self.orders:
            if str(order.get("order_code", "")).upper() == target:
                return order
        return None

    def add_message(self, role: str, content: str) -> None:
        self.history.append(
            {
                "role": role,
                "content": content,
            }
        )
        self.last_active = time.time()

    def build_context(self) -> str:
        # Before any summary is produced, include all history so early messages are never lost.
        # After summary is created, include the summary plus the sliding window of recent messages.
        recent_messages = self.history[-self.HISTORY_WINDOW :] if self.summary else self.history

        recent_text = "\n".join(
            f"{message['role']}: {message['content']}"
            for message in recent_messages
        )

        sections = [
            (
                f"Conversation summary:\n{self.summary}"
                if self.summary
                else ""
            ),
            (
                f"Recent conversation:\n{recent_text}"
                if recent_text
                else ""
            ),
        ]

        return "\n\n".join(
            section
            for section in sections
            if section
        )

    def estimated_context_tokens(self) -> int:
        context = self.build_context()
        return max(
            1,
            math.ceil(len(context) / self.CHARS_PER_TOKEN_ESTIMATE),
        )

    def needs_summary(
        self,
        context_window_tokens: int,
        threshold_ratio: float,
    ) -> bool:
        threshold_tokens = math.floor(
            context_window_tokens * threshold_ratio
        )
        return len(self.history) > self.HISTORY_WINDOW and (
            len(self.history) >= self.SUMMARY_MESSAGE_THRESHOLD
            or self.estimated_context_tokens() >= threshold_tokens
        )

    def compact_history(self, new_summary: str) -> None:
        self.summary = new_summary.strip()
        self.history = self.history[-self.HISTORY_WINDOW :]
        self.last_active = time.time()


class SessionStore:
    def __init__(
        self,
        ttl_seconds: int | None = None,
        cleanup_interval_seconds: int = 60,
        context_window_tokens: int | None = None,
        summary_threshold_ratio: float | None = None,
        storage_dir: str | Path | None = None,
    ) -> None:
        configured_ttl = ttl_seconds if ttl_seconds is not None else int(
            os.getenv("SESSION_TTL_SECONDS", "86400")
        )
        configured_context_window = context_window_tokens or int(
            os.getenv("CONTEXT_WINDOW_TOKENS", "32768")
        )
        configured_summary_ratio = summary_threshold_ratio or float(
            os.getenv("SUMMARY_THRESHOLD_RATIO", "0.7")
        )

        if configured_context_window <= 0:
            raise ValueError("context_window_tokens must be positive")
        if not 0 < configured_summary_ratio <= 1:
            raise ValueError("summary_threshold_ratio must be in (0, 1]")

        self._sessions: dict[str, SessionState] = {}
        self._ttl_seconds = configured_ttl
        self._cleanup_interval_seconds = cleanup_interval_seconds
        self._context_window_tokens = configured_context_window
        self._summary_threshold_ratio = configured_summary_ratio
        storage_path = storage_dir or os.getenv("SESSION_STORAGE_DIR")
        self._storage_dir: Path | None = Path(storage_path) if storage_path else None
        if self._storage_dir:
            try:
                self._storage_dir.mkdir(parents=True, exist_ok=True)
            except OSError:
                pass

    @property
    def context_window_tokens(self) -> int:
        return self._context_window_tokens

    @property
    def summary_threshold_ratio(self) -> float:
        return self._summary_threshold_ratio

    def save(self, session: SessionState) -> None:
        if not self._storage_dir:
            return
        try:
            target = self._storage_dir / f"{session.session_id}.json"
            target.write_text(session.model_dump_json(indent=2), encoding="utf-8")
        except Exception as exc:
            logger.debug("Failed to persist session %s: %s", session.session_id, exc)

    def _load_persisted(self, session_id: str) -> SessionState | None:
        if not self._storage_dir:
            return None
        target = self._storage_dir / f"{session_id}.json"
        if not target.is_file():
            return None
        try:
            content = target.read_text(encoding="utf-8")
            return SessionState.model_validate_json(content)
        except Exception as exc:
            logger.debug("Failed to load persisted session %s: %s", session_id, exc)
            return None

    def _delete_persisted(self, session_id: str) -> None:
        if not self._storage_dir:
            return
        target = self._storage_dir / f"{session_id}.json"
        try:
            if target.is_file():
                target.unlink()
        except OSError:
            pass

    def get_session(self, session_id: str) -> SessionState:
        if session_id in self._sessions:
            session = self._sessions[session_id]
            session.last_active = time.time()
            return session

        persisted = self._load_persisted(session_id)
        if persisted:
            persisted.last_active = time.time()
            self._sessions[session_id] = persisted
            return persisted

        session = SessionState(session_id=session_id)
        self._sessions[session_id] = session
        return session

    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
    ) -> SessionState:
        session = self.get_session(session_id)
        session.add_message(role, content)
        self.save(session)
        return session

    async def summarize_if_needed(
        self,
        session_id: str,
        summarizer: SessionSummarizer,
    ) -> bool:
        session = self.get_session(session_id)

        if not session.needs_summary(
            context_window_tokens=self._context_window_tokens,
            threshold_ratio=self._summary_threshold_ratio,
        ):
            return False

        old_messages = session.history[: -SessionState.HISTORY_WINDOW]

        new_summary = await summarizer.summarize(
            previous_summary=session.summary,
            old_messages=old_messages,
        )

        session.compact_history(new_summary)
        self.save(session)
        return True

    def build_context(self, session_id: str) -> str:
        return self.get_session(session_id).build_context()

    def cleanup_expired(self) -> int:
        now = time.time()

        expired_session_ids = [
            session_id
            for session_id, session in self._sessions.items()
            if now - session.last_active > self._ttl_seconds
        ]

        for session_id in expired_session_ids:
            session = self._sessions.pop(session_id, None)
            has_order_history = session is not None and (
                bool(session.orders) or session.payment_status == "PAID"
            )
            if not has_order_history:
                self._delete_persisted(session_id)

        return len(expired_session_ids)

    async def cleanup_loop(self, stop_event: asyncio.Event) -> None:
        while not stop_event.is_set():
            try:
                await asyncio.wait_for(
                    stop_event.wait(),
                    timeout=self._cleanup_interval_seconds,
                )
            except asyncio.TimeoutError:
                self.cleanup_expired()

    def session_count(self) -> int:
        return len(self._sessions)

    def find_by_payment_code(self, order_code: str) -> SessionState | None:
        target = order_code.strip().upper()
        if not target:
            return None
        for session in self._sessions.values():
            if session.pending_payment_code.upper() == target or session.get_order(target) is not None:
                return session
        if self._storage_dir and self._storage_dir.is_dir():
            for path in self._storage_dir.glob("*.json"):
                loaded = self._load_persisted(path.stem)
                if loaded and (loaded.pending_payment_code.upper() == target or loaded.get_order(target) is not None):
                    self._sessions[loaded.session_id] = loaded
                    return loaded
        return None

    def _load_all_persisted(self) -> None:
        if self._storage_dir and self._storage_dir.is_dir():
            for path in self._storage_dir.glob("*.json"):
                sid = path.stem
                if sid not in self._sessions:
                    loaded = self._load_persisted(sid)
                    if loaded:
                        self._sessions[sid] = loaded

    def list_orders(
        self,
        include_archived: bool = False,
        active_board_only: bool = False,
    ) -> list[dict[str, object]]:
        """Return checked-out orders across all sessions, newest first."""
        from datetime import datetime

        self._load_all_persisted()
        today_str = datetime.now().strftime("%Y-%m-%d")
        all_orders: list[dict[str, object]] = []
        seen_codes: set[str] = set()
        for s in self._sessions.values():
            if s.orders:
                for order in s.orders:
                    code = str(order.get("order_code", "")).upper()
                    status = str(order.get("kitchen_status", ""))
                    if not code or code in seen_codes or status == "CANCELLED":
                        continue
                    if not include_archived and (order.get("archived") is True or status == "ARCHIVED"):
                        continue
                    created_at = float(order.get("created_at", 0) or s.last_active)
                    if active_board_only and status == "COMPLETED":
                        order_date = datetime.fromtimestamp(created_at).strftime("%Y-%m-%d")
                        if order_date != today_str:
                            continue
                    seen_codes.add(code)
                    all_orders.append({**order, "created_at": created_at, "session_id": s.session_id})
            elif s.pending_payment_code and (s.last_order_items or s.cart.items) and s.kitchen_status != "CANCELLED":
                code = s.pending_payment_code.upper()
                status = s.kitchen_status or ("PREPARING" if s.payment_status == "PAID" else "PENDING_PAYMENT")
                if not include_archived and status == "ARCHIVED":
                    continue
                if active_board_only and status == "COMPLETED":
                    order_date = datetime.fromtimestamp(s.last_active).strftime("%Y-%m-%d")
                    if order_date != today_str:
                        continue
                if code not in seen_codes:
                    seen_codes.add(code)
                    items = s.last_order_items or [
                        {
                            "name": it.name,
                            "size": it.size,
                            "quantity": it.quantity,
                            "subtotal": it.get_subtotal(),
                            "note": it.note,
                        }
                        for it in s.cart.items.values()
                    ]
                    all_orders.append(
                        {
                            "order_code": s.pending_payment_code,
                            "session_id": s.session_id,
                            "amount": s.pending_payment_amount,
                            "payment_method": s.payment_method or "bank_transfer",
                            "payment_status": s.payment_status or "PENDING",
                            "kitchen_status": status,
                            "items": items,
                            "created_at": s.last_active,
                        }
                    )
        all_orders.sort(key=lambda o: float(o.get("created_at", 0) or 0), reverse=True)
        return all_orders

    def clear_completed_orders(self) -> int:
        """Archive COMPLETED orders so the active KDS board resets cleanly while keeping revenue history."""
        self._load_all_persisted()
        cleared = 0
        for s in self._sessions.values():
            changed = False
            for order in s.orders:
                if order.get("kitchen_status") == "COMPLETED" and not order.get("archived"):
                    order["archived"] = True
                    cleared += 1
                    changed = True
            if s.kitchen_status == "COMPLETED":
                s.kitchen_status = "ARCHIVED"
                if not s.orders and s.pending_payment_code:
                    cleared += 1
                changed = True
            if changed:
                self.save(s)
        return cleared

    def daily_revenue_report(self, target_date: str | None = None) -> dict[str, object]:
        """Aggregate paid orders, cup/item counts, and revenue (VND) for a specific local date (YYYY-MM-DD)."""
        from datetime import datetime, timedelta

        now = datetime.now()
        today_str = now.strftime("%Y-%m-%d")
        yesterday_str = (now - timedelta(days=1)).strftime("%Y-%m-%d")
        selected_date = (target_date or "").strip() or today_str

        all_orders = self.list_orders(include_archived=True, active_board_only=False)
        dates_set: set[str] = {today_str, yesterday_str}
        matched_orders: list[dict[str, object]] = []

        for order in all_orders:
            ts = float(order.get("created_at", 0) or 0)
            dt = datetime.fromtimestamp(ts) if ts > 0 else now
            order_date = dt.strftime("%Y-%m-%d")
            dates_set.add(order_date)
            if order_date == selected_date and order.get("payment_status") == "PAID" and order.get("kitchen_status") != "CANCELLED":
                matched_orders.append({**order, "time_str": dt.strftime("%H:%M")})

        total_revenue = sum(int(o.get("amount", 0) or 0) for o in matched_orders)
        total_items = 0
        by_method: dict[str, dict[str, int]] = {}
        by_item_map: dict[str, dict[str, object]] = {}

        for o in matched_orders:
            method = str(o.get("payment_method") or "bank_transfer")
            m_bucket = by_method.setdefault(method, {"orders": 0, "revenue_vnd": 0})
            m_bucket["orders"] += 1
            m_bucket["revenue_vnd"] += int(o.get("amount", 0) or 0)

            for it in o.get("items", []):
                qty = int(it.get("quantity", 1) or 1)
                sub = int(it.get("subtotal", 0) or 0)
                name = str(it.get("name", "Món khác"))
                size = str(it.get("size", "")).strip()
                label = f"{name} ({size})" if size and size != "Không ghi size" else name
                total_items += qty
                i_bucket = by_item_map.setdefault(label, {"name": label, "quantity": 0, "revenue_vnd": 0})
                i_bucket["quantity"] = int(i_bucket["quantity"]) + qty
                i_bucket["revenue_vnd"] = int(i_bucket["revenue_vnd"]) + sub

        by_item = sorted(
            by_item_map.values(),
            key=lambda x: (int(x["quantity"]), int(x["revenue_vnd"])),
            reverse=True,
        )
        return {
            "date": selected_date,
            "available_dates": sorted(dates_set, reverse=True),
            "total_orders": len(matched_orders),
            "total_items": total_items,
            "total_revenue_vnd": total_revenue,
            "by_payment_method": by_method,
            "by_item": by_item,
            "orders": matched_orders,
        }

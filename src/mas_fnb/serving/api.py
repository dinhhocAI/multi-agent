import asyncio
import logging
import re
from contextlib import asynccontextmanager
from collections.abc import AsyncGenerator
from functools import lru_cache

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse

from mas_fnb.config import SEMANTIC_CACHE_THRESHOLD, SEPAY_API_KEY
from mas_fnb.orchestrator.agent_orchestrator import AgentOrchestrator
from mas_fnb.orchestrator.request_queue import RequestQueue
from mas_fnb.orchestrator.turn_logger import configure_logging
from mas_fnb.memory.session_summarizer import GeminiSessionSummarizer
from mas_fnb.serving.cached_chat import CachedChatService
from mas_fnb.serving.semantic_cache import SemanticCache


@asynccontextmanager
async def lifespan(_: FastAPI):
    configure_logging()
    orchestrator = get_orchestrator()
    stop_event = asyncio.Event()
    cleanup_task = asyncio.create_task(
        orchestrator.sessions.cleanup_loop(stop_event)
    )

    try:
        yield
    finally:
        stop_event.set()
        await cleanup_task
        await orchestrator.request_queue.close()


app = FastAPI(title="MAS-LLM-FNB", lifespan=lifespan)


@lru_cache(maxsize=1)
def get_orchestrator() -> AgentOrchestrator:
    request_queue = RequestQueue()
    return AgentOrchestrator(
        request_queue=request_queue,
        summarizer=GeminiSessionSummarizer(request_queue=request_queue),
    )


@lru_cache(maxsize=1)
def get_chat_service() -> CachedChatService:
    return CachedChatService(
        get_orchestrator(),
        SemanticCache(similarity_threshold=SEMANTIC_CACHE_THRESHOLD),
    )


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/chat")
async def chat_endpoint(request: Request) -> StreamingResponse:
    try:
        body = await request.json()
    except ValueError:
        body = {}

    payload = body if isinstance(body, dict) else {}
    query = str(payload.get("query", "")).strip()
    session_id = str(payload.get("session_id", "default")).strip() or "default"

    async def event_generator() -> AsyncGenerator[dict[str, str], None]:
        if not query:
            yield {"event": "error", "data": "Query is required"}
            yield {"event": "done", "data": "[DONE]"}
            return

        async for event in get_chat_service().stream(query, session_id):
            yield event

    async def sse_stream() -> AsyncGenerator[str, None]:
        async for event in event_generator():
            data_lines = str(event["data"]).splitlines() or [""]
            encoded_data = "".join(f"data: {line}\n" for line in data_lines)
            yield f"event: {event['event']}\n{encoded_data}\n"

    return StreamingResponse(sse_stream(), media_type="text/event-stream")


@app.post("/payment/webhook")
async def sepay_payment_webhook(request: Request) -> dict:
    """Receive real-time bank transfer notifications from SePay and confirm the order."""
    if SEPAY_API_KEY:
        auth_header = request.headers.get("Authorization", "")
        expected = f"Apikey {SEPAY_API_KEY}"
        if auth_header.strip() != expected:
            raise HTTPException(status_code=401, detail="Invalid SePay API key")

    try:
        payload = await request.json()
    except ValueError:
        payload = {}

    if not isinstance(payload, dict):
        return {"success": False, "message": "Invalid JSON payload"}

    if str(payload.get("transferType", "")).lower() != "in":
        return {"success": True, "message": "Ignored outgoing transfer"}

    raw_text = f"{payload.get('code') or ''} {payload.get('content') or ''}".upper()
    match = re.search(r"HL[A-Z0-9]{4,10}", raw_text)
    if not match:
        return {"success": True, "message": "No order code found in transfer content"}

    order_code = match.group(0)
    amount_in = int(float(payload.get("transferAmount", 0) or 0))
    sessions = get_orchestrator().sessions
    session = sessions.find_by_payment_code(order_code)
    if not session:
        return {"success": True, "message": f"Order code {order_code} not found"}

    if amount_in < session.pending_payment_amount:
        return {
            "success": True,
            "message": f"Underpaid for {order_code}: got {amount_in}, expected {session.pending_payment_amount}",
        }

    session.payment_status = "PAID"
    session.payment_method = session.payment_method or "bank_transfer"
    session.kitchen_status = "PREPARING"
    if not session.last_order_items and session.cart.items:
        session.last_order_items = [
            {
                "name": item.name,
                "size": item.size,
                "quantity": item.quantity,
                "subtotal": item.get_subtotal(),
                "note": item.note,
            }
            for item in session.cart.items.values()
        ]
    matched_order = session.get_order(order_code)
    if matched_order is not None:
        matched_order["payment_status"] = "PAID"
        matched_order["kitchen_status"] = "PREPARING"
    session.cart.items.clear()
    confirm_msg = (
        f"✅ **Thanh toán thành công!** Hệ thống đã nhận được **{amount_in:,} VND** "
        f"cho mã đơn **`{order_code}`**. Quán đang chuẩn bị đồ uống cho bạn ạ!"
    )
    session.add_message("assistant", confirm_msg)
    sessions.save(session)
    logging.getLogger(__name__).info(
        "Payment confirmed via SePay webhook: session_id=%s order_code=%s amount=%d",
        session.session_id,
        order_code,
        amount_in,
    )
    return {
        "success": True,
        "message": "Payment confirmed",
        "order_code": order_code,
        "session_id": session.session_id,
    }


@app.get("/payment/status/{session_id}")
def payment_status(session_id: str) -> dict:
    """Return current payment and kitchen status (including all orders' notifications) for a chat session."""
    session = get_orchestrator().sessions.get_session(session_id)
    paid_msg = next(
        (
            m.get("content", "")
            for m in reversed(session.history)
            if m.get("role") == "assistant" and "Thanh toán thành công" in m.get("content", "")
        ),
        "",
    ) or next(
        (m.get("content", "") for m in reversed(session.history) if m.get("role") == "assistant"),
        "",
    )
    ready_msg = (
        f"🔔 **Đơn hàng `{session.pending_payment_code}` đã pha xong!** "
        f"Mời bạn mang mã **`{session.pending_payment_code}`** ra quầy nhận đồ uống nhé ạ! ☕"
        if session.kitchen_status == "COMPLETED" and session.pending_payment_code
        else ""
    )

    notifications: list[dict[str, str]] = []
    for order in session.orders:
        code = str(order.get("order_code", "")).strip()
        if not code:
            continue
        amt = int(order.get("amount", 0) or 0)
        if order.get("payment_status") == "PAID":
            hist_paid = next(
                (
                    m.get("content", "")
                    for m in reversed(session.history)
                    if m.get("role") == "assistant" and "Thanh toán thành công" in m.get("content", "") and code in m.get("content", "")
                ),
                "",
            )
            notifications.append({
                "key": f"paid:{session_id}:{code}",
                "message": hist_paid or (
                    f"✅ **Thanh toán thành công!** Quán đã xác nhận **{amt:,} VND** "
                    f"cho mã đơn **`{code}`**. Quán đang chuẩn bị đồ uống cho bạn ạ!"
                ),
            })
        if order.get("kitchen_status") == "COMPLETED":
            notifications.append({
                "key": f"ready:{session_id}:{code}",
                "message": (
                    f"🔔 **Đơn hàng `{code}` đã pha xong!** "
                    f"Mời bạn mang mã **`{code}`** ra quầy nhận đồ uống nhé ạ! ☕"
                ),
            })
        if order.get("kitchen_status") == "CANCELLED" and order.get("cancelled_by") == "counter":
            notifications.append({
                "key": f"cancelled:{session_id}:{code}",
                "message": (
                    f"❌ **Đơn hàng `{code}` đã được hủy tại quầy thu ngân.** "
                    f"Nếu bạn muốn đặt lại món khác, cứ nhắn mình nhé ạ!"
                ),
            })

    return {
        "session_id": session_id,
        "payment_status": session.payment_status,
        "kitchen_status": session.kitchen_status,
        "order_code": session.pending_payment_code,
        "amount": session.pending_payment_amount,
        "confirmation_message": paid_msg if session.payment_status == "PAID" else "",
        "ready_message": ready_msg,
        "notifications": notifications,
    }


@app.get("/kitchen/orders")
def list_kitchen_orders() -> dict:
    """Return active and today's non-archived Chatbot orders for the Kitchen/Cashier Display (KDS)."""
    sessions = get_orchestrator().sessions
    return {"orders": sessions.list_orders(active_board_only=True)}


@app.post("/kitchen/orders/clear-completed")
def clear_completed_kitchen_orders() -> dict:
    """Archive completed orders from the KDS board while keeping them in revenue history."""
    cleared = get_orchestrator().sessions.clear_completed_orders()
    return {"cleared": cleared}


@app.get("/kitchen/revenue")
def get_kitchen_revenue(date: str | None = None) -> dict:
    """Return daily paid orders, items sold, and revenue breakdown for a local date (YYYY-MM-DD)."""
    return get_orchestrator().sessions.daily_revenue_report(date)


@app.post("/kitchen/orders/{order_code}/advance")
def advance_kitchen_order(order_code: str) -> dict:
    """Advance an order's kitchen workflow: PENDING_PAYMENT -> PREPARING -> COMPLETED."""
    sessions = get_orchestrator().sessions
    session = sessions.find_by_payment_code(order_code)
    if not session:
        raise HTTPException(status_code=404, detail=f"Order {order_code} not found")

    order = session.get_order(order_code)
    if order is not None:
        current = str(order.get("kitchen_status") or ("PREPARING" if order.get("payment_status") == "PAID" else "PENDING_PAYMENT"))
        method = str(order.get("payment_method") or "bank_transfer")
        p_status = str(order.get("payment_status") or "PENDING")
        amt = int(order.get("amount", 0) or 0)
        if current == "PENDING_PAYMENT" and method == "bank_transfer" and p_status != "PAID":
            raise HTTPException(
                status_code=400,
                detail=f"Đơn chuyển khoản QR {order['order_code']} chưa nhận được tiền từ ngân hàng (SePay). Không thể xác nhận thủ công!",
            )
        if current == "PENDING_PAYMENT":
            order["payment_status"] = "PAID"
            order["kitchen_status"] = "PREPARING"
            session.add_message(
                "assistant",
                f"✅ **Thanh toán thành công!** Thu ngân đã xác nhận **{amt:,} VND** "
                f"cho mã đơn **`{order['order_code']}`**. Quán đang chuẩn bị đồ uống cho bạn ạ!",
            )
        elif current == "PREPARING":
            order["kitchen_status"] = "COMPLETED"
            ready_msg = (
                f"🔔 **Đơn hàng `{order['order_code']}` đã pha xong!** "
                f"Mời bạn mang mã **`{order['order_code']}`** ra quầy nhận đồ uống nhé ạ! ☕"
            )
            session.add_message("assistant", ready_msg)
        if session.pending_payment_code.upper() == order_code.strip().upper():
            session.payment_status = str(order["payment_status"])
            session.kitchen_status = str(order["kitchen_status"])
        sessions.save(session)
        return {
            "order_code": order["order_code"],
            "payment_status": order["payment_status"],
            "kitchen_status": order["kitchen_status"],
        }

    current = session.kitchen_status or ("PREPARING" if session.payment_status == "PAID" else "PENDING_PAYMENT")
    method = session.payment_method or "bank_transfer"
    if current == "PENDING_PAYMENT" and method == "bank_transfer" and session.payment_status != "PAID":
        raise HTTPException(
            status_code=400,
            detail=f"Đơn chuyển khoản QR {session.pending_payment_code} chưa nhận được tiền từ ngân hàng (SePay). Không thể xác nhận thủ công!",
        )
    if current == "PENDING_PAYMENT":
        session.payment_status = "PAID"
        session.kitchen_status = "PREPARING"
    elif current == "PREPARING":
        session.kitchen_status = "COMPLETED"
        ready_msg = (
            f"🔔 **Đơn hàng `{session.pending_payment_code}` đã pha xong!** "
            f"Mời bạn mang mã **`{session.pending_payment_code}`** ra quầy nhận đồ uống nhé ạ! ☕"
        )
        session.add_message("assistant", ready_msg)
    sessions.save(session)
    return {
        "order_code": session.pending_payment_code,
        "payment_status": session.payment_status,
        "kitchen_status": session.kitchen_status,
    }


@app.post("/kitchen/orders/{order_code}/cancel")
def cancel_kitchen_order(order_code: str) -> dict:
    """Cancel an order from the Kitchen/Cashier Display and clear it from the active board."""
    sessions = get_orchestrator().sessions
    session = sessions.find_by_payment_code(order_code)
    if not session:
        raise HTTPException(status_code=404, detail=f"Order {order_code} not found")

    order = session.get_order(order_code)
    cancelled_code = order_code.strip().upper()
    if order is not None:
        order["payment_status"] = "CANCELLED"
        order["kitchen_status"] = "CANCELLED"
        order["cancelled_by"] = "counter"
    cancel_msg = (
        f"❌ **Đơn hàng `{cancelled_code}` đã được hủy tại quầy thu ngân.** "
        f"Nếu bạn muốn đặt lại món khác, cứ nhắn mình nhé ạ!"
    )
    session.add_message("assistant", cancel_msg)
    if session.pending_payment_code.upper() == cancelled_code:
        session.pending_payment_code = ""
        session.pending_payment_amount = 0
        session.payment_status = "CANCELLED"
        session.kitchen_status = "CANCELLED"
        session.last_order_items = []
        session.cart.items.clear()
    sessions.save(session)
    return {"order_code": cancelled_code, "kitchen_status": "CANCELLED"}

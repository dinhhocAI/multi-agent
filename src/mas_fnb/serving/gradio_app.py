"""Gradio UI with split layout: Clean Chatbot on the left, Real-time Pipeline Monitor on the right."""

from __future__ import annotations

import os
import sys
import uuid
from collections.abc import AsyncGenerator, AsyncIterator
from pathlib import Path

# Allow ``python src/mas_fnb/serving/gradio_app.py`` from the repository root.
if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

TOOL_METADATA = {
    "menu_repository": {
        "title": "Menu Repository",
        "icon": "📋",
        "input": "Tên món hoặc từ khóa tìm kiếm (Menu Database)",
        "output": "Thông tin món, các size khả dụng (S/M/L) và đơn giá niêm yết",
    },
    "hybrid_retriever": {
        "title": "Hybrid Graph-RAG Retriever",
        "icon": "🕸️",
        "input": "Truy vấn tiện ích cửa hàng, chính sách hoặc sở thích ẩm thực",
        "output": "Tri thức thực tế (Ground-truth facts) từ Graph & tìm kiếm từ khóa",
    },
    "gemini.generate_content": {
        "title": "Gemini LLM Generation",
        "icon": "✨",
        "input": "System Prompt + Ngữ cảnh nghiệp vụ + Lịch sử hội thoại",
        "output": "Kết quả từ Gemini: câu trả lời, hoặc dữ liệu đơn hàng (JSON) với OrderAgent",
    },
    "order_service": {
        "title": "Order State Engine",
        "icon": "🛒",
        "input": "Cấu trúc OrderRequest (Action: add/remove/change_size/checkout)",
        "output": "Cập nhật giỏ hàng, xác thực size, tổng tiền hóa đơn (VND)",
    },
}

AGENT_METADATA = {
    "OrderAgent": {
        "title": "OrderAgent",
        "role": "Xử lý đặt món, chọn size, chỉnh giỏ hàng và chốt hóa đơn",
        "icon": "☕",
    },
    "ConsultantAgent": {
        "title": "ConsultantAgent",
        "role": "Tư vấn chọn món theo sở thích, thời tiết và gợi ý món ăn kèm",
        "icon": "💡",
    },
    "FAQAgent": {
        "title": "FAQAgent",
        "role": "Giải đáp thắc mắc Wi-Fi, giờ mở cửa, thanh toán, dịch vụ",
        "icon": "ℹ️",
    },
    "ChitchatAgent": {
        "title": "ChitchatAgent",
        "role": "Chào hỏi, giới thiệu trợ lý và trò chuyện tự nhiên",
        "icon": "💬",
    },
}

DEFAULT_TRACE_PLACEHOLDER = """### 🔍 Multi-Agent Execution Monitor
*Chưa có yêu cầu nào. Nhập câu hỏi hoặc chọn câu hỏi mẫu bên khung chat để theo dõi luồng thực thi của Router, Subagents và Tools.*
"""


class BackendClient:
    """SSE client for the backend process started by ``main.py``."""

    def __init__(self, url: str | None = None):
        self.url = url or os.getenv("MAS_BACKEND_URL", "http://127.0.0.1:8000/chat")

    async def stream(self, query: str, session_id: str) -> AsyncIterator[dict[str, str]]:
        try:
            import httpx

            # Use 2.0s connect timeout so we fallback to in-process quickly if backend isn't running
            timeout_cfg = httpx.Timeout(timeout=None, connect=2.0)
            async with httpx.AsyncClient(timeout=timeout_cfg) as client:
                async with client.stream(
                    "POST",
                    self.url,
                    json={"query": query, "session_id": session_id},
                ) as response:
                    response.raise_for_status()
                    event_name = "message"
                    data_lines: list[str] = []
                    async for line in response.aiter_lines():
                        if line.startswith("event:"):
                            event_name = line.removeprefix("event:").strip()
                            continue
                        if line.startswith("data: "):
                            data_lines.append(line[6:])
                            continue
                        if line.startswith("data:"):
                            data_lines.append(line[5:])
                            continue
                        if not line and data_lines:
                            yield {"event": event_name, "data": "\n".join(data_lines)}
                            event_name = "message"
                            data_lines.clear()
                    if data_lines:
                        yield {"event": event_name, "data": "\n".join(data_lines)}
        except Exception as exc:
            # Seamless fallback to in-process chat service if external backend is down
            try:
                from mas_fnb.serving.api import get_chat_service
                service = get_chat_service()
                async for event in service.stream(query, session_id):
                    yield event
            except Exception as in_proc_exc:
                yield {
                    "event": "error",
                    "data": f"Backend is unavailable ({exc}) and in-process fallback failed ({in_proc_exc}).",
                }
                yield {"event": "done", "data": "[DONE]"}


def new_session_id() -> str:
    return f"req-{uuid.uuid4().hex[:8]}"


def render_side_panel(
    query: str,
    route: str,
    agents_trace: dict[str, dict],
    active_agent: str | None = None,
    is_done: bool = False,
    timeline: list[str] | None = None,
    session_id: str = "",
    request_id: str = "",
    total_time: float = 0.0,
) -> str:
    status_text = f"✅ Hoàn tất ({total_time:.2f}s)" if is_done and total_time > 0 else ("✅ Hoàn tất" if is_done else "⏳ Đang xử lý...")
    route_tags = ", ".join(f"`{r.strip()}`" for r in route.split(",") if r.strip()) or "`pending`"

    lines = [
        "### 🔍 Multi-Agent Execution Monitor",
        f"**🎯 Router Decision:** {route_tags} &nbsp;|&nbsp; **Trạng thái:** {status_text}",
    ]
    if session_id or request_id:
        conv_id = session_id or request_id or "default"
        lines.append(f"**🔖 Conversation / Request ID:** `{conv_id}`")
    lines.extend([
        f"**📥 Query:** *\"{query}\"*",
        "---",
    ])

    if not agents_trace and route == "ignore":
        lines.append("#### ⚡ Phản hồi trực tiếp từ Router (Không cần kích hoạt Subagent)")
        lines.append("> Chào hỏi / cảm ơn thông thường, hệ thống phản hồi ngay lập tức.")
        lines.append("---")
    elif not agents_trace:
        lines.append("*Đang kết nối và phân phối tác vụ tới các subagent...*")
        lines.append("---")
    else:
        for agent_name, agent_data in agents_trace.items():
            meta = AGENT_METADATA.get(agent_name, {
                "title": agent_name,
                "role": "Subagent chuyên biệt",
                "icon": "🤖",
            })
            is_running = (agent_name == active_agent and not is_done)
            a_dur = agent_data.get("duration")
            a_dur_str = f"({a_dur:.2f}s)" if a_dur is not None else ""
            badge = "⏳ Đang xử lý..." if is_running else f"✅ Hoàn thành {a_dur_str}".rstrip()

            lines.append(f"#### {meta['icon']} {meta['title']} — *{badge}*")
            lines.append(f"**Nhiệm vụ:** {meta['role']}")

            tools = agent_data.get("tools", [])
            if tools:
                lines.append("**🛠️ Tools đã kích hoạt:**")
                for t in tools:
                    t_name = t["name"]
                    t_status = "✅" if t.get("done") else "⏳"
                    t_dur = t.get("duration")
                    t_dur_str = f"({t_dur:.2f}s)" if t_dur is not None else ""
                    t_meta = TOOL_METADATA.get(t_name, {
                        "title": t_name,
                        "icon": "⚙️",
                        "input": "Dữ liệu đầu vào của tool",
                        "output": "Kết quả xử lý của tool",
                    })
                    lines.append(f"- {t_meta['icon']} **{t_meta['title']}** {t_status} {t_dur_str}".rstrip())
                    lines.append(f"  - 📥 *Input:* {t_meta['input']}")
                    lines.append(f"  - 📤 *Output:* {t_meta['output']}")

            out = agent_data.get("output", "").strip()
            if out:
                truncated = (out[:240] + "...") if len(out) > 240 else out
                lines.append(f"**📤 Kết quả Subagent:**\n> {truncated}")

            lines.append("---")

    if timeline:
        lines.append("**📜 Nhật ký thực thi (Execution Trace):**")
        for item in timeline[-10:]:
            lines.append(f"- {item}")

    return "\n\n".join(lines)


def create_chatbot(gr):
    """Build a Chatbot using arguments shared by supported Gradio versions."""
    return gr.Chatbot(height=560, label="Conversation")


async def stream_message(
    message: str,
    history: list[dict[str, str]] | None,
    session_id: str,
    orchestrator=None,
) -> AsyncGenerator[tuple[list[dict[str, str]], str, str, str], None]:
    """Stream clean conversational response in chat and real-time execution trace in side panel."""
    import datetime
    import time

    current_history = list(history or [])
    query = str(message or "").strip()
    active_session_id = session_id or new_session_id()

    if not query:
        yield current_history, "", active_session_id, DEFAULT_TRACE_PLACEHOLDER
        return

    start_time = time.perf_counter()
    turn_request_id = active_session_id
    tool_start_times: dict[str, float] = {}
    agent_start_times: dict[str, float] = {}

    current_history.append({"role": "user", "content": query})
    route = "pending"
    answer = ""
    agents_trace: dict[str, dict] = {}
    current_agent: str | None = None
    timeline: list[str] = [f"Nhận yêu cầu: \"{query}\""]

    # Initial pending render
    yield (
        current_history + [{"role": "assistant", "content": "..."}],
        "",
        active_session_id,
        render_side_panel(query, route, agents_trace, current_agent, False, timeline, active_session_id, turn_request_id),
    )

    backend = orchestrator or BackendClient()
    async for event in backend.stream(query, active_session_id):
        event_name = event["event"]
        event_data = event["data"]

        if event_name == "route":
            route = event_data
            route_dur = time.perf_counter() - start_time
            timeline.append(f"Router đã chọn: **{route}** ({route_dur:.2f}s)")
        elif event_name == "agent_start":
            current_agent = event_data
            agent_start_times[current_agent] = time.perf_counter()
            if current_agent not in agents_trace:
                agents_trace[current_agent] = {"tools": [], "output": ""}
            timeline.append(f"Khởi chạy **{current_agent}**")
        elif event_name == "tool_start":
            tool_name = event_data
            tool_start_times[tool_name] = time.perf_counter()
            if current_agent:
                agents_trace[current_agent]["tools"].append({"name": tool_name, "done": False, "duration": None})
            timeline.append(f"Bắt đầu tool `{tool_name}`")
        elif event_name == "tool_end":
            tool_name = event_data
            dur = time.perf_counter() - tool_start_times.get(tool_name, start_time)
            if current_agent:
                for t in reversed(agents_trace[current_agent]["tools"]):
                    if t["name"] == tool_name and not t["done"]:
                        t["done"] = True
                        t["duration"] = dur
                        break
            timeline.append(f"Hoàn thành tool `{tool_name}` ({dur:.2f}s)")
        elif event_name == "agent_end":
            dur = time.perf_counter() - agent_start_times.get(event_data, start_time)
            if event_data in agents_trace:
                agents_trace[event_data]["duration"] = dur
            timeline.append(f"Hoàn tất subagent **{event_data}** ({dur:.2f}s)")
            current_agent = None
        elif event_name == "message":
            answer += event_data
            if current_agent and current_agent in agents_trace:
                agents_trace[current_agent]["output"] += event_data
        elif event_name == "error":
            timeline.append(f"Lỗi: `{event_data}`")
            if not answer:
                answer = f"⚠️ {event_data}"

        trace_md = render_side_panel(
            query,
            route,
            agents_trace,
            current_agent,
            False,
            timeline,
            active_session_id,
            turn_request_id,
            time.perf_counter() - start_time,
        )
        yield (
            current_history + [{"role": "assistant", "content": answer}],
            "",
            active_session_id,
            trace_md,
        )

    if not answer:
        answer = "Dạ Highlands Coffee xin chào bạn! Mình có thể hỗ trợ bạn xem menu, tư vấn đồ uống hoặc đặt món ngay nhé ạ!"

    total_time = time.perf_counter() - start_time
    timeline.append(f"⏱️ Tổng thời gian: **{total_time:.2f}s**")
    trace_md = render_side_panel(
        query,
        route,
        agents_trace,
        None,
        True,
        timeline,
        active_session_id,
        turn_request_id,
        total_time,
    )
    yield (
        current_history + [{"role": "assistant", "content": answer}],
        "",
        active_session_id,
        trace_md,
    )


def create_demo():
    import gradio as gr

    async def respond(message, history, session_id):
        clean_query = str(message or "").strip()
        if not clean_query:
            yield history or [], "", session_id or new_session_id(), DEFAULT_TRACE_PLACEHOLDER
            return

        sess = session_id or new_session_id()
        async for hist, msg, sess, trace in stream_message(clean_query, history, sess):
            yield hist, msg, sess, trace

    theme = gr.themes.Soft(
        primary_hue="rose",
        secondary_hue="stone",
        font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
    )

    custom_css = """
    .trace-container {
        background-color: #faf9f6;
        border: 1px solid #e5e0d8;
        border-radius: 12px;
        padding: 16px;
        max-height: 720px;
        overflow-y: auto;
    }
    """

    with gr.Blocks(title="Highlands Coffee - Multi-Agent Chatbot") as demo:
        gr.HTML("""
        <div style="display: flex; align-items: center; justify-content: space-between; padding: 14px 22px; background: linear-gradient(135deg, #b31217 0%, #800a0e 100%); border-radius: 14px; margin-bottom: 16px; color: white; box-shadow: 0 4px 14px rgba(179,18,23,0.25);">
            <div style="display: flex; align-items: center; gap: 14px;">
                <span style="font-size: 32px;">☕</span>
                <div>
                    <h2 style="margin: 0; font-size: 20px; font-weight: 700; color: white;">Highlands Coffee — Multi-Agent Chatbot</h2>
                    <p style="margin: 0; font-size: 13px; opacity: 0.92; color: #ffe8e8;">Kiến trúc Orchestrator đa tác tử: Local Router Qwen2.5-1.5B + Subagents (Order, Consultant, FAQ, Chitchat) + Graph RAG + VietQR</p>
                </div>
            </div>
            <div>
                <span style="background: rgba(255,255,255,0.22); padding: 5px 12px; border-radius: 20px; font-size: 12px; font-weight: 600;">⚡ SSE Stream + KDS</span>
            </div>
        </div>
        """)

        session_id = gr.State(value=new_session_id)
        announced_payment = gr.State("")

        with gr.Tabs():
            with gr.Tab("💬 Chatbot Đặt Món Highlands Coffee"):
                with gr.Row():
                    # LEFT COLUMN: Clean Chatbot Interface (kept inside Tab 1)
                    with gr.Column(scale=7):
                        chatbot = create_chatbot(gr)
                        with gr.Row():
                            message = gr.Textbox(
                                label="",
                                placeholder="Nhập yêu cầu của bạn (ví dụ: 'Cho 1 ly Freeze Trà Xanh size L và pass wifi nhé')...",
                                lines=1,
                                max_lines=4,
                                scale=8,
                                show_label=False,
                                autofocus=True,
                            )
                            send = gr.Button("Gửi 🚀", variant="primary", scale=2)
                        with gr.Row():
                            new_chat = gr.Button("🗑️ Bắt đầu cuộc trò chuyện mới", variant="secondary", size="sm")

                        gr.Examples(
                            examples=[
                                "Bạn là ai?",
                                "Mình vừa đi tập gym xong, trời nắng nóng, lại bị tiểu đường thì uống gì được quán ơi?",
                                "Bạc Xỉu với Phin Sữa Đá ly nào ngọt hơn?",
                                "Cho tôi 1 Phin Sữa Đá vừa với hỏi pass wifi là gì?",
                                "Cho mình xem full menu đi quán ơi",
                            ],
                            inputs=message,
                            label="💡 Gợi ý câu hỏi thường gặp",
                        )

                    # RIGHT COLUMN: Multi-Agent Execution Monitor (Tools, Subagents, Pipeline)
                    with gr.Column(scale=5):
                        with gr.Column(elem_classes=["trace-container"]):
                            trace_display = gr.Markdown(value=DEFAULT_TRACE_PLACEHOLDER)

            with gr.Tab("📋 Quầy Thu Ngân & Pha Chế (KDS)"):
                gr.Markdown("### 🖥️ Màn hình Quầy Thu Ngân & Pha Chế (Tự động cập nhật mỗi 3 giây)")
                with gr.Row():
                    kds_order_code = gr.Dropdown(
                        label="Chọn đơn hàng cần xử lý",
                        choices=[],
                        value=None,
                        allow_custom_value=True,
                        scale=4,
                    )
                    kds_advance_btn = gr.Button("⚡ Thu tiền / Pha xong", variant="primary", scale=2)
                    kds_cancel_btn = gr.Button("❌ Hủy đơn", variant="stop", scale=1)
                    kds_clear_btn = gr.Button("🧹 Dọn đơn hoàn tất", variant="secondary", scale=2)
                    kds_refresh_btn = gr.Button("🔄 Làm mới", variant="secondary", scale=1)
                kds_action_status = gr.Markdown("")
                kds_board = gr.Markdown("*Đang tải danh sách đơn hàng...*")

            with gr.Tab("📊 Báo Cáo Doanh Thu") as rev_tab:
                gr.Markdown("### 📈 Thống Kê Đơn Hàng & Doanh Thu Theo Ngày")
                with gr.Row():
                    rev_date = gr.Dropdown(
                        label="Chọn ngày xem doanh thu",
                        choices=[],
                        value=None,
                        allow_custom_value=True,
                        scale=4,
                    )
                    rev_refresh_btn = gr.Button("🔄 Xem báo cáo", variant="primary", scale=2)
                rev_report_md = gr.Markdown("*Đang tải báo cáo doanh thu...*")

        # Event handling

        send_event = send.click(
            respond,
            inputs=[message, chatbot, session_id],
            outputs=[chatbot, message, session_id, trace_display],
        )
        message.submit(
            respond,
            inputs=[message, chatbot, session_id],
            outputs=[chatbot, message, session_id, trace_display],
        )

        def _extract_msg_text(content) -> str:
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                return "".join(
                    part.get("text", "") if isinstance(part, dict) else str(part)
                    for part in content
                )
            return str(content or "")

        async def poll_payment_status(history, sid, announced_keys):
            if not sid:
                return gr.update(), gr.update()
            backend_url = os.getenv("MAS_BACKEND_URL", "http://127.0.0.1:8000/chat")
            status_url = backend_url.rsplit("/", 1)[0] + f"/payment/status/{sid}"
            data = None
            try:
                import httpx
                async with httpx.AsyncClient(timeout=1.5) as http_client:
                    resp = await http_client.get(status_url)
                    if resp.status_code == 200:
                        data = resp.json()
            except Exception:
                try:
                    from mas_fnb.serving.api import payment_status
                    data = payment_status(sid)
                except Exception:
                    data = None

            if not data:
                return gr.update(), gr.update()

            order_code = data.get("order_code", "")
            seen_keys = {k for k in str(announced_keys or "").split(",") if k}
            updated = list(history or [])
            changed = False

            def _append_once(key: str, msg_text: str) -> None:
                nonlocal changed
                if not msg_text or key in seen_keys:
                    return
                seen_keys.add(key)
                if not any(
                    m.get("role") == "assistant" and msg_text.strip() in _extract_msg_text(m.get("content", ""))
                    for m in updated
                ):
                    updated.append({"role": "assistant", "content": msg_text})
                    changed = True

            notifications = data.get("notifications")
            if isinstance(notifications, list):
                for note in notifications:
                    _append_once(str(note.get("key", "")), str(note.get("message", "")))
            else:
                if data.get("payment_status") == "PAID":
                    confirm_msg = data.get("confirmation_message", "")
                    _append_once(f"paid:{sid}:{order_code or confirm_msg}", confirm_msg)

                if data.get("kitchen_status") == "COMPLETED":
                    ready_msg = data.get("ready_message", "")
                    _append_once(f"ready:{sid}:{order_code}", ready_msg)

            new_keys_str = ",".join(sorted(seen_keys))
            if changed:
                return updated, new_keys_str
            if new_keys_str != (announced_keys or ""):
                return gr.update(), new_keys_str
            return gr.update(), gr.update()

        def _format_kds_board(orders: list[dict]) -> str:
            if not orders:
                return "☕ *Chưa có đơn hàng nào được chốt từ Chatbot.*"
            pm_labels = {"bank_transfer": "🏦 Chuyển khoản QR", "cash": "💵 Tiền mặt tại quầy", "card": "💳 Quẹt thẻ POS"}
            groups = [
                ("PENDING_PAYMENT", "🟡 CHỜ THU TIỀN / CHỜ QUÉT QR"),
                ("PREPARING", "🔵 ĐANG PHA CHẾ (ĐÃ THANH TOÁN)"),
                ("COMPLETED", "🟢 HOÀN TẤT"),
            ]
            sections = []
            for status_key, title in groups:
                matched = [o for o in orders if o.get("kitchen_status") == status_key]
                if not matched:
                    continue
                lines = [f"#### {title} ({len(matched)})"]
                for o in matched[:10]:
                    pm = pm_labels.get(o.get("payment_method", ""), "💳 Khác")
                    items_str = ", ".join(
                        f"**{it.get('quantity', 1)}x {it.get('name')} ({it.get('size')})**"
                        + (f" *[{it.get('note')}]*" if it.get("note") else "")
                        for it in o.get("items", [])
                    )
                    lines.append(
                        f"- **`{o['order_code']}`** — **{o['amount']:,} VND** | {pm}\n"
                        f"  - Món: {items_str}"
                    )
                sections.append("\n".join(lines))
            return "\n\n---\n\n".join(sections) if sections else "☕ *Chưa có đơn hàng nào.*"

        async def fetch_kds_data():
            backend_url = os.getenv("MAS_BACKEND_URL", "http://127.0.0.1:8000/chat")
            orders_url = backend_url.rsplit("/", 1)[0] + "/kitchen/orders"
            data = None
            try:
                import httpx
                async with httpx.AsyncClient(timeout=1.5) as http_client:
                    resp = await http_client.get(orders_url)
                    if resp.status_code == 200:
                        data = resp.json()
            except Exception:
                try:
                    from mas_fnb.serving.api import list_kitchen_orders
                    data = list_kitchen_orders()
                except Exception:
                    data = None
            orders = (data or {}).get("orders", [])
            def _label_for(o: dict) -> str:
                ks = o.get("kitchen_status", "")
                if ks == "PENDING_PAYMENT":
                    return "Chờ quét QR (Tự động)" if o.get("payment_method") == "bank_transfer" else "Chờ thu tiền/thẻ"
                if ks == "PREPARING":
                    return "Đang pha chế"
                return "Hoàn tất"

            choices = [
                f"{o['order_code']} | {o['amount']:,} VND | {_label_for(o)}"
                for o in orders
                if o.get("kitchen_status") != "COMPLETED"
            ]
            return _format_kds_board(orders), gr.update(choices=choices)

        async def advance_kds_order(code: str):
            clean = str(code or "").split("|")[0].strip().upper()
            if not clean:
                board, dd = await fetch_kds_data()
                return "⚠️ Vui lòng chọn một đơn hàng trong danh sách.", board, dd
            backend_url = os.getenv("MAS_BACKEND_URL", "http://127.0.0.1:8000/chat")
            adv_url = backend_url.rsplit("/", 1)[0] + f"/kitchen/orders/{clean}/advance"
            msg = ""
            try:
                import httpx
                async with httpx.AsyncClient(timeout=2.0) as http_client:
                    resp = await http_client.post(adv_url)
                    if resp.status_code == 200:
                        res = resp.json()
                        msg = f"✅ Đã cập nhật đơn **`{clean}`** $\\rightarrow$ **{res.get('kitchen_status')}**"
                    elif resp.status_code == 400:
                        detail = resp.json().get("detail", "Không thể xác nhận thủ công đơn QR chưa thanh toán.")
                        msg = f"🚫 {detail}"
                    else:
                        msg = f"⚠️ Không tìm thấy mã đơn **`{clean}`**"
            except Exception:
                try:
                    from mas_fnb.serving.api import advance_kitchen_order
                    res = advance_kitchen_order(clean)
                    msg = f"✅ Đã cập nhật đơn **`{clean}`** $\\rightarrow$ **{res.get('kitchen_status')}**"
                except Exception as exc:
                    msg = f"🚫 {getattr(exc, 'detail', str(exc))}"
            board, dd = await fetch_kds_data()
            return msg, board, dd

        async def cancel_kds_order(code: str):
            clean = str(code or "").split("|")[0].strip().upper()
            if not clean:
                board, dd = await fetch_kds_data()
                return "⚠️ Vui lòng chọn một đơn hàng trong danh sách.", board, dd
            backend_url = os.getenv("MAS_BACKEND_URL", "http://127.0.0.1:8000/chat")
            cancel_url = backend_url.rsplit("/", 1)[0] + f"/kitchen/orders/{clean}/cancel"
            msg = ""
            try:
                import httpx
                async with httpx.AsyncClient(timeout=2.0) as http_client:
                    resp = await http_client.post(cancel_url)
                    if resp.status_code == 200:
                        msg = f"🗑️ Đã hủy đơn **`{clean}`** thành công."
                    else:
                        msg = f"⚠️ Không tìm thấy mã đơn **`{clean}`**"
            except Exception:
                try:
                    from mas_fnb.serving.api import cancel_kitchen_order
                    cancel_kitchen_order(clean)
                    msg = f"🗑️ Đã hủy đơn **`{clean}`** thành công."
                except Exception as exc:
                    msg = f"⚠️ Lỗi hủy đơn `{clean}`: {exc}"
            board, dd = await fetch_kds_data()
            return msg, board, dd

        async def clear_completed_kds():
            backend_url = os.getenv("MAS_BACKEND_URL", "http://127.0.0.1:8000/chat")
            clear_url = backend_url.rsplit("/", 1)[0] + "/kitchen/orders/clear-completed"
            cleared = 0
            try:
                import httpx
                async with httpx.AsyncClient(timeout=2.0) as http_client:
                    resp = await http_client.post(clear_url)
                    if resp.status_code == 200:
                        cleared = int(resp.json().get("cleared", 0))
            except Exception:
                try:
                    from mas_fnb.serving.api import clear_completed_kitchen_orders
                    cleared = int(clear_completed_kitchen_orders().get("cleared", 0))
                except Exception:
                    cleared = 0
            board, dd = await fetch_kds_data()
            note = f"🧹 Đã dọn **{cleared}** đơn hoàn tất khỏi bảng KDS (dữ liệu doanh thu vẫn được giữ nguyên trong tab Báo Cáo)."
            return note, board, dd

        def _format_revenue_report(report: dict, preserve_value: bool = False) -> tuple[str, dict]:
            from datetime import datetime, timedelta

            today_str = datetime.now().strftime("%Y-%m-%d")
            yesterday_str = (datetime.now() - timedelta(days=1)).strftime("%Y-%m-%d")

            def _date_label(d: str) -> str:
                if d == today_str:
                    return f"{d} (Hôm nay)"
                if d == yesterday_str:
                    return f"{d} (Hôm qua)"
                return d

            sel_date = str(report.get("date") or today_str)
            avail = list(report.get("available_dates") or [today_str, yesterday_str])
            choices = [_date_label(d) for d in avail]
            dd_update = gr.update(choices=choices) if preserve_value else gr.update(choices=choices, value=_date_label(sel_date))

            total_orders = int(report.get("total_orders", 0) or 0)
            total_items = int(report.get("total_items", 0) or 0)
            total_rev = int(report.get("total_revenue_vnd", 0) or 0)
            pm_map = report.get("by_payment_method") or {}
            pm_labels = {
                "bank_transfer": "🏦 Chuyển khoản QR",
                "cash": "💵 Tiền mặt",
                "card": "💳 Quẹt thẻ",
            }
            pm_parts = [
                f"{pm_labels.get(k, k)}: **{int(v.get('orders', 0))}** đơn ({int(v.get('revenue_vnd', 0)):,} VND)"
                for k, v in pm_map.items()
            ]
            lines = [
                f"### 📅 Báo Cáo Ngày `{_date_label(sel_date)}`",
                f"- **Tổng đơn đã thanh toán:** `{total_orders}` đơn",
                f"- **Tổng số ly / món bán ra:** `{total_items}` món",
                f"- **Tổng doanh thu:** **`{total_rev:,} VND`**",
            ]
            if pm_parts:
                lines.append("- **Theo hình thức thanh toán:** " + " | ".join(pm_parts))

            by_item = report.get("by_item") or []
            if by_item:
                lines.append("\n#### ☕ Thống kê từng món đã bán")
                lines.append("| Tên món | Số lượng | Doanh thu |")
                lines.append("|---|---:|---:|")
                for item in by_item:
                    lines.append(f"| {item.get('name')} | {int(item.get('quantity', 0))} | {int(item.get('revenue_vnd', 0)):,} VND |")

            orders = report.get("orders") or []
            if orders:
                lines.append(f"\n#### 🧾 Chi tiết {len(orders)} đơn hàng đã thu tiền")
                for o in orders:
                    pm = pm_labels.get(str(o.get("payment_method", "")), "💳 Khác")
                    items_str = ", ".join(
                        f"{int(it.get('quantity', 1))}x {it.get('name')} ({it.get('size')})"
                        for it in o.get("items", [])
                    )
                    lines.append(
                        f"- `{o.get('time_str', '--:--')}` | **`{o.get('order_code')}`** — **{int(o.get('amount', 0)):,} VND** ({pm}): {items_str}"
                    )
            else:
                lines.append("\n*Chưa có đơn hàng nào đã thanh toán trong ngày này.*")
            return "\n".join(lines), dd_update

        async def fetch_revenue_data(selected_label: str | None = None):
            parts = str(selected_label or "").strip().split()
            clean_date = parts[0] if parts else None
            backend_url = os.getenv("MAS_BACKEND_URL", "http://127.0.0.1:8000/chat")
            rev_url = backend_url.rsplit("/", 1)[0] + "/kitchen/revenue"
            params = {"date": clean_date} if clean_date else {}
            data = None
            try:
                import httpx
                async with httpx.AsyncClient(timeout=2.0) as http_client:
                    resp = await http_client.get(rev_url, params=params)
                    if resp.status_code == 200:
                        data = resp.json()
            except Exception:
                data = None
            if data is None:
                try:
                    from mas_fnb.serving.api import get_kitchen_revenue
                    data = get_kitchen_revenue(clean_date)
                except Exception:
                    data = None
            return _format_revenue_report(data or {}, preserve_value=bool(clean_date))

        async def load_initial_revenue():
            return await fetch_revenue_data(None)

        kds_advance_btn.click(advance_kds_order, inputs=[kds_order_code], outputs=[kds_action_status, kds_board, kds_order_code])
        kds_cancel_btn.click(cancel_kds_order, inputs=[kds_order_code], outputs=[kds_action_status, kds_board, kds_order_code])
        kds_clear_btn.click(clear_completed_kds, outputs=[kds_action_status, kds_board, kds_order_code])
        kds_refresh_btn.click(fetch_kds_data, outputs=[kds_board, kds_order_code])

        rev_refresh_btn.click(fetch_revenue_data, inputs=[rev_date], outputs=[rev_report_md, rev_date])
        rev_date.change(fetch_revenue_data, inputs=[rev_date], outputs=[rev_report_md, rev_date])
        rev_tab.select(fetch_revenue_data, inputs=[rev_date], outputs=[rev_report_md, rev_date])

        payment_timer = gr.Timer(value=3.0)
        payment_timer.tick(
            poll_payment_status,
            inputs=[chatbot, session_id, announced_payment],
            outputs=[chatbot, announced_payment],
        )
        payment_timer.tick(fetch_kds_data, outputs=[kds_board, kds_order_code])

        new_chat.click(
            lambda: ([], "", new_session_id(), "", DEFAULT_TRACE_PLACEHOLDER),
            outputs=[chatbot, message, session_id, announced_payment, trace_display],
            cancels=[send_event],
        )
        demo.load(
            lambda: (new_session_id(), ""),
            outputs=[session_id, announced_payment],
        )
        demo.load(load_initial_revenue, outputs=[rev_report_md, rev_date])

    demo.custom_launch_kwargs = {
        "theme": theme,
        "css": custom_css,
    }
    return demo


def launch_demo(share: bool | None = None):
    demo = create_demo()
    launch_kwargs = dict(getattr(demo, "custom_launch_kwargs", {}))
    server_name = os.getenv("GRADIO_SERVER_NAME", "0.0.0.0" if os.getenv("IN_DOCKER") else "127.0.0.1")
    server_port = int(os.getenv("GRADIO_SERVER_PORT", "7860"))
    if share is None:
        share_env = os.getenv("GRADIO_SHARE", "false").strip().lower()
        share = share_env in {"true", "1", "yes"}
    demo.launch(server_name=server_name, server_port=server_port, share=share, **launch_kwargs)


if __name__ == "__main__":
    launch_demo()

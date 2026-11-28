# 🗺️ SƠ ĐỒ PIPELINE TỔNG QUÁT HỆ THỐNG MULTI-AGENT F&B (MAS-LLM-FNB)

> **Mục tiêu**: Mô tả trực quan, dạng khối hộp toàn bộ hành trình của một câu hỏi (User Query) từ khi người dùng nhập vào giao diện cho đến khi nhận được văn bản phản hồi và âm thanh giọng nói (TTS).

---

## 1. Sơ đồ Khối Tổng Quát (High-Level Architecture Pipeline)

```mermaid
flowchart TD
    %% Định nghĩa phong cách các khối
    classDef client fill:#E3F2FD,stroke:#1565C0,stroke-width:2px,color:#0D47A1;
    classDef gateway fill:#E8F5E9,stroke:#2E7D32,stroke-width:2px,color:#1B5E20;
    classDef router fill:#FFF3E0,stroke:#EF6C00,stroke-width:2px,color:#E65100;
    classDef agent fill:#F3E5F5,stroke:#7B1FA2,stroke-width:2px,color:#4A148C;
    classDef rag fill:#E0F7FA,stroke:#00838F,stroke-width:2px,color:#006064;
    classDef llm fill:#FFF8E1,stroke:#F57F17,stroke-width:2px,color:#F57F17;
    classDef stream fill:#FCE4EC,stroke:#C2185B,stroke-width:2px,color:#880E4F;
    classDef memory fill:#EFEBE9,stroke:#4E342E,stroke-width:2px,color:#3E2723;

    %% KHỐI 1: NGƯỜI DÙNG & GIAO DIỆN
    subgraph K1 ["📱 1. CLIENT & TƯƠNG TÁC"]
        UI["🖥️ Gradio Web UI / Mobile Client
        • Nhập Text / Giọng nói
        • Hiển thị Streaming Chat
        • Monitor Timeline & Trạng thái tác tử"]:::client
    end

    %% KHỐI 2: CỔNG API & CACHE THÔNG MINH
    subgraph K2 ["🚪 2. API GATEWAY & SEMANTIC CACHE"]
        API["⚡ FastAPI Gateway (/chat)
        • Quản lý kết nối Server-Sent Events (SSE)
        • Điều phối phiên session_id"]:::gateway
        CACHE{"🧠 Semantic Cache
        (Ngưỡng Sim >= 0.92)"}:::gateway
    end

    %% KHỐI 3: PHÂN LOẠI & ĐIỀU PHỐI (ROUTER)
    subgraph K3 ["🧭 3. ORCHESTRATOR & ROUTER AGENT"]
        QUEUE["📥 Request Queue & Session Loader
        (Tải lịch sử chat & giỏ hàng hiện tại)"]:::memory
        ROUTER["🎯 Router Agent (Qwen-0.5B GGUF)
        • Phân tích ý định (Intent Classification)
        • Bóc tách câu đa mục tiêu (Multi-intent Splitting)"]:::router
    end

    %% KHỐI 4: CÁC SUBAGENT CHUYÊN BIỆT
    subgraph K4 ["🤖 4. SPECIALIZED SUBAGENTS"]
        ORDER_AG["🛒 OrderAgent
        • Đặt món, chọn size (S/M/L)
        • Thêm/bớt giỏ hàng
        • Tính tiền & chốt bill"]:::agent
        CONSULT_AG["💡 ConsultantAgent
        • Tư vấn món theo thời tiết/sở thích
        • Gợi ý món ăn kèm (Upsell)"]:::agent
        FAQ_AG["ℹ️ FAQAgent
        • Giải đáp Wi-Fi, giờ mở cửa
        • Chính sách thanh toán, gửi xe"]:::agent
        DIRECT_AG["⚡ Direct Handler
        • Chào hỏi, cảm ơn thông thường"]:::agent
    end

    %% KHỐI 5: TRUY XUẤT TRI THỨC (RETRIEVAL & TOOLS)
    subgraph K5 ["🕸️ 5. RETRIEVAL & KNOWLEDGE TOOLS"]
        MENU_TOOL["📋 Menu Repository
        • 28 món Highlands Coffee
        • Bảng giá niêm yết theo size"]:::rag
        GRAPH_RAG["🕸️ Hybrid Graph-RAG Retriever
        • BM25 Keyword Search
        • NetworkX Knowledge Graph
        • Bộ lọc thời tiết (Nắng/Lạnh)"]:::rag
    end

    %% KHỐI 6: SINH NGÔN NGỮ (LLM GENERATION)
    subgraph K6 ["✨ 6. LLM REASONING"]
        GEMINI["🌟 Gemini 2.5 Flash
        (Multi-model Fallback: 2.5 -> 2.0 -> 1.5)
        • Ghép System Prompt + Tri thức quán + Hội thoại
        • Sinh câu trả lời tự nhiên theo phong cách F&B"]:::llm
    end

    %% KHỐI 7: STREAMING & ÂM THANH (TTS)
    subgraph K7 ["🔊 7. STREAMING & TEXT-TO-SPEECH"]
        STREAM_BUF["✂️ ClauseStreamBuffer
        • Gom token, ngắt câu theo [. , ? ! \\n]
        • Phát SSE event: message (từng chữ)
        • Phát SSE event: clause (từng câu)"]:::stream
        TTS_ENGINE["🎙️ Voice Synthesis (TTS)
        • Web Speech API (0ms Latency) HOẶC
        • Edge-TTS Hoài My Neural (Giọng studio)"]:::stream
    end

    %% LIÊN KẾT LUỒNG DỮ LIỆU
    UI -->|"1. Gửi câu hỏi"| API
    API -->|"2. Kiểm tra cache"| CACHE
    
    %% Nhánh Cache Hit
    CACHE -->|"⚡ Cache Hit (0.19ms)"| STREAM_BUF

    %% Nhánh Cache Miss
    CACHE -->|"❌ Cache Miss"| QUEUE
    QUEUE -->|"3. Gửi câu hỏi & lịch sử"| ROUTER

    %% Phân nhánh Router
    ROUTER -->|"Ý định: Đặt món"| ORDER_AG
    ROUTER -->|"Ý định: Tư vấn"| CONSULT_AG
    ROUTER -->|"Ý định: Hỏi thông tin"| FAQ_AG
    ROUTER -->|"Ý định: Chào hỏi"| DIRECT_AG

    %% Tương tác Tool & RAG
    ORDER_AG <-->|"Tra cứu món, size, giá"| MENU_TOOL
    CONSULT_AG <-->|"Tra cứu quan hệ món & thời tiết"| GRAPH_RAG
    FAQ_AG <-->|"Tra cứu tiện ích quán"| GRAPH_RAG

    %% Gọi LLM
    CONSULT_AG -->|"Ngữ cảnh chuẩn xác"| GEMINI
    FAQ_AG -->|"Tri thức thực tế"| GEMINI

    %% Trả về luồng Token
    GEMINI -->|"Token stream"| STREAM_BUF
    ORDER_AG -->|"Câu xác nhận giỏ hàng"| STREAM_BUF
    DIRECT_AG -->|"Lời chào tức thì"| STREAM_BUF

    %% Trả về người dùng
    STREAM_BUF -->|"SSE event: message & trace"| UI
    STREAM_BUF -->|"SSE event: clause (gối đầu)"| TTS_ENGINE
    TTS_ENGINE -->|"Phát âm thanh qua loa"| UI
```

---

## 2. Bóc Tách Chi Tiết 7 Khối Chức Năng

| Khối | Thành phần chính | File mã nguồn | Chức năng & Xử lý cốt lõi | Input / Output |
| :--- | :--- | :--- | :--- | :--- |
| **Khối 1: Client** | Web UI / Monitor Panel | [`src/mas_fnb/serving/gradio_app.py`](file:///d:/Project/Multi_agent/mas-llm-fnb/src/mas_fnb/serving/gradio_app.py) | • Giao diện 2 cột: Chatbot bên trái, Execution Monitor bên phải.<br>• Nhận diện sự kiện SSE và cập nhật trực tiếp. | **In:** Người dùng gõ text/chọn mẫu.<br>**Out:** Gửi HTTP POST tới `/chat`. |
| **Khối 2: Gateway & Cache** | FastAPI & SemanticCache | [`src/mas_fnb/serving/api.py`](file:///d:/Project/Multi_agent/mas-llm-fnb/src/mas_fnb/serving/api.py)<br>[`src/mas_fnb/serving/semantic_cache.py`](file:///d:/Project/Multi_agent/mas-llm-fnb/src/mas_fnb/serving/semantic_cache.py) | • Kiểm tra Exact MD5 Hash (0.01ms).<br>• Kiểm tra Vector Cosine Similarity (ngưỡng 0.92).<br>• Nếu Hit: Trả ngay câu trả lời đã lưu, bỏ qua toàn bộ LLM. | **In:** `{query, session_id}`.<br>**Out:** Stream SSE sự kiện hoặc chuyển tiếp sang Orchestrator. |
| **Khối 3: Router Agent** | Qwen-0.5B GGUF Model | [`src/mas_fnb/router/router_agent.py`](file:///d:/Project/Multi_agent/mas-llm-fnb/src/mas_fnb/router/router_agent.py) | • Chạy mô hình lượng tử hoá GGUF siêu nhẹ trên local CPU.<br>• Phân loại 4 nhóm: `order`, `consultant`, `faq`, `ignore`.<br>• Bóc tách câu ghép đa ý định thành các tác vụ độc lập. | **In:** Query thô của khách.<br>**Out:** Danh sách Action kèm sub-query tương ứng. |
| **Khối 4: Specialized Subagents** | Order, Consultant, FAQ Agents | [`src/mas_fnb/agents/order/agent.py`](file:///d:/Project/Multi_agent/mas-llm-fnb/src/mas_fnb/agents/order/agent.py)<br>[`src/mas_fnb/agents/consultant.py`](file:///d:/Project/Multi_agent/mas-llm-fnb/src/mas_fnb/agents/consultant.py)<br>[`src/mas_fnb/agents/faq.py`](file:///d:/Project/Multi_agent/mas-llm-fnb/src/mas_fnb/agents/faq.py) | • **OrderAgent**: Validate tên món, size (S/M/L), tính tổng bill.<br>• **ConsultantAgent**: Gợi ý đồ uống theo thời tiết/khẩu vị và gợi ý món ăn kèm.<br>• **FAQAgent**: Trả lời chính sách quán (wifi, thanh toán, giờ mở). | **In:** Sub-query + Conversation Context + Giỏ hàng.<br>**Out:** Token stream hoặc cập nhật giỏ hàng. |
| **Khối 5: Retrieval & Graph RAG** | BM25 + Knowledge Graph | [`src/mas_fnb/retrieval/hybrid_retriever.py`](file:///d:/Project/Multi_agent/mas-llm-fnb/src/mas_fnb/retrieval/hybrid_retriever.py)<br>[`src/mas_fnb/graph/models.py`](file:///d:/Project/Multi_agent/mas-llm-fnb/src/mas_fnb/graph/models.py) | • Truy xuất đồ thị tri thức NetworkX (món, danh mục, hương vị, tiện ích).<br>• BM25 lọc tài liệu FAQ.<br>• Bộ lọc tăng trọng số thông minh: Trời nắng boost Trà/Freeze (+16.0), giảm ưu tiên cà phê đặc. | **In:** Từ khóa tìm kiếm.<br>**Out:** Đoạn Context tri thức thực tế (Ground-truth facts). |
| **Khối 6: LLM Generation** | Gemini 2.5 Flash | [`src/mas_fnb/agents/base.py`](file:///d:/Project/Multi_agent/mas-llm-fnb/src/mas_fnb/agents/base.py) | • Kết hợp Context chuẩn xác từ RAG với System Prompt đóng vai nhân viên Highlands.<br>• Cơ chế chịu lỗi Fallback: `gemini-2.5-flash` ➔ `gemini-2.0-flash` ➔ `gemini-1.5-flash`. | **In:** Prompt hoàn chỉnh.<br>**Out:** Luồng token phản hồi tự nhiên. |
| **Khối 7: Streaming Buffer & TTS** | ClauseStreamer & TTS Engine | [`src/mas_fnb/serving/clause_streamer.py`](file:///d:/Project/Multi_agent/mas-llm-fnb/src/mas_fnb/serving/clause_streamer.py)<br>[`src/mas_fnb/serving/tts_service.py`](file:///d:/Project/Multi_agent/mas-llm-fnb/src/mas_fnb/serving/tts_service.py) | • Nhận luồng token từ LLM, gom thành các mệnh đề hoàn chỉnh theo dấu câu.<br>• Bắn SSE `event: message` cho màn hình hiển thị chữ gõ.<br>• Bắn SSE `event: clause` cho module âm thanh đọc gối đầu (không cần đợi hết đoạn). | **In:** Luồng token dồn dập.<br>**Out:** SSE Stream (UI) + Sóng âm thanh giọng đọc (Audio). |

---

## 3. Hành Trình 1 Câu Hỏi Thực Tế: "Trời nắng quá có món gì mát không, cho 1 ly size L và pass wifi nhé"

Dưới đây là sơ đồ tuần tự biểu diễn chính xác các bước xử lý khi khách hàng gửi câu hỏi phức tạp kết hợp cả 3 ý định (**Tư vấn + Đặt món + Hỏi FAQ**):

```mermaid
sequenceDiagram
    autonumber
    actor Khach as 👤 Khách hàng
    participant UI as 🖥️ Gradio UI
    participant API as 🚪 FastAPI (/chat)
    participant Cache as 🧠 SemanticCache
    participant Router as 🎯 RouterAgent (GGUF)
    participant Consult as 💡 ConsultantAgent
    participant Order as ☕ OrderAgent
    participant FAQ as ℹ️ FAQAgent
    participant RAG as 🕸️ GraphRetriever
    participant LLM as ✨ Gemini 2.5 Flash
    participant Buf as ✂️ ClauseStreamer
    participant TTS as 🔊 Audio / TTS

    Khach->>UI: Nhập câu hỏi & Nhấn Gửi
    UI->>API: POST /chat {query: "...", session_id: "req-1"}
    API->>Cache: Kiểm tra câu hỏi tương tự trong Cache?
    Cache-->>API: Cache Miss (Câu hỏi phức tạp chưa từng có)

    API->>Router: Phân tích và bóc tách câu hỏi
    Note over Router: GGUF Model nhận diện 3 hành động:<br/>1. consultant ("Trời nắng quá có món gì mát không")<br/>2. order ("cho 1 ly size L")<br/>3. faq ("pass wifi nhé")
    Router-->>API: Trả về kế hoạch thực thi 3 Subagent

    par Nhánh 1: Tư vấn đồ uống
        API->>Consult: Thực thi truy vấn thời tiết nắng nóng
        Consult->>RAG: context_for("Trời nắng quá có món gì mát không")
        RAG-->>Consult: Boost Trà Đào, Freeze Trà Xanh (+16.0 điểm)
        Consult->>LLM: Sinh câu tư vấn đồ uống thanh mát
        LLM-->>Buf: Stream token tư vấn...
    and Nhánh 2: Đặt món vào giỏ
        API->>Order: Thêm món size L vào giỏ
        Order-->>Buf: "Dạ em đã thêm 1 ly Freeze Trà Xanh (L) vào giỏ hàng..."
    and Nhánh 3: Tra cứu Wi-Fi
        API->>FAQ: Tra cứu thông tin Wi-Fi
        FAQ->>RAG: context_for("pass wifi")
        RAG-->>FAQ: Fact: SSID="Highlands Coffee", Pass="highlands2026"
        FAQ->>LLM: Sinh câu trả lời Wi-Fi
        LLM-->>Buf: Stream token Wi-Fi...
    end

    Note over Buf: Gom các token thành từng câu/mệnh đề hoàn chỉnh
    Buf->>UI: SSE event: message (Chữ hiện dần trên màn hình)
    Buf->>TTS: SSE event: clause (Câu 1 hoàn chỉnh)
    TTS-->>Khach: 🔊 Loa phát câu 1 NGAY LẬP TỨC trong khi câu 2 đang sinh!
    Buf->>UI: SSE event: done [DONE] (Kết thúc lượt chat)
```

---

## 4. Cơ Chế Giải Quyết Độ Trễ Âm Thanh (TTS Pipelining vs Batch)

```mermaid
flowchart LR
    subgraph Cu ["❌ CÁCH CŨ (BATCH TTS - BỊ TRỄ 6-8 GIÂY)"]
        direction TB
        A1["LLM sinh câu 1 (1.5s)"] --> A2["LLM sinh câu 2 (1.5s)"]
        A2 --> A3["LLM sinh câu 3 (1.5s)"]
        A3 --> A4["Chờ gọi Cloud TTS cả đoạn dài (2.5s)"]
        A4 --> A5["🔊 BẮT ĐẦU PHÁT ÂM THANH (Sau 7.0s!)"]
    end

    subgraph Moi ["✅ CÁCH MỚI (PIPELINED STREAMING - CHỈ TRỄ < 0.5s)"]
        direction TB
        B1["LLM sinh xong Câu 1 (0.6s)"] --> B2["Cắt câu qua ClauseBuffer"]
        B2 --> B3["🔊 PHÁT NGAY CÂU 1 (< 1.0s)"]
        B3 -.->|"Vừa phát vừa gối đầu"| B4["LLM đang sinh tiếp Câu 2 & Câu 3..."]
    end
```

### 3 nguyên tắc tối ưu độ trễ âm thanh:
1. **Sentence-level Pipelining**: Ngay khi dấu chấm/phẩy đầu tiên xuất hiện (khoảng 6-8 từ), kích hoạt đọc ngay câu 1 thay vì chờ sinh xong cả bài.
2. **Web Speech API trên Browser**: Dùng engine âm thanh native của trình duyệt (Chrome/Edge Speech Synthesis) với độ trễ **0ms round-trip** (không mất thời gian tải file mp3 từ cloud).
3. **Barista-style Prompting**: Yêu cầu LLM trả lời ngắn gọn, thân thiện (1-2 câu súc tích), không viết văn dài dòng khiến khách phải đợi.


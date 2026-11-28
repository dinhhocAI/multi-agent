# ☕ Highlands Coffee - Multi-Agent System (MAS-LLM-FNB)
> **Tài liệu bối cảnh toàn diện cho AI Assistant / Pair Programmer (Master Context Primer).**
> Khi bắt đầu một phiên làm việc mới (new conversation), AI chỉ cần đọc duy nhất tài liệu này để nắm toàn bộ cấu trúc mã nguồn, luồng xử lý, schemas và quy tắc vận hành mà **không cần quét lại từng file source code**, giúp tiết kiệm tối đa token và thời gian khởi động.

---

## 1. 📌 Tổng quan dự án & Tech Stack

Hệ thống **Multi-Agent System (MAS)** cho chuỗi F&B **Highlands Coffee**, phục vụ khách hàng đa ngôn ngữ (Tiếng Việt, Tiếng Anh, Pha trộn Vinglish).
- **Mục tiêu**: 
  - Xử lý tin nhắn đa ý định (**Multi-Intent**: vừa chào hỏi, vừa xin pass wifi, vừa gọi món và nhờ tư vấn trong 1 câu).
  - Phản hồi cực nhanh: Router phân loại < 100ms, Semantic Cache trả lời ngay lập tức (< 1ms khi trùng khớp), Streaming SSE từng token/clause.
  - Tích hợp giọng nói AI (Text-to-Speech): Web Speech API tức thì (0s delay) và Edge-TTS (giọng Hoài My).
- **Tech Stack chính**:
  - **Ngôn ngữ & Runtime**: Python 3.12+, Conda environment `mas_fnb`.
  - **Router LLM**: `Qwen2.5-1.5B-Instruct` (Quantized GGUF Q4_K_M) chạy qua `llama-cpp-python` (có fallback tự động bằng rules/regex nếu không có file GGUF hoặc GPU).
  - **Generative LLM**: Google Gemini API (`models/gemini-2.5-flash`, fallback tự động sang `gemini-1.5-flash` / OpenRouter).
  - **Backend Server**: FastAPI, Uvicorn, Server-Sent Events (SSE) Streaming.
  - **Frontend UI**: Gradio 6+ thiết kế 2 cột: Chatbot & Audio bên trái, Multi-Agent Execution Monitor bên phải.
  - **Knowledge & Retrieval**: Hybrid Graph-RAG (NetworkX In-memory / Neo4j Graph + BM25 keyword matching + diskcache-backed embedding cosine similarity).
  - **Text-to-Speech**: Browser Web Speech API (`SpeechSynthesis`) + Microsoft Edge-TTS (`vi-VN-HoaiMyNeural`).

---

## 2. 📂 Bản đồ chi tiết mã nguồn (Codebase File Map)

```
mas-llm-fnb/
├── main.py                               # Entrypoint Backend API (chạy FastAPI tại cổng 8000)
├── Dockerfile / docker-compose.yml       # Cấu hình container hóa toàn bộ hệ thống
├── requirements.txt / pyproject.toml     # Danh sách thư viện và cấu hình dự án
├── .env / .env.example                   # Biến môi trường (API keys, cổng, ngưỡng cache)
│
├── data/
│   ├── raw/
│   │   ├── menu.csv                      # Dữ liệu 28 món Highlands Coffee (tên, size S/M/L, đơn giá)
│   │   └── faq.csv                       # Dữ liệu giải đáp thắc mắc (wifi, gửi xe, giờ mở cửa, thanh toán)
│   └── sessions/                         # Thư mục lưu trạng thái hội thoại và giỏ hàng theo session_id (JSON)
│
├── models/
│   └── model_router_gguf/                # Trọng số Router Qwen2.5-1.5B GGUF
│
├── src/mas_fnb/                          # SOURCE CODE CHÍNH
│   ├── config.py                         # Cấu hình đường dẫn, API Key, ngưỡng Semantic Cache & Rerank
│   │
│   ├── router/
│   │   └── router_agent.py               # RouterAgent: Phân tích đa ý định, tách segments và xác định actions
│   │
│   ├── orchestrator/
│   │   ├── agent_orchestrator.py         # AgentOrchestrator: Điều phối Router -> Sub-Agents song song/tuần tự
│   │   ├── request_queue.py              # RequestQueue: Hàng đợi xử lý concurrency và giới hạn tải LLM
│   │   └── turn_logger.py                # TurnLogger: Ghi log chi tiết từng lượt chat vào logs/YYYY-MM-DD/
│   │
│   ├── agents/
│   │   ├── base.py                       # BaseSubAgent: Lớp cơ sở phát event (tool_start, tool_end, message)
│   │   ├── prompts.py                    # Toàn bộ System Prompts (Router, Order, FAQ, Consultant)
│   │   ├── consultant.py                 # ConsultantAgent: Tư vấn món theo sở thích, thời tiết, gợi ý món kèm
│   │   ├── faq.py                        # FAQAgent: Trả lời tiện ích, chính sách cửa hàng từ Hybrid Knowledge
│   │   └── order/
│   │       ├── agent.py                  # OrderAgent: LLM bóc tách entity thêm/bớt món, size, số lượng
│   │       ├── service.py                # OrderService: Quản lý giỏ hàng in-memory, xác thực size, tính tiền VND
│   │       └── schema.py                 # Pydantic schemas: OrderRequest, OrderItem, Cart, OrderAction
│   │
│   ├── retrieval/
│   │   ├── menu_repository.py            # MenuRepository: Truy xuất catalog đồ uống từ menu.csv
│   │   ├── faq_repository.py             # FAQRepository: Truy xuất dữ liệu hỏi đáp từ faq.csv
│   │   ├── graph_rag_retriever.py        # GraphRagRetriever: Truy vấn đồ thị tri thức (quan hệ món ăn, sở thích)
│   │   └── hybrid_retriever.py           # HybridRetriever: Kết hợp BM25 + Graph-RAG bằng thuật toán Rank Fusion
│   │
│   ├── graph/
│   │   ├── models.py                     # Định nghĩa Node (Item, Category, Attribute) & Edge (PAIRS_WITH,...)
│   │   ├── embedding.py                  # EmbeddingService: Tạo vector ngữ nghĩa + Cache cục bộ bằng diskcache
│   │   ├── memory_repository.py          # InMemoryGraphRepository: Đồ thị tri thức in-memory bằng NetworkX
│   │   ├── neo4j_repository.py           # Neo4jGraphRepository: Đồ thị tri thức production qua Neo4j
│   │   ├── seeder.py / ingestion.py      # Nạp tri thức ban đầu từ CSV/Ontology vào đồ thị
│   │   ├── reranker.py                   # Reranking ngữ nghĩa kết quả tìm kiếm
│   │   └── watcher.py                    # Theo dõi thay đổi file dữ liệu để tự động re-seed
│   │
│   ├── memory/
│   │   ├── session_store.py              # SessionStore: Lưu và đọc lịch sử hội thoại (SessionState)
│   │   └── session_summarizer.py         # GeminiSessionSummarizer: Tóm tắt ngữ cảnh khi vượt quá ngưỡng token
│   │
│   └── serving/
│       ├── api.py                        # FastAPI Gateway: Cung cấp /health và /chat (SSE Stream)
│       ├── cached_chat.py                # CachedChatService: Tầng bọc cache ngữ nghĩa + bộ đệm clause
│       ├── semantic_cache.py             # SemanticCache: So khớp exact match + vector cosine sim (>= 0.95)
│       ├── clause_streamer.py            # ClauseStreamBuffer: Tách token thành mệnh đề ngữ pháp để đọc TTS sớm
│       ├── tts_service.py                # TTSService: Tổng hợp giọng nói Edge-TTS (Hoài My)
│       └── gradio_app.py                 # Gradio Web UI: Chatbot bên trái, Pipeline Monitor bên phải (Cổng 7860)
│
├── tests/                                # Bộ 117 tests bao phủ toàn diện:
│   ├── test_agents_and_order.py          # Kiểm thử Order schema, normalizer, OrderService, giỏ hàng
│   ├── test_graph.py                     # Kiểm thử Graph models, NetworkX repository, Embedding cache
│   ├── test_memory.py                    # Kiểm thử SessionStore, Message history, SessionSummarizer
│   ├── test_orchestrator.py              # Kiểm thử luồng Orchestrator, RequestQueue, Multi-Intent
│   ├── test_retrieval.py                 # Kiểm thử Menu/FAQ repositories, BM25, HybridRetriever
│   ├── test_router.py                    # Kiểm thử RouterAgent GGUF và regex fallback
│   └── test_serving.py                   # Kiểm thử FastAPI /chat SSE, ClauseStreamBuffer, SemanticCache
│
└── docs/                                 # Tài liệu kiến trúc và hướng dẫn
    ├── PROJECT_OVERVIEW.md               # [FILE NÀY] Tài liệu bối cảnh toàn diện cho AI
    └── PIPELINE_FLOW_OVERVIEW.md         # Sơ đồ pipeline khối trực quan chi tiết
```

---

## 3. 🏛️ Luồng xử lý dữ liệu (Architecture & Request Flow)

```
[Người dùng nhập tin nhắn trên Web UI (Port 7860)]
                        │
                        ▼ (HTTP POST /chat JSON qua BackendClient)
┌────────────────────────────────────────────────────────┐
│               FastAPI Gateway (Port 8000)              │
│                (src/mas_fnb/serving/api.py)            │
└───────────────────────┬────────────────────────────────┘
                        │
                        ▼
┌────────────────────────────────────────────────────────┐
│            SemanticCache (cached_chat.py)              │
│  - Kiểm tra Exact Match (O(1))                         │
│  - Kiểm tra Vector Cosine Similarity (Ngưỡng >= 0.95)  │
└───────────┬────────────────────────────────┬───────────┘
   [HIT]    │                                │  [MISS]
            ▼                                ▼
┌──────────────────────┐   ┌──────────────────────────────────────────────┐
│  Trả lời tức thì     │   │         Router Agent (Qwen2.5 GGUF)          │
│  (0.01ms, không tốn  │   │     - Bóc tách phân đoạn (Segments)          │
│   token LLM)         │   │     - Nhận diện các Actions nghiệp vụ:       │
│                      │   │       ['order', 'consultant', 'faq']         │
└──────────────────────┘   └──────────────────────┬───────────────────────┘
                                                  │
                                                  ▼
                           ┌──────────────────────────────────────────────┐
                           │              Agent Orchestrator              │
                           │   - Bỏ qua segment 'ignore' (chào hỏi thừa)  │
                           │   - Chuyển tiếp ngữ cảnh tới các Subagents:  │
                           └──────────┬──────────────┬──────────────┬─────┘
                                      │              │              │
                                      ▼              ▼              ▼
                             ┌────────────────┐ ┌───────────────┐ ┌──────────────┐
                             │   OrderAgent   │ │ConsultantAgent│ │   FAQAgent   │
                             │  - Parse món   │ │ - Tra Graph   │ │ - Tra Graph  │
                             │  - Validate    │ │   vị/thời tiết│   + BM25 FAQ   │
                             │  - Update Cart │ │ - Gợi ý combo │ │ - Trả lời    │
                             │  - Tính VND    │ │               │   chính xác    │
                             └────────────────┘ └───────────────┘ └──────────────┘
                                      │              │              │
                                      └──────────────┼──────────────┘
                                                     │
                                                     ▼
                           ┌──────────────────────────────────────────────┐
                           │    ClauseStreamBuffer & SSE Event Stream     │
                           │    - Stream token chữ về Chatbot             │
                           │    - Stream sự kiện (tool/agent) về Monitor  │
                           │    - Cắt mệnh đề hoàn chỉnh cho Web Speech   │
                           └──────────────────────────────────────────────┘
```

---

## 4. 📋 Cấu trúc dữ liệu & Chuẩn giao tiếp (Schemas & Protocols)

### A. Chuẩn Output của Router Agent
```json
{
  "actions": ["faq", "order"],
  "segments": [
    {"intent": "ignore", "text": "Chào em,"},
    {"intent": "faq", "text": "quán có wifi không cho anh xin pass"},
    {"intent": "order", "text": "với lấy 1 ly trà sen vàng ít đá nha"}
  ]
}
```
*Ghi chú*: Trường `actions` chỉ chứa các intent nghiệp vụ (`order`, `consultant`, `faq`), tự động lọc bỏ `ignore` để không lãng phí token LLM.

### B. Chuẩn SSE Events truyền từ Backend (8000) về UI (7860)
FastAPI gửi stream theo chuẩn `text/event-stream`:
* `event: route` `data: <faq | order | consultant | direct | ...>`: Báo kết quả Router chọn.
* `event: agent_start` `data: <AgentName>`: Báo Subagent bắt đầu chạy.
* `event: tool_start` `data: <tool_name>`: Báo bắt đầu gọi tool (`hybrid_retriever`, `menu_repository`, `gemini.generate_content`, `order_service`).
* `event: tool_end` `data: <tool_name>`: Báo hoàn tất tool kèm thời gian thực thi.
* `event: agent_end` `data: <AgentName>`: Báo Subagent hoàn thành.
* `event: message` `data: <token_text>`: Token nội dung câu trả lời gửi về chatbot.
* `event: clause` `data: <clause_text>`: Mệnh đề hoàn chỉnh phục vụ TTS.
* `event: done` `data: [DONE]`: Kết thúc lượt chat.
* `event: error` `data: <error_message>`: Báo lỗi nếu có trục trặc.

### C. Quản lý Giỏ hàng (Cart State)
* Model: [src/mas_fnb/agents/order/schema.py](file:///d:/Project/Multi_agent/mas-llm-fnb/src/mas_fnb/agents/order/schema.py)
* Các hành động (`OrderAction`): `ADD` (thêm), `REMOVE` (xóa/giảm), `MODIFY` (đổi size/topping), `VIEW` (xem bill), `CHECKOUT` (chốt thanh toán), `CANCEL` (hủy giỏ).
* Các size chuẩn: `S`, `M`, `L` (chuẩn hóa tự động từ "vừa", "nhỏ", "to", "bự", "large", "small").
* Đơn vị tiền tệ: VNĐ, định dạng `65.000đ`.

---

## 5. 🚀 Hướng dẫn khởi chạy & Lệnh chuẩn (Standard Operations)

### Môi trường thực thi
Hệ thống chạy trên Conda environment **`mas_fnb`** trên Windows:
```powershell
conda activate mas_fnb
```

### Chạy hệ thống (2 Luồng độc lập - Clean Separation)
> [!IMPORTANT]
> **Không mount Gradio vào `main.py`**. Backend và Frontend chạy tách rời trên 2 tiến trình độc lập theo đúng kiến trúc microservices:

1. **Terminal 1 — Khởi chạy AI Backend (FastAPI - Cổng 8000)**:
   ```powershell
   conda activate mas_fnb
   python main.py
   ```
   *Backend cung cấp Swagger docs tại `http://127.0.0.1:8000/docs` và SSE endpoint tại `/chat`.*

2. **Terminal 2 — Khởi chạy Web UI (Gradio - Cổng 7860)**:
   ```powershell
   conda activate mas_fnb
   python src/mas_fnb/serving/gradio_app.py
   ```
   *Truy cập giao diện tại: `http://127.0.0.1:7860`.*

### Chạy kiểm thử (Unit Tests)
Toàn bộ 117 tests chạy tự động:
```powershell
conda activate mas_fnb
$env:PYTHONPATH="src"
python -m unittest discover tests
```

---

## 6. ⚠️ Những quy tắc kỹ thuật tối quan trọng (Critical Gotchas)

Khi viết code hoặc chỉnh sửa dự án này, **BẮT BUỘC** tuân thủ các nguyên tắc sau để không làm vỡ hệ thống:

1. **Tuyệt đối không dùng `js=` không trả về args trong Gradio Input/Button**:
   - Trong Gradio 5/6, khi gắn `send.click(..., js=...)` hoặc `message.submit(..., js=...)`, nếu hàm JS trả về `undefined`, Gradio sẽ **xóa sạch** toàn bộ giá trị input (`message=None`, `history=None`), khiến chat bị câm và không nhận được câu hỏi.
   - Để mở khóa âm thanh trình duyệt hoặc can thiệp client-side, **phải** dùng `window.addEventListener("click" / "keydown", ...)` gắn trong `head` của trang web, không gắn trực tiếp vào sự kiện input của Gradio.
2. **Luôn giữ tách rời Cổng 8000 (Backend) và 7860 (UI)**:
   - `main.py` chỉ chạy `uvicorn.run(create_backend_app(), port=8000)`.
   - `src/mas_fnb/serving/gradio_app.py` chạy `demo.launch(server_port=7860)`.
   - `gradio_app.py` sử dụng `BackendClient` để gọi HTTP/SSE sang cổng 8000. Nếu backend tạm tắt, `BackendClient` có fallback in-process chạy nội bộ để UI không bao giờ bị crash.
3. **Quản lý thư viện `diskcache`**:
   - `src/mas_fnb/graph/embedding.py` sử dụng `from diskcache import Cache` để lưu cache vector embedding xuống đĩa, tránh gọi lại Gemini Embedding gây tốn quota. Đảm bảo chạy đúng conda env `mas_fnb`.
4. **Bộ mã hóa tiếng Việt UTF-8**:
   - Mọi thao tác đọc/ghi file CSV, file log hay JSON đều phải có `encoding="utf-8"` để không bị lỗi ký tự Unicode tiếng Việt trên môi trường Windows.
5. **Cơ chế Fallback nhiều tầng của LLM**:
   - Router Agent: Nếu không có file model GGUF hoặc thư viện `llama-cpp-python` không tương thích phần cứng, hệ thống tự động rơi về `_rule_based_route()` bằng regex mà không throw exception.
   - LLM Generation: Ưu tiên gọi `gemini-2.5-flash`, nếu gặp sự cố quota sẽ fallback sang `gemini-1.5-flash` và OpenRouter.

---

## 7. 💡 Cách sử dụng file này khi bắt đầu Conversation mới

Khi bạn mở một phiên chat mới với AI (Antigravity hoặc bất kỳ mô hình nào), bạn chỉ cần gõ:
```text
Đọc file docs/PROJECT_OVERVIEW.md để nắm bối cảnh dự án, sau đó hỗ trợ tôi...
```
AI sẽ đọc file này trong 1 lần duy nhất, nắm toàn bộ cấu trúc dự án mà không cần dùng công cụ đọc quét hàng chục file code khác, giúp tiết kiệm triệt để token và bắt đầu làm việc ngay lập tức.

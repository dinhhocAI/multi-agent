# 📘 Tài liệu Kiến trúc AI, Mô hình & Lưu trữ Dữ liệu — Dự án MAS-LLM-FNB

> Tài liệu này tổng hợp chuẩn xác toàn bộ phần **AI (Router, Orchestrator, Subagents, Hybrid Graph-RAG)** và **lưu trữ dữ liệu (Database, Cache, Session)** đang chạy trong mã nguồn dự án, trình bày theo cấu trúc chuẩn để dùng làm tài liệu tham khảo hoặc đưa vào báo cáo đồ án.

---

## 1. Tổng quan Mô hình AI & Thư viện sử dụng theo từng Thành phần

| Thành phần | File mã nguồn | Model AI / Thuật toán sử dụng | Thư viện Python import chính |
| :--- | :--- | :--- | :--- |
| **Phân loại Intent (Router)** | `src/mas_fnb/router/router_agent.py` | **Qwen2.5-1.5B-Instruct** (GGUF `Q4_K_M` chạy local) + Fallback Rules | `llama_cpp` (`Llama`), `pydantic`, `json` |
| **Điều phối (Orchestrator)** | `src/mas_fnb/orchestrator/agent_orchestrator.py` | Không dùng LLM; điều phối song song bằng **Async Queue & Multiplexing** | `asyncio`, `collections.abc`, `typing` |
| **3 Subagents (Order, Consultant, FAQ)** | `src/mas_fnb/agents/base.py`, `order/`, `consultant.py`, `faq.py` | **Gemini REST API**: mặc định `models/gemini-3.1-flash-lite`<br>Fallback: `models/gemini-3-flash-preview` $\rightarrow$ `models/gemini-3.5-flash` | `urllib.request`, `asyncio`, `json`, `pydantic` |
| **Embedding (Vector hóa văn bản)** | `src/mas_fnb/graph/embedding.py` | **`models/gemini-embedding-001`** (768 chiều)<br>Offline fallback: SHA-256 Hashed Vector | `httpx`, `numpy`, `diskcache`, `hashlib` |
| **Reranker (Xếp hạng lại RAG)** | `src/mas_fnb/graph/reranker.py` | **`BAAI/bge-reranker-v2-m3`** (ngưỡng lọc `0.70`) + Heuristic Fallback | `sentence_transformers` (`CrossEncoder`), `dataclasses` |

---

## 2. Chi tiết từng Khối AI trong Hệ thống

### 2.1. Phân loại Intent & Tách câu đa ý định (`RouterAgent`)
* **File**: `src/mas_fnb/router/router_agent.py`
* **Cơ chế hoạt động**:
  * Thay vì gọi API đám mây tốn thời gian, hệ thống chạy mô hình ngôn ngữ nhỏ **Qwen2.5-1.5B-Instruct** (đã lượng tử hóa 4-bit định dạng GGUF) trực tiếp trên máy thông qua thư viện `llama_cpp` (`Llama`).
  * Ép mô hình trả về định dạng JSON chuẩn (`response_format={"type": "json_object"}`, `temperature=0.0`, `max_tokens=256`).
  * **Nhiệm vụ**: Phân tích câu nói tự do (freestyle) của khách hàng, tách thành các đoạn (`segments`) gắn với 4 nhãn ý định:
    * `order`: Đặt món, đổi size, xóa món, xem bill, thanh toán, chọn phương thức thanh toán.
    * `consultant`: Hỏi menu, xin tư vấn đồ uống theo thời tiết/khẩu vị, gợi ý món ăn kèm.
    * `faq`: Hỏi tiện ích quán (Wi-Fi, giờ mở cửa, gửi xe, hình thức thanh toán hỗ trợ).
    * `ignore`: Câu chào hỏi xã giao thông thường (*"hi"*, *"hello"*, *"cảm ơn"*).
  * **Cơ chế an toàn**: Nếu máy không có file GGUF hoặc thiếu thư viện `llama-cpp-python`, hệ thống tự động chuyển sang `FallbackLlama` và lớp chuẩn hóa `_normalize` để không bị crash.

---

### 2.2. Bộ Điều phối Trung tâm (`AgentOrchestrator`)
* **File**: `src/mas_fnb/orchestrator/agent_orchestrator.py`
* **Cơ chế hoạt động**:
  * Orchestrator **không gọi LLM**, đóng vai trò điều phối luồng dữ liệu bằng `asyncio`:
    1. Tải lịch sử hội thoại và giỏ hàng của phiên từ `SessionStore`.
    2. Gửi câu hỏi sang `RouterAgent` để lấy danh sách các ý định (`actions` và `segments`).
    3. Lọc bỏ các đoạn `ignore`.
    4. Khởi tạo một hàng đợi `asyncio.Queue` riêng cho mỗi Subagent được chọn, rồi kích hoạt chạy **song song (parallel)** bằng `asyncio.create_task(...)`.
    5. Khi trả kết quả về giao diện (SSE Streaming), Orchestrator đọc lần lượt từng hàng đợi theo đúng thứ tự ý định trong câu hỏi để câu trả lời hiển thị liền mạch, không bị nhảy chữ lộn xộn.
  * Kết hợp với `RequestQueue` (`src/mas_fnb/orchestrator/request_queue.py`) để kiểm soát số lượng request gọi lên Gemini API cùng lúc.

---

### 2.3. Các Subagents Chuyên biệt
Tất cả các Subagent đều kế thừa từ lớp trừu tượng `BaseSubAgent` (`src/mas_fnb/agents/base.py`), gọi **Gemini REST API** qua `urllib.request` (bọc trong `asyncio.to_thread` để không block event loop) và có cơ chế **tự động chuyển model dự phòng (Fallback)** nếu model chính gặp lỗi hoặc hết quota:
> `models/gemini-3.1-flash-lite` $\rightarrow$ `models/gemini-3-flash-preview` $\rightarrow$ `models/gemini-3.5-flash`

1. **`OrderAgent` (`src/mas_fnb/agents/order/`)**:
   * **Vai trò AI (`agent.py`)**: Gọi `generate_llm_text(..., temperature=0.0)` với `ORDER_EXTRACTION_SYSTEM_PROMPT` để bóc tách câu nói tự do của khách thành JSON có cấu trúc (`action`, `items`, `size`, `quantity`, `option`, `show_bill`, `is_dispute`, `payment_method`), kiểm tra hợp lệ bằng `pydantic`.
   * **Vai trò xử lý xác định (`service.py`)**: **Không để AI tự tính tiền**. Toàn bộ nghiệp vụ tra cứu giá trong `menu.csv`, kiểm tra size hợp lệ (S/M/L), cộng trừ giỏ hàng, tính tổng tiền VNĐ và sinh đường dẫn ảnh **VietQR động (MoMo BIN `971025`)** đều do code Python thuần thực hiện để đảm bảo chính xác 100%.

2. **`ConsultantAgent` (`src/mas_fnb/agents/consultant.py`)**:
   * Đóng vai nhân viên pha chế (Barista).
   * Gọi bộ truy xuất `HybridRetriever` / `GraphRagRetriever` để lấy danh sách món ăn/thức uống thực tế từ menu, sau đó gọi `generate_llm_stream` để tư vấn món phù hợp thời tiết (nắng nóng $\rightarrow$ Trà/Freeze, trời lạnh $\rightarrow$ Cà phê nóng), sở thích hoặc gợi ý món ăn kèm.

3. **`FAQAgent` (`src/mas_fnb/agents/faq.py`)**:
   * Gọi bộ truy xuất để tìm thông tin từ `faq.csv` và tài liệu vận hành cửa hàng, sau đó gọi `generate_llm_stream` để trả lời ngắn gọn, đúng sự thật (mật khẩu Wi-Fi, giờ mở cửa, chỗ gửi xe, phương thức thanh toán).

---

### 2.4. Hệ thống RAG (Hybrid Graph-RAG)
* **Files**: `src/mas_fnb/retrieval/hybrid_retriever.py`, `src/mas_fnb/retrieval/graph_rag_retriever.py`, `src/mas_fnb/graph/embedding.py`, `src/mas_fnb/graph/reranker.py`
* **Kiến trúc truy xuất 4 bước**:
  1. **Tìm kiếm từ khóa & Luật (`HybridRetriever`)**:
     * Khớp từ khóa trên `menu.csv` và `faq.csv`, xử lý từ đồng nghĩa (ví dụ `pass` $\rightarrow$ `mat khau`).
     * Cộng điểm ngữ cảnh (trời nắng ưu tiên nhóm Trà/Freeze; hỏi chung về thực đơn sẽ dùng `_diversify_menu_results` chia đều kết quả cho nhiều nhóm món thay vì chỉ lấy cà phê).
  2. **Tìm kiếm Ngữ nghĩa Vector (`EmbeddingService`)**:
     * Vector hóa câu hỏi và dữ liệu thành vector 768 chiều bằng model **`models/gemini-embedding-001`** (gọi API qua thư viện `httpx`, chuẩn hóa vector bằng `numpy`).
     * Nếu chạy offline không có API key, hệ thống tự chuyển sang thuật toán `_hashed_vector` (dùng `hashlib.sha256` + `numpy`) để hệ thống vẫn chạy được không lỗi.
  3. **Mở rộng Đồ thị Tri thức (`GraphRagRetriever`)**:
     * Truy vấn các node `MenuItemNode` và `ChunkNode` gần nhất theo Cosine Similarity, sau đó mở rộng sang các node lân cận qua các cạnh liên kết (ví dụ: món thuộc danh mục `BELONGS_TO`, đoạn văn nhắc đến thực thể `MENTIONS`, các đoạn văn liền kề `NEXT`/`PREV`).
  4. **Xếp hạng lại (`BGEReranker`)**:
     * Sử dụng mô hình Cross-Encoder **`BAAI/bge-reranker-v2-m3`** (qua `sentence_transformers`) với ngưỡng lọc `0.70` (có bộ chấm điểm heuristic dự phòng nếu không tải model nặng) để giữ lại những ngữ cảnh chính xác nhất đưa vào Prompt cho Gemini.

---

## 3. Hệ thống Lưu trữ Dữ liệu & Database

Dự án phân tách rõ dữ liệu theo mục đích sử dụng (không dồn tất cả vào 1 DB duy nhất):

| Loại dữ liệu | Công nghệ / Định dạng lưu trữ | File quản lý | Thư viện Python chính |
| :--- | :--- | :--- | :--- |
| **Dữ liệu gốc (Menu, FAQ, Tài liệu)** | File **CSV** & **Markdown** (`data/raw/menu.csv`, `faq.csv`, `data/documents/*.md`) | `menu_repository.py`, `faq_repository.py` | `csv`, `pathlib` |
| **Đồ thị Tri thức (Graph DB)** | • **Production**: **Neo4j 5+** (Cypher + Vector Index + Fulltext Index)<br>• **Local / Demo / Test**: **In-Memory Graph** (lưu trên RAM) | `neo4j_repository.py`, `memory_repository.py` | `neo4j` (`GraphDatabase`, `Driver`), `collections.defaultdict` |
| **Cache Vector Embedding** | **Disk-based Key-Value Cache** (lưu xuống thư mục `.cache/embeddings`) | `src/mas_fnb/graph/embedding.py` | `diskcache` (`Cache`), `hashlib` (`sha256`) |
| **Semantic Cache (Cache câu trả lời FAQ)** | **In-Memory LRU Cache** (tối đa 500 câu, hết hạn TTL sau 24 giờ) | `src/mas_fnb/serving/semantic_cache.py` | `collections.OrderedDict`, `time` |
| **Lịch sử Chat & Giỏ hàng (Session)** | File **JSON** lưu theo từng `session_id` tại `data/sessions/` | `src/mas_fnb/memory/session_store.py` | `pydantic` (`BaseModel`), `json`, `pathlib` |
| **Log chi tiết từng lượt chạy** | File **Text Log** theo ngày và `request_id` tại `logs/YYYY-MM-DD/` | `src/mas_fnb/orchestrator/turn_logger.py` | `logging` |

### Điểm cần nhấn mạnh khi thuyết trình phần Database:
1. **Tại sao có cả Neo4j và In-Memory Graph?**  
   Hệ thống thiết kế theo chuẩn `GraphRepositoryProtocol` (Interface). Khi chạy production quy mô lớn có thể cắm vào **Neo4j 5+** (hỗ trợ sẵn Vector Index), còn khi chạy demo/đồ án nhẹ nhàng trên máy cá nhân thì dùng **In-Memory Graph** không cần cài đặt Neo4j server vẫn chạy đầy đủ tính năng.
2. **Tại sao dùng `diskcache` cho Embedding?**  
   Mỗi câu văn bản sau khi gọi `gemini-embedding-001` được băm SHA-256 và lưu vĩnh viễn xuống đĩa qua `diskcache`. Nhờ vậy các lần khởi động lại sau không phải gọi lại API embedding, giúp tiết kiệm chi phí và khởi động nhanh.
3. **Tại sao dùng JSON cho Session & Giỏ hàng?**  
   Dữ liệu giỏ hàng và lịch sử chat của từng phiên được chuẩn hóa bằng `pydantic` (`SessionState`, `Cart`, `OrderItem`) và lưu xuống file JSON theo `session_id`, dễ kiểm tra, gọn nhẹ và tự động gọi `GeminiSessionSummarizer` tóm tắt lại khi lịch sử chat quá dài.

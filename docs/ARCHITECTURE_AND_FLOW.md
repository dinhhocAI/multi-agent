# 🏛️ SƠ ĐỒ KIẾN TRÚC & LUỒNG HOẠT ĐỘNG TOÀN BỘ HỆ THỐNG (SYSTEM FLOW & ARCHITECTURE BLUEPRINT)

> **Dự án**: Multi-Agent System F&B — Highlands Coffee AI Assistant (`mas-llm-fnb`)  
> **Phiên bản**: Module A (Multi-Agent Core) + Module B1 (Graph RAG) + Module B2 (LLM Serving & Optimization)  
> **Mục đích tài liệu**: Cung cấp bức tranh toàn cảnh trực quan, chi tiết từng luồng xử lý, logic rẽ nhánh và ánh xạ chính xác đến từng file mã nguồn trong repository để nắm trọn vẹn toàn bộ đồ án.

---

## 1. 🌐 Tổng quan Kiến trúc Toàn Hệ thống (System Architecture Overview)

Hệ thống được xây dựng theo kiến trúc phân tầng dạng **Event-Driven Multi-Agent Service** kết hợp **Hybrid Graph RAG** và **Multi-Tier Caching**:

```mermaid
graph TB
    subgraph ClientLayer["1. CLIENT & UI LAYER"]
        WebUI["Gradio Web UI\n(src/mas_fnb/serving/gradio_app.py)"]
        ExternalClient["External Apps / Voice TTS Client\n(Mobile / Webhook / REST)"]
    end

    subgraph ServingLayer["2. SERVING & ACCELERATION LAYER"]
        FastAPIApp["FastAPI Gateway\n(src/mas_fnb/serving/api.py)"]
        SemCache["Multi-Tier Semantic Cache\n(src/mas_fnb/serving/semantic_cache.py)\n- Exact Hash (< 1ms)\n- Cosine Sim >= 0.95 (< 10ms)"]
        ClauseBuffer["Clause-Level Stream Buffer\n(src/mas_fnb/serving/clause_streamer.py)\n- Split on '.,?!;\\n'\n- SSE Event: clause (cho TTS)"]
        ChatService["CachedChatService\n(src/mas_fnb/serving/cached_chat.py)"]
    end

    subgraph OrchestrationLayer["3. MULTI-AGENT ORCHESTRATION LAYER"]
        Orchestrator["AgentOrchestrator\n(src/mas_fnb/orchestrator/agent_orchestrator.py)"]
        ReqQueue["RequestQueue & Concurrency\n(src/mas_fnb/orchestrator/request_queue.py)"]
        Router["RouterAgent (Qwen2.5-1.5B GGUF)\n(src/mas_fnb/router/router_agent.py)\nIntents: order | consultant | faq | ignore"]
        SessionMgr["SessionStore & Sliding Window\n(src/mas_fnb/memory/session_store.py)"]
        Summarizer["SessionSummarizer (Gemini)\n(src/mas_fnb/memory/session_summarizer.py)"]
        TurnLog["Structured TurnLogger\n(src/mas_fnb/orchestrator/turn_logger.py)\nlogs/YYYY-MM-DD/turn_*.log"]
    end

    subgraph SubAgentLayer["4. SPECIALIZED SUB-AGENTS"]
        OrderAg["OrderAgent\n(src/mas_fnb/agents/order/agent.py)\n- OrderNormalizer (Exact/Fuzzy)\n- CartState & Bill Calculation"]
        ConsultantAg["ConsultantAgent\n(src/mas_fnb/agents/consultant.py)\n- Tư vấn vị, calorie, tiểu đường\n- Prompting & Graph Context"]
        FaqAg["FaqAgent\n(src/mas_fnb/agents/faq.py)\n- Chính sách, wifi, điểm Sen\n- Grounded Answering"]
    end

    subgraph KnowledgeLayer["5. GRAPH RAG KNOWLEDGE BASE"]
        GraphRetriever["GraphRagRetriever\n(src/mas_fnb/retrieval/graph_rag_retriever.py)"]
        DualVector["Dual Vector Search\n- menu_vector_idx\n- chunk_vector_idx"]
        GraphExpand["Graph Expansion\n- PREV / NEXT (Sequential Context)\n- MENTIONS (Chunk -> Entity)\n- BELONGS_TO (Item -> Category)"]
        BGERerank["BGE Reranker v2\n(src/mas_fnb/graph/reranker.py)\n- Cross-Encoder Score >= 0.70\n- Zero Hallucination Cutoff"]
        EmbedService["EmbeddingService\n(src/mas_fnb/graph/embedding.py)\n- Gemini API + DiskCache + Offline Math"]
    end

    subgraph StorageLayer["6. DATA PERSISTENCE & MONITORING"]
        Neo4jDB[("Neo4j Graph Database\n(Bolt :7687)\nNodes & Vector Indexes")]
        MemDB[("InMemoryGraphRepository\n(Local NumPy Fallback)")]
        DiskCacheStore[(".cache/embeddings/\nPersistent DiskCache")]
        WatchDaemon["IncomingFolderWatcher\n(src/mas_fnb/graph/watcher.py)\nMonitors: data/incoming/"]
        RawData["Raw Knowledge\n- data/raw/menu.csv (113 items)\n- data/raw/faq.csv (158 Q&A)\n- data/documents/ (53 chunks)"]
    end

    %% Flow connections
    ClientLayer --> FastAPIApp
    FastAPIApp --> ChatService
    ChatService --> SemCache
    SemCache -.->|"Cache Hit (<10ms)"| ClauseBuffer
    SemCache -->|"Cache Miss"| Orchestrator
    ClauseBuffer --> FastAPIApp

    Orchestrator --> ReqQueue
    ReqQueue --> Router
    Orchestrator --> SessionMgr
    SessionMgr -.-> Summarizer
    Orchestrator --> TurnLog

    Router -->|"order"| OrderAg
    Router -->|"consultant"| ConsultantAg
    Router -->|"faq"| FaqAg

    ConsultantAg --> GraphRetriever
    FaqAg --> GraphRetriever
    OrderAg --> GraphRetriever

    GraphRetriever --> DualVector
    DualVector --> GraphExpand
    GraphExpand --> BGERerank
    GraphRetriever --> EmbedService

    DualVector <--> Neo4jDB
    DualVector <--> MemDB
    EmbedService <--> DiskCacheStore

    WatchDaemon -->|"Auto-Ingest"| StorageLayer
    RawData --> WatchDaemon
```

---

## 2. ⚡ Sơ đồ Luồng Xử lý Yêu cầu Khách hàng (End-to-End Chat & Serving Flow)

Đây là vòng đời hoàn chỉnh từ lúc một tin nhắn gửi đến `/chat` cho đến khi kết thúc SSE stream:

```mermaid
sequenceDiagram
    autonumber
    actor Customer as Khách hàng (Web UI / Voice Client)
    participant API as FastAPI Gateway (api.py)
    participant ChatSvc as CachedChatService (cached_chat.py)
    participant Cache as SemanticCache (semantic_cache.py)
    participant Orch as AgentOrchestrator (agent_orchestrator.py)
    participant Router as RouterAgent (router_agent.py)
    participant SubAgent as SubAgent (Order / FAQ / Consultant)
    participant Retriever as GraphRagRetriever (graph_rag_retriever.py)
    participant GraphDB as Graph DB (Neo4j / In-Memory)
    participant Reranker as BGEReranker (reranker.py)
    participant LLM as Generator LLM (Gemini / SGLang / GGUF)
    participant ClauseBuf as ClauseStreamBuffer (clause_streamer.py)
    participant TurnLogger as TurnLogger (turn_logger.py)

    Customer->>API: POST /chat {"query": "Wifi quán là gì?", "session_id": "sess_1"}
    API->>ChatSvc: stream(query, session_id)
    
    rect rgb(240, 248, 255)
    Note over ChatSvc,Cache: BƯỚC 1: KIỂM TRA SEMANTIC CACHE (MULTI-TIER)
    ChatSvc->>Cache: get(query)
    Cache->>Cache: 1. Kiểm tra Exact Hash SHA-256 (< 1ms)
    alt Exact Hash Hit hoặc Cosine Sim >= 0.95 (< 10ms)
        Cache-->>ChatSvc: CacheLookupResult(hit=True, response="Dạ mật khẩu wifi là highlands2026...", latency=0.19ms)
        ChatSvc-->>API: SSE event: route (data: "faq (cache)")
        ChatSvc-->>API: SSE event: message (data: answer)
        ChatSvc->>ClauseBuf: feed(answer) + flush()
        ClauseBuf-->>API: SSE event: clause (cho TTS đọc âm thanh ngay)
        ChatSvc-->>API: SSE event: done (data: "[DONE]")
        API-->>Customer: Hoàn tất trong < 10ms (Chi phí: 0 LLM tokens!)
    end
    end

    rect rgb(255, 250, 240)
    Note over ChatSvc,Router: BƯỚC 2: CACHE MISS -> ROUTER PHÂN TÁCH Ý ĐỊNH
    ChatSvc->>Orch: stream(query, session_id)
    Orch->>TurnLogger: turn_start(session_id, query)
    Orch->>Router: route_and_split(query)
    Router->>Router: Chạy mô hình Qwen2.5-1.5B GGUF (hoặc heuristic fallback)
    Router-->>Orch: actions=['faq'], segments=[{'intent': 'faq', 'text': 'Wifi quán là gì?'}]
    Orch-->>API: SSE event: route (data: "faq")
    end

    rect rgb(245, 255, 245)
    Note over Orch,Reranker: BƯỚC 3: GRAPH RAG RETRIEVAL (B1.2)
    Orch->>SubAgent: execute(segment_query, session)
    SubAgent->>Retriever: context_for(segment_query)
    Retriever->>Retriever: embed_text(query) qua EmbeddingService (Gemini + DiskCache)
    
    par Dual Vector Search
        Retriever->>GraphDB: search_menu_items_vector(vec) -> menu_vector_idx
        Retriever->>GraphDB: search_chunks_vector(vec) -> chunk_vector_idx
    end
    GraphDB-->>Retriever: Top direct candidates (MenuItems + Chunks)

    Note over Retriever,GraphDB: Graph Expansion (+15% Recall)
    Retriever->>GraphDB: Duyệt [:NEXT] & [:PREV] lấy ngữ cảnh liền kề
    Retriever->>GraphDB: Duyệt [:MENTIONS] gom Entity chunks liên quan
    Retriever->>GraphDB: Duyệt [:BELONGS_TO] lấy các món cùng danh mục
    GraphDB-->>Retriever: Expanded Candidate Pool

    Note over Retriever,Reranker: Late Reranking & Filtering
    Retriever->>Reranker: rerank(query, candidates, top_k=6)
    Reranker->>Reranker: Cross-Encoder score & Lọc s >= 0.70 (Zero Hallucination)
    Reranker-->>Retriever: Top-k grounded contexts có source ID
    Retriever-->>SubAgent: Grounded Context Text
    end

    rect rgb(255, 240, 245)
    Note over SubAgent,ClauseBuf: BƯỚC 4: SINH NỘI DUNG & CLAUSE STREAMING CHO TTS
    SubAgent->>LLM: stream_chat(system_prompt + context + history + query)
    loop Từng token sinh ra từ LLM
        LLM-->>SubAgent: token: "Dạ "
        SubAgent-->>Orch: event: message
        Orch-->>ChatSvc: event: message
        ChatSvc-->>API: SSE event: message (cho Web UI hiển thị gõ chữ)
        ChatSvc->>ClauseBuf: feed("Dạ ")
        Note over ClauseBuf: Gom token, kiểm tra dấu câu (.,?!;\n)
        opt Gom đủ 1 mệnh đề (ví dụ: "Dạ mật khẩu wifi là highlands2026.")
            ClauseBuf-->>API: SSE event: clause (cho Voice TTS engine đọc ngay)
            API-->>Customer: Âm thanh bắt đầu phát trong khi LLM vẫn đang sinh câu tiếp theo!
        end
    end
    ClauseBuf->>ClauseBuf: flush() phát mệnh đề cuối cùng
    ClauseBuf-->>API: SSE event: clause
    end

    rect rgb(240, 255, 255)
    Note over ChatSvc,TurnLogger: BƯỚC 5: LƯU CACHE, MEMORY & TURN LOG
    opt Nếu route thuộc CACHEABLE_ROUTES (faq) và không có lỗi
        ChatSvc->>Cache: set(query, full_answer) [Lưu vào Semantic Cache 24h]
    end
    Orch->>TurnLogger: turn_end(session_id, full_answer, tokens, latency)
    Orch-->>API: SSE event: done (data: "[DONE]")
    API-->>Customer: Kết thúc phiên stream hoàn chỉnh
    end
```

---

## 3. 📂 Sơ đồ Luồng Ingestion Tri thức & Realtime Watch Mode (Module B1.3)

Quy trình nạp dữ liệu tự động, chunking ngữ nghĩa, fuzzy deduplication và cập nhật vào Graph DB mà không cần khởi động lại server:

```mermaid
flowchart TD
    StartInput["Nguồn dữ liệu\n- data/raw/menu.csv (113 món)\n- data/raw/faq.csv (158 Q&A)\n- data/documents/ (Markdown, PDF, DOCX)\n- data/incoming/ (Realtime drop)"]

    Watcher["IncomingFolderWatcher (watcher.py)\n- watchdog.Observer (on_created/on_modified)\n- Debounce 1.5s tránh duplicate event"]
    
    StartInput -->|"Drop file"| Watcher
    Watcher -->|"handle_incoming_file"| IngestPath["IngestionPipeline.ingest_path(path)\n(src/mas_fnb/graph/ingestion.py)"]

    subgraph ParsingPhase["Phân loại & Trích xuất văn bản"]
        IngestPath --> CheckType{"Phân loại tệp"}
        CheckType -->|".csv có menu_columns"| MenuParser["_menu_result()\n- Categories\n- MenuItems (Giá, size, option)"]
        CheckType -->|".csv khác"| FaqParser["_faq_result()\n- Format Q: ... A: ...\n- Group by category, language"]
        CheckType -->|".pdf"| PdfReader["pypdf.PdfReader"]
        CheckType -->|".docx"| DocxReader["docx.Document"]
        CheckType -->|".md / .txt"| TextReader["path.read_text('utf-8')"]
    end

    PdfReader --> Chunker["SemanticChunker.chunk()\n- Cắt theo Heading ranh giới ngữ nghĩa\n- Kích thước 250 - 450 ký tự, overlap 15%"]
    DocxReader --> Chunker
    TextReader --> Chunker

    subgraph DedupPhase["Entity Extraction & Fuzzy Deduplication"]
        Chunker --> ExtractEnt["Trích xuất thực thể theo từ điển\n(MENU_ITEM, PAYMENT, POLICY, AMENITY)"]
        FaqParser --> ExtractEnt
        ExtractEnt --> JaccardDedup["FuzzyEntityDeduplicator.resolve()\n- Character n-gram Jaccard >= 0.85\n- Gộp 'Ví MoMo' & 'Ví điện tử MoMo' -> ent_momo"]
    end

    subgraph EmbeddingPhase["Vector Embedding (Batched & Cached)"]
        MenuParser --> BatchEmbed["EmbeddingService.embed_batch()\n(src/mas_fnb/graph/embedding.py)"]
        FaqParser --> BatchEmbed
        Chunker --> BatchEmbed
        BatchEmbed --> CheckCache{"Kiểm tra DiskCache\n(.cache/embeddings/)"}
        CheckCache -->|"Hit"| ReadDisk["Lấy vector từ đĩa (0 API cost)"]
        CheckCache -->|"Miss"| GeminiAPI["Gọi Gemini Embedding REST API\n(batch size <= 100)"]
        GeminiAPI -.->|"Lỗi / 429 Limit"| OfflineFallback["Deterministic Hashed BoW Fallback"]
        GeminiAPI --> SaveDisk["Lưu vector vào DiskCache"]
    end

    subgraph GraphPersistence["Ghi vào Graph Database (persist_result)"]
        BatchEmbed --> BuildNodes["Tạo Nodes:\n- CategoryNode\n- MenuItemNode (có vector)\n- ChunkNode (có vector)\n- EntityNode"]
        JaccardDedup --> BuildEdges["Tạo Edges:\n- [:NEXT] (Tuần tự các chunk liền kề)\n- [:MENTIONS] (Chunk -> Entity)\n- [:BELONGS_TO] (MenuItem -> Category)"]
        BuildNodes --> WriteDB["Neo4jGraphRepository / InMemoryGraphRepository"]
        BuildEdges --> WriteDB
        WriteDB --> ReIndex["Tự động cập nhật Index:\n- chunk_vector_idx\n- menu_vector_idx"]
    end

    ReIndex --> EndIngest["Hoàn tất Ingestion\nKhông cần restart server!"]
```

---

## 4. 🧭 Bản đồ Chi tiết Tất cả File Mã nguồn trong Repository

Dưới đây là bảng tra cứu đầy đủ toàn bộ cấu trúc source code, vai trò, class/function cốt lõi và liên kết file:

### 4.1. Khối Khởi chạy, Cấu hình & Scripts (`/` & `scripts/`)

| File Path | Vai trò & Trách nhiệm chính | Thành phần cốt lõi |
| :--- | :--- | :--- |
| [main.py](file:///d:/Project/Multi_agent/mas-llm-fnb/main.py) | Entrypoint khởi chạy server FastAPI kết hợp Gradio UI | `create_app()`, `uvicorn.run()` |
| [src/mas_fnb/config.py](file:///d:/Project/Multi_agent/mas-llm-fnb/src/mas_fnb/config.py) | Quản lý cấu hình tập trung, biến môi trường, đường dẫn | `GEMINI_API_KEY`, `SEMANTIC_CACHE_THRESHOLD`, `DOCUMENTS_DIR` |
| [scripts/benchmark_latency.py](file:///d:/Project/Multi_agent/mas-llm-fnb/scripts/benchmark_latency.py) | Đo TTFT, Throughput, Total Latency, Cache Hit qua 20 test queries | `run_benchmark()`, `compute_percentiles()`, xuất [latency_report.md](file:///d:/Project/Multi_agent/mas-llm-fnb/benchmarks/latency_report.md) |
| [scripts/run_watcher.py](file:///d:/Project/Multi_agent/mas-llm-fnb/scripts/run_watcher.py) | Daemon CLI chạy chế độ Watch Mode tự động nạp file mới | `handle_incoming_file()`, `IncomingFolderWatcher` |
| [scripts/seed_graph.py](file:///d:/Project/Multi_agent/mas-llm-fnb/scripts/seed_graph.py) | Script nạp toàn bộ Menu, FAQ và Cẩm nang vào Graph DB | `build_seeded_graph()`, `load_into_graph()` |

---

### 4.2. Khối Multi-Agent Core (`src/mas_fnb/router/`, `agents/`, `orchestrator/`, `memory/`)

| File Path | Vai trò & Trách nhiệm chính | Thành phần cốt lõi |
| :--- | :--- | :--- |
| [src/mas_fnb/router/router_agent.py](file:///d:/Project/Multi_agent/mas-llm-fnb/src/mas_fnb/router/router_agent.py) | Phân loại intent (`order`, `faq`, `consultant`, `ignore`) & tách segment | `RouterAgent`, `route_and_split()`, mô hình Qwen2.5 GGUF |
| [src/mas_fnb/orchestrator/agent_orchestrator.py](file:///d:/Project/Multi_agent/mas-llm-fnb/src/mas_fnb/orchestrator/agent_orchestrator.py) | Nhạc trưởng điều phối sub-agents, gom câu trả lời và stream SSE | `AgentOrchestrator`, `stream()`, `_dispatch_intent()` |
| [src/mas_fnb/orchestrator/request_queue.py](file:///d:/Project/Multi_agent/mas-llm-fnb/src/mas_fnb/orchestrator/request_queue.py) | Hàng đợi async kiểm soát concurrency và tự động retry khi lỗi | `RequestQueue`, `enqueue()`, `execute_with_retry()` |
| [src/mas_fnb/orchestrator/turn_logger.py](file:///d:/Project/Multi_agent/mas-llm-fnb/src/mas_fnb/orchestrator/turn_logger.py) | Ghi log chi tiết từng turn vào `logs/YYYY-MM-DD/turn_*.log` | `TurnLogger`, `log_turn()`, `export_trace()` |
| [src/mas_fnb/agents/base.py](file:///d:/Project/Multi_agent/mas-llm-fnb/src/mas_fnb/agents/base.py) | Protocol giao diện chuẩn cho mọi sub-agent | `BaseSubAgent` protocol |
| [src/mas_fnb/agents/order/agent.py](file:///d:/Project/Multi_agent/mas-llm-fnb/src/mas_fnb/agents/order/agent.py) | Xử lý chọn món, thêm/sửa/xóa giỏ hàng, tính tổng tiền hóa đơn | `OrderAgent`, `stream_step()`, `calculate_bill()` |
| [src/mas_fnb/agents/order/normalizer.py](file:///d:/Project/Multi_agent/mas-llm-fnb/src/mas_fnb/agents/order/normalizer.py) | Chuẩn hóa tên món, size, topping dựa trên danh mục thực đơn | `OrderNormalizer`, `normalize_item()` |
| [src/mas_fnb/agents/order/schema.py](file:///d:/Project/Multi_agent/mas-llm-fnb/src/mas_fnb/agents/order/schema.py) | Pydantic Schema cho giỏ hàng, món order và trạng thái thanh toán | `OrderItem`, `CartState`, `BillDetails` |
| [src/mas_fnb/agents/faq.py](file:///d:/Project/Multi_agent/mas-llm-fnb/src/mas_fnb/agents/faq.py) | Trả lời câu hỏi chính sách, wifi, điểm Sen, hóa đơn VAT | `FaqAgent`, tích hợp `GraphRagRetriever` |
| [src/mas_fnb/agents/consultant.py](file:///d:/Project/Multi_agent/mas-llm-fnb/src/mas_fnb/agents/consultant.py) | Tư vấn đồ uống theo khẩu vị, sức khỏe, lượng đường/caffeine | `ConsultantAgent`, tích hợp `GraphRagRetriever` |
| [src/mas_fnb/memory/session_store.py](file:///d:/Project/Multi_agent/mas-llm-fnb/src/mas_fnb/memory/session_store.py) | Quản lý hội thoại đa phiên và cửa sổ trượt (sliding window) | `SessionStore`, `UserSession`, `add_message()` |
| [src/mas_fnb/memory/session_summarizer.py](file:///d:/Project/Multi_agent/mas-llm-fnb/src/mas_fnb/memory/session_summarizer.py) | Dùng Gemini tóm tắt lịch sử hội thoại khi vượt quá độ dài | `SessionSummarizer`, `summarize_session()` |

---

### 4.3. Khối Graph RAG & Knowledge Base (`src/mas_fnb/graph/` & `retrieval/`)

| File Path | Vai trò & Trách nhiệm chính | Thành phần cốt lõi |
| :--- | :--- | :--- |
| [src/mas_fnb/graph/models.py](file:///d:/Project/Multi_agent/mas-llm-fnb/src/mas_fnb/graph/models.py) | Schema Pydantic v2 cho Node và Quan hệ trong Knowledge Graph | `MenuItemNode`, `ChunkNode`, `EntityNode`, `CategoryNode`, `GraphRelation` |
| [src/mas_fnb/graph/repository.py](file:///d:/Project/Multi_agent/mas-llm-fnb/src/mas_fnb/graph/repository.py) | Protocol trừu tượng định nghĩa các thao tác lưu trữ và duyệt đồ thị | `GraphRepositoryProtocol` |
| [src/mas_fnb/graph/memory_repository.py](file:///d:/Project/Multi_agent/mas-llm-fnb/src/mas_fnb/graph/memory_repository.py) | Kho đồ thị trong RAM hỗ trợ Vector Search bằng NumPy (offline testing) | `InMemoryGraphRepository`, `_top_by_vector()` |
| [src/mas_fnb/graph/neo4j_repository.py](file:///d:/Project/Multi_agent/mas-llm-fnb/src/mas_fnb/graph/neo4j_repository.py) | Kho đồ thị Neo4j Bolt với Fulltext và Vector Index (`menu_vector_idx`) | `Neo4jGraphRepository`, parameterized Cypher queries |
| [src/mas_fnb/graph/embedding.py](file:///d:/Project/Multi_agent/mas-llm-fnb/src/mas_fnb/graph/embedding.py) | Dịch vụ tính vector Gemini REST API, DiskCache và offline fallback | `EmbeddingService`, `embed_batch()`, `_hashed_vector()` |
| [src/mas_fnb/graph/reranker.py](file:///d:/Project/Multi_agent/mas-llm-fnb/src/mas_fnb/graph/reranker.py) | Mô hình Cross-Encoder BGE Reranker v2 lọc cutoff $s \ge 0.70$ | `BGEReranker`, `rerank()`, `_rerank_with_model()` |
| [src/mas_fnb/graph/ingestion.py](file:///d:/Project/Multi_agent/mas-llm-fnb/src/mas_fnb/graph/ingestion.py) | Pipeline nạp đa nguồn (CSV, PDF, DOCX, MD), chunking & Jaccard dedup | `IngestionPipeline`, `SemanticChunker`, `FuzzyEntityDeduplicator` |
| [src/mas_fnb/graph/watcher.py](file:///d:/Project/Multi_agent/mas-llm-fnb/src/mas_fnb/graph/watcher.py) | Lớp daemon giám sát thư mục bằng `watchdog` kèm fallback polling | `IncomingFolderWatcher`, `IncomingFileHandler` |
| [src/mas_fnb/graph/bootstrap.py](file:///d:/Project/Multi_agent/mas-llm-fnb/src/mas_fnb/graph/bootstrap.py) | Khởi tạo kết nối graph backend và tự động chọn Neo4j/Memory | `build_seeded_graph()`, `load_into_graph()` |
| [src/mas_fnb/retrieval/graph_rag_retriever.py](file:///d:/Project/Multi_agent/mas-llm-fnb/src/mas_fnb/retrieval/graph_rag_retriever.py) | Truy hồi 3 bước: Dual Vector Search -> Graph Expansion -> Reranking | `GraphRagRetriever`, `_vector_search()`, `_expand()`, `_rank()` |

---

### 4.4. Khối LLM Serving & Tối ưu hóa (`src/mas_fnb/serving/`)

| File Path | Vai trò & Trách nhiệm chính | Thành phần cốt lõi |
| :--- | :--- | :--- |
| [src/mas_fnb/serving/api.py](file:///d:/Project/Multi_agent/mas-llm-fnb/src/mas_fnb/serving/api.py) | FastAPI Gateway cung cấp REST endpoint `/chat` với SSE Streaming | `app`, `chat_stream_endpoint()`, `health_check()` |
| [src/mas_fnb/serving/cached_chat.py](file:///d:/Project/Multi_agent/mas-llm-fnb/src/mas_fnb/serving/cached_chat.py) | Tầng trung gian phát lại cache hit hoặc stream từ orchestrator | `CachedChatService`, `_replay()`, `_generate()` |
| [src/mas_fnb/serving/semantic_cache.py](file:///d:/Project/Multi_agent/mas-llm-fnb/src/mas_fnb/serving/semantic_cache.py) | Cache câu hỏi ngữ nghĩa Cosine Sim $\ge 0.95$ trong $< 10\text{ms}$ | `SemanticCache`, `CacheLookupResult`, `get()`, `set()` |
| [src/mas_fnb/serving/clause_streamer.py](file:///d:/Project/Multi_agent/mas-llm-fnb/src/mas_fnb/serving/clause_streamer.py) | Buffer nhận diện ranh giới dấu câu, phát event `clause` cho Voice/TTS | `ClauseStreamBuffer`, `StreamChunk`, `feed()`, `flush()` |
| [src/mas_fnb/serving/gradio_app.py](file:///d:/Project/Multi_agent/mas-llm-fnb/src/mas_fnb/serving/gradio_app.py) | Giao diện Web tương tác khách hàng, sidebar hiển thị giỏ hàng & hóa đơn | `build_ui()`, `stream_chat()` |

---

## 5. ⚡ Bảng Đối chiếu 4 Tầng Cache (Multi-Tier Caching SLA)

Hệ thống kết hợp 4 tầng cache từ phần cứng đến bộ nhớ đệm ứng dụng để đạt tốc độ tối đa và giảm chi phí LLM:

```
Khách hỏi Query 
      │
      ▼
┌────────────────────────────────────────────────────────┐
│ Layer 4: Semantic & Session Cache (RAM Server)         │
│ • Exact Hash SHA-256: < 1ms                            │
│ • Dense Vector Cosine Sim >= 0.95: 0.19ms (< 10ms SLA) │
│ • Chi phí LLM: 0 tokens (Instant Replay)               │
└────────────────────────────────────────────────────────┘
      │ (Cache Miss)
      ▼
┌────────────────────────────────────────────────────────┐
│ Layer 3: Paged KV Cache (GPU VRAM - SGLang Serving)   │
│ • Longest Prefix Match (LPM) System Prompt & Menu      │
│ • Giảm prefill latency từ 1.2s xuống < 0.15s           │
└────────────────────────────────────────────────────────┘
      │ (Cache Miss)
      ▼
┌────────────────────────────────────────────────────────┐
│ Layer 2: Graph Vector & Embedding Cache (Neo4j & Disk) │
│ • DiskCache (.cache/embeddings/): hit 0s               │
│ • Neo4j Vector Indexes (HNSW / Flat Cosine)           │
└────────────────────────────────────────────────────────┘
      │ (Cache Miss)
      ▼
┌────────────────────────────────────────────────────────┐
│ Layer 1: Model Weights Cache (SSD Disk)                │
│ • models/weights/: Qwen2.5 GGUF/AWQ lưu offline        │
│ • Không bao giờ phải tải lại trọng số từ internet      │
└────────────────────────────────────────────────────────┘
```

---

## 6. 🏆 Bảng Tra cứu Luồng Nghiệp vụ Chính (Quick Cheat Sheet)

| Luồng nghiệp vụ | Điểm bắt đầu | Các component tham gia | Kết quả đầu ra |
| :--- | :--- | :--- | :--- |
| **Hỏi FAQ lặp lại** (ví dụ: *"Pass wifi là gì?"*) | `POST /chat` | [api.py](file:///d:/Project/Multi_agent/mas-llm-fnb/src/mas_fnb/serving/api.py) $\rightarrow$ [cached_chat.py](file:///d:/Project/Multi_agent/mas-llm-fnb/src/mas_fnb/serving/cached_chat.py) $\rightarrow$ [semantic_cache.py](file:///d:/Project/Multi_agent/mas-llm-fnb/src/mas_fnb/serving/semantic_cache.py) | Trả kết quả ngay trong **$0.19\text{ms}$**, phát sinh event `clause` cho TTS, 0 tokens LLM |
| **Đặt món & Tính tiền** (ví dụ: *"Cho 1 Phin Sữa Đá lớn"*) | `POST /chat` | [api.py](file:///d:/Project/Multi_agent/mas-llm-fnb/src/mas_fnb/serving/api.py) $\rightarrow$ [agent_orchestrator.py](file:///d:/Project/Multi_agent/mas-llm-fnb/src/mas_fnb/orchestrator/agent_orchestrator.py) $\rightarrow$ [router_agent.py](file:///d:/Project/Multi_agent/mas-llm-fnb/src/mas_fnb/router/router_agent.py) $\rightarrow$ [agent.py](file:///d:/Project/Multi_agent/mas-llm-fnb/src/mas_fnb/agents/order/agent.py) $\rightarrow$ [normalizer.py](file:///d:/Project/Multi_agent/mas-llm-fnb/src/mas_fnb/agents/order/normalizer.py) | Thêm vào giỏ hàng `CartState`, tính tiền chính xác 100%, tốc độ $> 1400\text{ tps}$ |
| **Tư vấn đồ uống & Sức khỏe** (ví dụ: *"Đồ uống ít béo không sữa"*) | `POST /chat` | [agent_orchestrator.py](file:///d:/Project/Multi_agent/mas-llm-fnb/src/mas_fnb/orchestrator/agent_orchestrator.py) $\rightarrow$ [consultant.py](file:///d:/Project/Multi_agent/mas-llm-fnb/src/mas_fnb/agents/consultant.py) $\rightarrow$ [graph_rag_retriever.py](file:///d:/Project/Multi_agent/mas-llm-fnb/src/mas_fnb/retrieval/graph_rag_retriever.py) $\rightarrow$ [reranker.py](file:///d:/Project/Multi_agent/mas-llm-fnb/src/mas_fnb/graph/reranker.py) | Trích xuất cẩm nang nội bộ, đối chiếu tiêu chuẩn đường/calo, trả lời grounded zero hallucination |
| **Cập nhật tài liệu mới** (Thả file vào `data/incoming/`) | File system event | [watcher.py](file:///d:/Project/Multi_agent/mas-llm-fnb/src/mas_fnb/graph/watcher.py) $\rightarrow$ [ingestion.py](file:///d:/Project/Multi_agent/mas-llm-fnb/src/mas_fnb/graph/ingestion.py) $\rightarrow$ [embedding.py](file:///d:/Project/Multi_agent/mas-llm-fnb/src/mas_fnb/graph/embedding.py) $\rightarrow$ [neo4j_repository.py](file:///d:/Project/Multi_agent/mas-llm-fnb/src/mas_fnb/graph/neo4j_repository.py) | Tự động parse, cắt chunk, tính embedding, de-duplicate và ghi vào Graph DB realtime |

---

## 7. 🎬 Luồng Mô phỏng Thực tế Chi tiết (Real-World Query Walkthrough)

Tài liệu chi tiết bóc tách từng mili-giây, JSON payload và câu lệnh Cypher khi khách hàng gửi câu hỏi thật tại:  
👉 **[Xem chi tiết tài liệu: real_user_query_flow_walkthrough.md](file:///d:/Project/Multi_agent/mas-llm-fnb/real_user_query_flow_walkthrough.md)**

### Tóm tắt Luồng Câu hỏi Đa ý định (Multi-Intent):
> **Câu hỏi**: *"Cho mình 1 Trà Thanh Đào size vừa, à mà quán có wifi không và pass là gì vậy?"*

1. **[api.py](file:///d:/Project/Multi_agent/mas-llm-fnb/src/mas_fnb/serving/api.py)** nhận POST request `{"query": "...", "session_id": "sess_101"}`.
2. **[semantic_cache.py](file:///d:/Project/Multi_agent/mas-llm-fnb/src/mas_fnb/serving/semantic_cache.py)**: Kiểm tra SHA-256 hash và vector cosine $\rightarrow$ **Cache Miss** (câu hỏi ghép mới).
3. **[router_agent.py](file:///d:/Project/Multi_agent/mas-llm-fnb/src/mas_fnb/router/router_agent.py)**: Chạy Qwen2.5-1.5B GGUF tách 2 segment:
   - `order`: *"Cho mình 1 Trà Thanh Đào size vừa"* $\rightarrow$ **[OrderAgent](file:///d:/Project/Multi_agent/mas-llm-fnb/src/mas_fnb/agents/order/agent.py)** tra [menu.csv](file:///d:/Project/Multi_agent/mas-llm-fnb/data/raw/menu.csv) lấy size `M` (49.000đ), cập nhật `CartState`.
   - `faq`: *"quán có wifi không và pass là gì vậy?"* $\rightarrow$ **[FaqAgent](file:///d:/Project/Multi_agent/mas-llm-fnb/src/mas_fnb/agents/faq.py)** gọi [graph_rag_retriever.py](file:///d:/Project/Multi_agent/mas-llm-fnb/src/mas_fnb/retrieval/graph_rag_retriever.py).
4. **[graph_rag_retriever.py](file:///d:/Project/Multi_agent/mas-llm-fnb/src/mas_fnb/retrieval/graph_rag_retriever.py)**:
   - Quét `chunk_vector_idx` $\rightarrow$ Trích xuất chunk ID `chunk_tien_ich_vi_000`.
   - Duyệt `[:MENTIONS]` lấy Entity `ent_wifi`.
   - [reranker.py](file:///d:/Project/Multi_agent/mas-llm-fnb/src/mas_fnb/graph/reranker.py): BGE Reranker v2 chấm điểm $0.942 \ge 0.70$ $\rightarrow$ Trả về context chuẩn xác.
5. **[clause_streamer.py](file:///d:/Project/Multi_agent/mas-llm-fnb/src/mas_fnb/serving/clause_streamer.py)**: Gom token stream, phát hiện ranh giới dấu câu `.` $\rightarrow$ Bắn event SSE `clause` cho Voice/TTS engine phát âm thanh ngay lập tức.
6. **Lượt 2 (Cache Hit)**: Khách hỏi tiếp *"Pass wifi là gì bạn ơi?"* $\rightarrow$ Cosine Similarity $\ge 0.95 \implies$ **Cache Hit trong $0.19\text{ms}$**, chi phí **0 tokens LLM**!

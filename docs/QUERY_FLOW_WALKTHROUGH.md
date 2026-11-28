# 🎬 LUỒNG THỰC TẾ CHI TIẾT KHI USER HỎI THẬT (REAL-WORLD USER QUERY WALKTHROUGH)

> **Dự án**: Multi-Agent System F&B — Highlands Coffee AI Assistant (`mas-llm-fnb`)  
> **Mục tiêu**: Bóc tách chính xác từng mili-giây, từng biến số dữ liệu JSON, từng câu lệnh Cypher và các file mã nguồn được kích hoạt khi một khách hàng thực tế gửi câu hỏi vào hệ thống.

---

## 📌 KỊCH BẢN 1: CÂU HỎI ĐA Ý ĐỊNH (MULTI-INTENT: ORDER + FAQ)

### 💬 Câu hỏi khách hàng:
> **User**: *"Cho mình 1 Trà Thanh Đào size vừa, à mà quán có wifi không và pass là gì vậy?"*  
> *(Khách hàng vừa muốn **gọi món** vừa muốn **hỏi tiện ích wifi** trong cùng một câu nói)*

---

### 1.1. Sơ đồ Pipeline Dạng Khối (Chi tiết INPUT & OUTPUT từng khối)

```mermaid
flowchart TD
    classDef gate fill:#e8f5e9,stroke:#2e7d32,stroke-width:2px;
    classDef route fill:#fff3e0,stroke:#ef6c00,stroke-width:2px;
    classDef agent fill:#f3e5f5,stroke:#6a1b9a,stroke-width:2px;
    classDef rag fill:#e0f2f1,stroke:#00796b,stroke-width:2px;
    classDef stream fill:#fce4ec,stroke:#ad1457,stroke-width:2px;
    classDef client fill:#e3f2fd,stroke:#1565c0,stroke-width:2px;

    B1["🚪 KHỐI 1: API GATEWAY & SEMANTIC CACHE
    📥 INPUT: 'Cho mình 1 Trà Thanh Đào size vừa, à mà quán có wifi không?'
    ⚙️ XỬ LÝ: Kiểm tra Hash SHA-256 & Vector Cosine Sim >= 0.95
    📤 OUTPUT: Query (nếu Miss) HOẶC Câu trả lời lưu sẵn (nếu Hit)"]:::gate

    B2["🧭 KHỐI 2: ROUTER AGENT (QWEN2.5 GGUF)
    📥 INPUT: Query thô từ Khối 1
    ⚙️ XỬ LÝ: Phân loại ý định & Bóc tách đa mục tiêu
    📤 OUTPUT: 
    • Segment 1: {intent: 'order', text: 'Cho mình 1 Trà Thanh Đào size vừa'}
    • Segment 2: {intent: 'faq', text: 'quán có wifi không và pass là gì?'}"]:::route

    B3A["🛒 KHỐI 3A: ORDER AGENT
    📥 INPUT: 'Cho mình 1 Trà Thanh Đào size vừa' + Giỏ hàng hiện tại
    ⚙️ XỬ LÝ: Chuẩn hóa tên/size/giá theo menu & Thêm vào giỏ
    📤 OUTPUT: 
    • Giỏ hàng mới: [1x Trà Thanh Đào (M) - 49.000đ]
    • Lời thoại: 'Dạ em đã thêm 1 Trà Thanh Đào size M vào giỏ.'"]:::agent

    B3B["🕸️ KHỐI 3B: GRAPH RAG RETRIEVER
    📥 INPUT: 'quán có wifi không và pass là gì?'
    ⚙️ XỬ LÝ: Vector Search -> Graph Expansion (Neo4j) -> Reranker cutoff >= 0.70
    📤 OUTPUT: Context chuẩn xác: 'Wifi: Highlands Coffee, Pass: highlands2026'"]:::rag

    B3C["🤖 KHỐI 3C: FAQ GENERATOR LLM
    📥 INPUT: Context chuẩn xác từ Khối 3B + Prompt FAQ
    ⚙️ XỬ LÝ: Sinh lời thoại tự nhiên dựa trên tài liệu quán
    📤 OUTPUT: Luồng Token: 'Dạ mật khẩu wifi quán là highlands2026...'"]:::rag

    B4["🔊 KHỐI 4: CLAUSE STREAM BUFFER
    📥 INPUT: Luồng token sinh ra từ Khối 3A và 3C
    ⚙️ XỬ LÝ: Gom token, tách theo ranh giới dấu câu [ . , ? ! \\n ]
    📤 OUTPUT: 
    • Event message: Từng token chữ cho Web UI hiển thị gõ
    • Event clause: Từng câu hoàn chỉnh cho Loa/TTS đọc ngay"]:::stream

    B5["📱 KHỐI 5: CLIENT & PERSISTENCE
    📥 INPUT: Luồng SSE Events (message, clause) + Trạng thái giỏ hàng
    ⚙️ XỬ LÝ: Hiển thị chat, loa phát âm thanh & Lưu database
    📤 OUTPUT: Hoàn tất phiên tương tác (Event: done [DONE])"]:::client

    %% Đường truyền dữ liệu
    B1 -->|"Cache Miss"| B2
    B1 -.->|"Cache Hit (0.19ms)"| B4
    B2 -->|"Nhánh Order"| B3A
    B2 -->|"Nhánh FAQ"| B3B
    B3B -->|"Đưa context"| B3C
    B3A -->|"Câu xác nhận Order"| B4
    B3C -->|"Token stream FAQ"| B4
    B4 -->|"SSE Streams"| B5
```

---

### 1.2. Sơ đồ Tuần tự Chi tiết (Sequence Diagram)

```mermaid
sequenceDiagram
    autonumber
    actor User as 👤 Khách hàng (Web UI / Voice Client)
    participant API as 🚪 FastAPI /chat<br/>(src/mas_fnb/serving/api.py)
    participant CacheSvc as ⚡ CachedChatService<br/>(src/mas_fnb/serving/cached_chat.py)
    participant SemCache as 🧠 SemanticCache<br/>(src/mas_fnb/serving/semantic_cache.py)
    participant Orch as 🎼 AgentOrchestrator<br/>(src/mas_fnb/orchestrator/agent_orchestrator.py)
    participant Router as 🧭 RouterAgent<br/>(src/mas_fnb/router/router_agent.py)
    participant OrderAg as 🛒 OrderAgent<br/>(src/mas_fnb/agents/order/agent.py)
    participant FaqAg as ℹ️ FaqAgent<br/>(src/mas_fnb/agents/faq.py)
    participant Retriever as 🕸️ GraphRagRetriever<br/>(src/mas_fnb/retrieval/graph_rag_retriever.py)
    participant GraphDB as 🗄️ Neo4j / InMemory<br/>(src/mas_fnb/graph/neo4j_repository.py)
    participant Reranker as ⚖️ BGEReranker<br/>(src/mas_fnb/graph/reranker.py)
    participant ClauseBuf as 🔊 ClauseStreamer<br/>(src/mas_fnb/serving/clause_streamer.py)
    participant Session as 💾 SessionStore<br/>(src/mas_fnb/memory/session_store.py)

    User->>API: 1. POST /chat {"query": "Cho mình 1 Trà Thanh Đào size vừa, à mà quán có wifi không và pass là gì vậy?", "session_id": "sess_101"}
    API->>CacheSvc: 2. stream(query, session_id="sess_101")
    CacheSvc->>SemCache: 3. get(query)
    Note over SemCache: Kiểm tra SHA-256 Hash & Cosine >= 0.95<br/>-> Kết quả: MISS (câu ghép đa ý định)
    SemCache-->>CacheSvc: CacheLookupResult(hit=False)

    CacheSvc->>Orch: 4. stream(query, session_id="sess_101")
    Orch->>Router: 5. route_and_split(query)
    Note over Router: Chạy mô hình Qwen2.5-1.5B GGUF (< 50ms)<br/>Phân tích ngữ nghĩa tiếng Việt
    Router-->>Orch: 6. actions=['order', 'faq']<br/>segments=[<br/>  {"intent": "order", "text": "Cho mình 1 Trà Thanh Đào size vừa"},<br/>  {"intent": "faq", "text": "quán có wifi không và pass là gì vậy?"}<br/>]
    Orch-->>API: 7. SSE event: route (data: "order, faq")

    rect rgb(255, 245, 235)
    Note over Orch,OrderAg: GIAI ĐOẠN A: XỬ LÝ ĐẶT MÓN (ORDER AGENT)
    Orch->>OrderAg: 8. stream_step("Cho mình 1 Trà Thanh Đào size vừa", session)
    OrderAg->>OrderAg: OrderNormalizer đối chiếu menu.csv:<br/>- Tên món: "Trà Thanh Đào"<br/>- Size: "vừa" -> "M"<br/>- Giá: 49.000 VNĐ
    OrderAg->>Session: 9. session.cart.add_item("Trà Thanh Đào", size="M", price=49000)
    OrderAg-->>Orch: 10. Yield message: "Dạ em đã thêm 1 Trà Thanh Đào (size M - 49.000đ) vào giỏ hàng."
    end

    rect rgb(235, 248, 255)
    Note over Orch,Reranker: GIAI ĐOẠN B: TRUY HỒI TRI THỨC GRAPH RAG (FAQ AGENT)
    Orch->>FaqAg: 11. stream_step("quán có wifi không và pass là gì vậy?", session)
    FaqAg->>Retriever: 12. search("quán có wifi không và pass là gì vậy?")
    Retriever->>Retriever: Tính vector embedding 768-dim qua Gemini / Offline Math
    
    par Dual Vector Search
        Retriever->>GraphDB: search_chunks_vector(vector, top_k=6)
        Retriever->>GraphDB: search_menu_items_vector(vector, top_k=6)
    end
    GraphDB-->>Retriever: Trả về Chunk ID 'chunk_tien_ich_vi_000' (Q: Pass wifi là gì? A: highlands2026...)

    Note over Retriever,GraphDB: Graph Expansion: Duyệt [:NEXT] & [:MENTIONS]<br/>-> Gom thực thể Entity 'ent_wifi' & đoạn văn liền kề
    Retriever->>Reranker: 13. rerank(query, candidates)
    Note over Reranker: Cross-Encoder chấm điểm xác suất:<br/>Candidate 1: Score = 0.942 (>= 0.70 -> ĐẠT)
    Reranker-->>Retriever: Grounded Context chính xác 100%
    Retriever-->>FaqAg: 14. Context trả về FaqAgent
    end

    rect rgb(240, 255, 240)
    Note over FaqAg,ClauseBuf: GIAI ĐOẠN C: STREAMING TỪNG TOKEN & EMIT MỆNH ĐỀ CHO TTS
    FaqAg->>FaqAg: LLM Generator tạo câu trả lời
    loop Từng token sinh ra từ LLM
        FaqAg-->>API: 15. SSE event: message (token: "Dạ") -> Web UI gõ chữ
        CacheSvc->>ClauseBuf: 16. feed("Dạ")
        Note over ClauseBuf: Gom các từ, nhận diện ranh giới dấu câu [.]
        opt Hoàn thành mệnh đề: "Dạ mật khẩu wifi là highlands2026."
            ClauseBuf-->>API: 17. SSE event: clause (data: "Dạ mật khẩu wifi là highlands2026.")
            API-->>User: 18. 🎧 Voice TTS Engine phát âm thanh ngay lập tức!
        end
    end
    end

    Orch->>Session: 19. Cập nhật lịch sử lượt chat & trạng thái giỏ hàng
    Orch-->>API: 20. SSE event: done (data: "[DONE]")
    API-->>User: 21. Hoàn tất stream toàn bộ lượt thoại
```

---

### 1.3. Dữ liệu Chi tiết Biến đổi Qua Từng Tầng Mã Nguồn

#### 🔹 Bước 1: Request nhận tại [api.py](file:///d:/Project/Multi_agent/mas-llm-fnb/src/mas_fnb/serving/api.py)
```json
{
  "query": "Cho mình 1 Trà Thanh Đào size vừa, à mà quán có wifi không và pass là gì vậy?",
  "session_id": "sess_101"
}
```

#### 🔹 Bước 2: Phân tách ý định tại [router_agent.py](file:///d:/Project/Multi_agent/mas-llm-fnb/src/mas_fnb/router/router_agent.py)
Mô hình `Qwen2.5-1.5B-Instruct` chạy prompt phân loại intent, trả về JSON có cấu trúc:
```json
{
  "actions": ["order", "faq"],
  "segments": [
    {
      "intent": "order",
      "text": "Cho mình 1 Trà Thanh Đào size vừa"
    },
    {
      "intent": "faq",
      "text": "quán có wifi không và pass là gì vậy?"
    }
  ]
}
```

#### 🔹 Bước 3: Chuẩn hóa & Cập nhật Giỏ hàng tại [order/agent.py](file:///d:/Project/Multi_agent/mas-llm-fnb/src/mas_fnb/agents/order/agent.py)
- Module [normalizer.py](file:///d:/Project/Multi_agent/mas-llm-fnb/src/mas_fnb/agents/order/normalizer.py) quét dữ liệu [menu.csv](file:///d:/Project/Multi_agent/mas-llm-fnb/data/raw/menu.csv):
  - Tìm thấy: `item_name="Trà Thanh Đào"`, danh mục `Trà`, kích thước `M`, giá `49.000 VNĐ`.
- Cập nhật phiên tại [session_store.py](file:///d:/Project/Multi_agent/mas-llm-fnb/src/mas_fnb/memory/session_store.py):
```json
{
  "session_id": "sess_101",
  "cart": {
    "items": [
      {
        "name": "Trà Thanh Đào",
        "size": "M",
        "quantity": 1,
        "price_vnd": 49000
      }
    ],
    "total_vnd": 49000
  }
}
```

#### 🔹 Bước 4: Truy vấn Knowledge Base tại [graph_rag_retriever.py](file:///d:/Project/Multi_agent/mas-llm-fnb/src/mas_fnb/retrieval/graph_rag_retriever.py)
1. **Embedding**: Chuỗi `"quán có wifi không và pass là gì vậy?"` được [embedding.py](file:///d:/Project/Multi_agent/mas-llm-fnb/src/mas_fnb/graph/embedding.py) chuyển đổi thành vector 768 chiều.
2. **Neo4j Cypher Traversal**:
```cypher
CALL db.index.vector.queryNodes('chunk_vector_idx', 6, $embedding)
YIELD node AS c, score
MATCH (c)-[:MENTIONS]->(e:Entity)
RETURN c.id, c.text, e.name, score
```
3. **Kết quả trích xuất**:
   - `ChunkNode(id='chunk_tien_ich_vi_000', text='Q: Quán có wifi không và mật khẩu là gì?\nA: Highlands Coffee cung cấp wifi miễn phí tại tất cả cửa hàng. Tên mạng: Highlands Coffee, Mật khẩu: highlands2026.')`
4. **BGE Reranking**: [reranker.py](file:///d:/Project/Multi_agent/mas-llm-fnb/src/mas_fnb/graph/reranker.py) tính điểm liên quan:
   $$\text{CrossEncoder}(\text{Query}, \text{ChunkText}) = 0.942 \ge 0.70 \implies \text{ĐƯỢC GIỮ LẠI}$$

#### 🔹 Bước 5: Server-Sent Events (SSE) Stream gửi về Trình duyệt
Dữ liệu stream thời gian thực theo chuẩn HTTP `text/event-stream`:
```text
event: route
data: order, faq

event: message
data: Dạ em đã thêm 1 Trà Thanh Đào (size M - 49.000đ) vào giỏ hàng. 

event: clause
data: Dạ em đã thêm 1 Trà Thanh Đào (size M - 49.000đ) vào giỏ hàng.

event: message
data: Về mạng internet, quán có wifi miễn phí với tên mạng là "Highlands Coffee", mật khẩu là "highlands2026" bạn nhé!

event: clause
data: Về mạng internet, quán có wifi miễn phí với tên mạng là "Highlands Coffee", mật khẩu là "highlands2026" bạn nhé!

event: done
data: [DONE]
```

---

## ⚡ KỊCH BẢN 2: CÂU HỎI LẶP LẠI KÍCH HOẠT SEMANTIC CACHE HIT (< 1ms)

### 💬 Câu hỏi tiếp theo của khách:
> **User**: *"Pass wifi là gì bạn ơi?"*  
> *(Câu hỏi khác chữ nhưng **cùng ngữ nghĩa 100%** với thông tin FAQ đã hỏi)*

---

### 2.1. Sơ đồ Tuần tự Cache Hit Siêu Tốc (Fast-Path Sequence)

```mermaid
sequenceDiagram
    autonumber
    actor User as 👤 Khách hàng (Lượt 2)
    participant API as 🚪 FastAPI /chat<br/>(api.py)
    participant CacheSvc as ⚡ CachedChatService<br/>(cached_chat.py)
    participant SemCache as 🧠 SemanticCache<br/>(semantic_cache.py)
    participant ClauseBuf as 🔊 ClauseStreamer<br/>(clause_streamer.py)

    User->>API: 1. POST /chat {"query": "Pass wifi là gì bạn ơi?", "session_id": "sess_101"}
    API->>CacheSvc: 2. stream(query, session_id="sess_101")
    CacheSvc->>SemCache: 3. get("Pass wifi là gì bạn ơi?")
    
    rect rgb(240, 255, 240)
    Note over SemCache: Fast-Path 1: Hash SHA-256 Miss<br/>Slow-Path 2: Cosine Similarity Vector Search<br/>cos_sim(vec_mới, vec_cũ) = 0.968 >= 0.95 (NGƯỠNG THRESHOLD)
    SemCache-->>CacheSvc: 4. CacheLookupResult(hit=True, similarity=0.968, latency=0.19ms)
    end

    Note over CacheSvc,API: BỎ QUA TOÀN BỘ ROUTER, GRAPH RAG & LLM GENERATOR!
    CacheSvc-->>API: 5. SSE event: route (data: "faq (cache)")
    CacheSvc-->>API: 6. SSE event: message (data: "Dạ Highlands Coffee cung cấp wifi miễn phí...")
    CacheSvc->>ClauseBuf: 7. feed(cached_answer) + flush()
    ClauseBuf-->>API: 8. SSE event: clause (data: "Dạ Highlands Coffee cung cấp wifi miễn phí...")
    CacheSvc-->>API: 9. SSE event: done (data: "[DONE]")
    
    API-->>User: 10. Trả lời ngay tức khắc trong 0.19ms (Chi phí: 0 tokens LLM!)
```

---

## 🩺 KỊCH BẢN 3: TƯ VẤN SỨC KHỎE DỰA TRÊN CẨM NANG NỘI BỘ (CONSULTANT + DOCS)

### 💬 Câu hỏi khách hàng:
> **User**: *"Mình bị tiểu đường và sợ béo thì nên uống món nào ở quán?"*

---

### 3.1. Luồng xử lý chuyên sâu qua Cẩm nang Vận hành & Tiêu chuẩn ATTP

1. **Phân loại**: [RouterAgent](file:///d:/Project/Multi_agent/mas-llm-fnb/src/mas_fnb/router/router_agent.py) nhận diện intent `consultant`.
2. **Graph RAG Retrieval**:
   - Truy vấn quét qua 53 chunks tài liệu trong [data/documents/](file:///d:/Project/Multi_agent/mas-llm-fnb/data/documents/):
     - [beverage_standards_and_flavor_guide.md](file:///d:/Project/Multi_agent/mas-llm-fnb/data/documents/beverage_standards_and_flavor_guide.md): Trích xuất quy chuẩn đồ uống ít calo, không đường sữa đặc.
     - [highlands_store_operations_handbook.md](file:///d:/Project/Multi_agent/mas-llm-fnb/data/documents/highlands_store_operations_handbook.md): Quy chuẩn pha chế theo yêu cầu 0% đường.
3. **Graph Expansion**:
   - Từ Chunk tài liệu $\rightarrow$ duyệt quan hệ `[:MENTIONS]` tới các Entity: `Trà Sen Vàng`, `Phin Đen Đá`, `Americano`.
   - Duyệt `[:BELONGS_TO]` tìm giá tiền và size tương ứng trong thực đơn.
4. **Late Reranking**: [BGEReranker](file:///d:/Project/Multi_agent/mas-llm-fnb/src/mas_fnb/graph/reranker.py) loại bỏ các gợi ý ngọt béo (Freeze, Cà phê sữa).
5. **Câu trả lời Grounded**:
   > *"Dạ chào bạn, đối với khách hàng ăn kiêng hoặc có chỉ số đường huyết cần kiểm soát, Highlands Coffee xin tư vấn 2 dòng sản phẩm phù hợp nhất:*  
   > *1. **Phin Đen Đá (hoặc Americano)**: Không chứa sữa đặc, vị đậm đà nguyên bản và bạn có thể yêu cầu pha 0% đường (chỉ ~5-10 calories).*  
   > *2. **Trà Trái Cây Không Lớp Kem Macchiato (Trà Thanh Đào / Trà Tuyết)**: Yêu cầu nhân viên pha giảm 70% đường hoặc không đường để giữ trọn vị thanh mát tự nhiên."*

---

## 📊 BẢNG TỔNG KẾT SO SÁNH CÁC KỊCH BẢN THỰC TẾ

| Tiêu chí so sánh | Kịch bản 1: Đa ý định (Order + FAQ) | Kịch bản 2: Semantic Cache Hit | Kịch bản 3: Tư vấn Cẩm nang (Consultant) |
| :--- | :--- | :--- | :--- |
| **Độ trễ phản hồi (Latency)** | $5.4\text{s} - 7.2\text{s}$ (Sinh LLM + RAG) | **$0.19\text{ms}$** (Tức thì) | $6.5\text{s} - 11.5\text{s}$ (Phân tích sâu) |
| **Số token LLM tiêu tốn** | $\approx 250\text{ tokens}$ | **$0\text{ tokens}$ ($0) | $\approx 350\text{ tokens}$ |
| **Component kích hoạt** | Router, Order, Faq, GraphRAG, Neo4j, TTS | SemanticCache, ClauseStreamer | Router, Consultant, Documents, BGE Reranker |
| **Độ chính xác thông tin** | 100% khớp giá menu và pass wifi | 100% đồng nhất câu trả lời chuẩn | 100% trích xuất từ Handbook nội bộ |
| **Phát âm thanh TTS** | Có (ngay khi xong mệnh đề đầu) | Có (ngay lập tức trong $< 1\text{ms}$) | Có (ngay khi xong mệnh đề đầu) |

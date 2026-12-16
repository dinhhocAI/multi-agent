# MAS-LLM-FNB

Multi-Agent LLM system for Highlands Coffee F&B ordering, drink consultation, store FAQ, payment confirmation, and kitchen/cashier operations (supporting Vietnamese and English).

## Current Architecture

```mermaid
flowchart TD
    UI["Gradio Web UI (Port 7860)"] -->|"POST /chat (SSE)"| API["FastAPI Gateway (Port 8000)"]
    API --> Cache["CachedChatService + SemanticCache (FAQ hits)"]
    Cache -->|"Cache Miss"| Router["RouterAgent (Qwen2.5-1.5B-Instruct Q4_K_M GGUF / FallbackLlama)"]
    Router -->|"Segments + Intents"| Orch["AgentOrchestrator (Parallel asyncio + RequestQueue)"]

    Orch --> Order["OrderAgent"]
    Orch --> Consult["ConsultantAgent"]
    Orch --> FAQ["FAQAgent"]
    Orch --> Chat["ChitchatAgent"]

    Order --> OrderSvc["OrderService (Cart, VND Pricing, Combos, VietQR)"]
    Consult --> GraphRAG["GraphRagRetriever (In-Memory / Neo4j + Gemini Embeddings + Lexical + Optional BGEReranker)"]
    FAQ --> GraphRAG

    Orch --> Session["SessionStore (data/sessions/*.json) + GeminiSessionSummarizer"]
    API --> Webhook["SePay Webhook (/payment/webhook)"]
    API --> KDS["KDS & Daily Revenue (/kitchen/*)"]
    Webhook --> Session
    KDS --> Session
```

## Implemented Capabilities

### 1. Local Multi-Intent Router (`src/mas_fnb/router/router_agent.py`)
- Uses a local `Qwen2.5-1.5B-Instruct` quantized GGUF (`Q4_K_M`) model via `llama-cpp-python` (configurable with `ROUTER_MODEL_PATH`, falling back to `FallbackLlama` if `llama-cpp-python` or the GGUF weights are unavailable).
- Classifies each user message into structured `actions` and `segments` across four intents: `order`, `consultant`, `faq`, and `ignore`, using up to the last 6 conversation messages for context.
- Includes dropped-span recovery (`_recover_dropped_spans`) for multi-intent utterances, intent synonym resolution (`checkout`/`bill`/`cart` -> `order`), short-reply heuristics, and an in-memory cache (capacity 128) for history-free queries.

### 2. Parallel Multi-Agent Orchestrator (`src/mas_fnb/orchestrator/`)
- **`AgentOrchestrator` (`agent_orchestrator.py`)**: Groups non-`ignore` segments by intent, dispatches matching sub-agents concurrently via `asyncio.create_task`, scopes multi-intent turns so parallel peer agents do not overlap, and streams ordered responses per segment.
- **`RequestQueue` (`request_queue.py`)**: FIFO async queue limiting concurrent Gemini API calls with configurable concurrency, timeout, and exponential backoff retries.
- **`TurnLogger` (`turn_logger.py`)**: Records turn-level routes, execution plans, events, cart summaries, and logs.

### 3. Four Specialized Sub-Agents (`src/mas_fnb/agents/`)
- **`OrderAgent` (`order/agent.py`, `order/schema.py`, `order/service.py`)**:
  - Extracts structured JSON (`RawOrderRequest`) via Gemini and normalizes actions (`ADD`, `REMOVE`, `CHANGE_SIZE`, `CHECKOUT`, `CLEAR_CART`), sizes (`S`, `M`, `L`), and payment methods (`bank_transfer`, `cash`, `card`).
  - Executes deterministic cart state and VND pricing calculations outside the LLM in `OrderService`, supporting Vietnamese/English culinary aliases, size/generic-category clarification prompts, unavailable-item handling (explicitly 0 VND), and automatic combo-savings hints (`Combo Hứng Khởi`, `Combo Chuyện Trò`).
  - Generates dynamic VietQR payment instructions on `bank_transfer` checkout and delegates/compounds consultation requests to `ConsultantAgent` when needed.
- **`ConsultantAgent` (`consultant.py`)**: Recommends drinks and food based on preferences, weather, or pairing needs, grounded in the full menu catalog (`consultant_catalog_context`) and `GraphRagRetriever`.
- **`FAQAgent` (`faq.py`)**: Answers store questions (Wi-Fi, opening hours, amenities, policies, payment methods) grounded in `GraphRagRetriever`.
- **`ChitchatAgent` (`chitchat.py`)**: Handles greetings, assistant identity questions, thanks, and off-topic turns.
- **`BaseSubAgent` (`base.py`)**: Shared Gemini REST client (`v1beta` `generateContent`) supporting ordered model fallbacks (`GEMINI_MODEL`, `GEMINI_FALLBACK_MODELS`) and API-key rotation on HTTP `429` (`GEMINI_API_KEYS`).

### 4. Hybrid Graph-RAG & Knowledge Base (`src/mas_fnb/graph/`, `src/mas_fnb/retrieval/`)
- **Canonical Runtime Data**:
  - `data/raw/menu.csv`: 67 menu SKUs across 31 unique items and 7 categories (`Bánh`, `Bánh mì que`, `Combo`, `Cà phê phin`, `Freeze`, `PhinDi`, `Trà`).
  - `data/raw/faq.csv`: 158 store FAQ Q&A entries.
  - `data/documents/`: 3 Markdown handbooks (`beverage_standards_and_flavor_guide.md`, `consultant_flavor_and_pairing_guide.md`, `highlands_store_operations_handbook.md`).
- **Retrieval Pipeline (`GraphRagRetriever` + `HybridRetriever`)**:
  - Embeds queries and corpus nodes with Gemini `models/gemini-embedding-001` (persisted via `diskcache` in `.cache/embeddings`, with deterministic offline hashed-vector fallback when no API key is set).
  - Expands vector hits along Knowledge Graph edges (`BELONGS_TO`, `NEXT`/`PREV`, `MENTIONS`), merges with lexical (keyword overlap) results, and optionally applies `BGEReranker` (`BAAI/bge-reranker-v2-m3` when `sentence-transformers` is installed, falling back to heuristic scoring otherwise).
  - Supports zero-DB `InMemoryGraphRepository` (`GRAPH_BACKEND=memory`, default) and optional Neo4j via `Neo4jGraphRepository` (`GRAPH_BACKEND=neo4j`).

### 5. Semantic Cache & SSE Streaming (`src/mas_fnb/serving/`)
- **`SemanticCache` (`semantic_cache.py`) & `CachedChatService` (`cached_chat.py`)**: Two-tier cache (exact SHA-256 hash + cosine similarity `>= 0.95`, LRU max 500 entries, 24h TTL) applied to cacheable `faq` responses so `order` and `consultant` turns always reflect live cart and conversation state.
- **SSE Event Stream & Clause Buffer (`api.py`, `clause_streamer.py`)**: Emits `route`, `agent_start`, `tool_start`, `tool_end`, `agent_end`, `message`, `clause` (from `ClauseStreamBuffer`), `error`, and `done` events.

### 6. Session Persistence, VietQR / SePay & 3-Tab Gradio Web UI
- **Session Persistence (`src/mas_fnb/memory/`)**: Persists conversation history, cart items, and multi-order payment/kitchen states as JSON files in `data/sessions/`, with background cleanup and automatic history summarization via `GeminiSessionSummarizer`.
- **VietQR & SePay Integration**: Generates `HLxxxxxx` order codes with `img.vietqr.io` QR URLs and confirms bank transfers automatically via `POST /payment/webhook`.
- **Gradio Web UI (`src/mas_fnb/serving/gradio_app.py`, port `7860`)**: Connects to the FastAPI backend over HTTP/SSE (`MAS_BACKEND_URL`) with automatic in-process fallback if the backend server is not running separately:
  1. **Chatbot & Multi-Agent Execution Monitor**: Split chat interface with live router, sub-agent, and tool execution trace plus 3-second polling for payment and kitchen notifications.
  2. **Kitchen / Cashier Display (KDS)**: Real-time order board supporting `PENDING_PAYMENT` -> `PREPARING` -> `COMPLETED` transitions, order cancellation, completed-order archiving, and a guard preventing manual confirmation of unpaid QR bank transfers.
  3. **Daily Revenue Report**: Daily breakdown of paid orders, items sold, and revenue by payment method.

## Repository Structure

```text
mas-llm-fnb/
├── main.py                         # FastAPI/Uvicorn backend entrypoint (port 8000)
├── Dockerfile                      # Container image definition
├── docker-compose.yml              # Two-service stack: backend (8000) + web (7860)
├── pyproject.toml                  # Project metadata & dependencies
├── requirements.txt                # Runtime Python dependencies
├── .env.example                    # Environment variable template
├── data/
│   ├── raw/
│   │   ├── menu.csv                # 67 menu SKUs (31 items, 7 categories)
│   │   └── faq.csv                 # 158 FAQ entries
│   └── documents/                  # Beverage, pairing, and store operations guides
├── src/mas_fnb/
│   ├── config.py                   # Paths, Gemini, Neo4j, cache, and VietQR/SePay settings
│   ├── router/                     # RouterAgent (Qwen2.5-1.5B GGUF + FallbackLlama)
│   ├── orchestrator/               # AgentOrchestrator, RequestQueue, TurnLogger
│   ├── agents/                     # BaseSubAgent, OrderAgent (order/), ConsultantAgent, FAQAgent, ChitchatAgent, prompts
│   ├── graph/                      # Graph models, InMemory/Neo4j repositories, ingestion, seeder, embedding, reranker
│   ├── memory/                     # SessionStore, SessionState, Cart, GeminiSessionSummarizer
│   ├── retrieval/                  # MenuRepository, FaqRepository, HybridRetriever, GraphRagRetriever
│   └── serving/                    # FastAPI api.py, CachedChatService, SemanticCache, ClauseStreamBuffer, Gradio UI
├── scripts/
│   ├── seed_graph.py               # CLI to seed In-Memory or Neo4j graph from CSV/docs
│   ├── benchmark_latency.py        # TTFT, end-to-end latency & semantic cache benchmark
│   └── augment_router_dataset.py   # LLM-assisted router training dataset generator
├── tests/                          # Unit test suite (7 modules, 152 tests)
└── docs/                           # Architecture notes, walkthroughs, latency reports, diagrams
```

> **Note:** Local GGUF router weights (`models/model_router_gguf/`) and runtime session files (`data/sessions/`) are stored outside Git.

## API Endpoints

Implemented in [src/mas_fnb/serving/api.py](src/mas_fnb/serving/api.py):

| Method & Path | Description |
|---|---|
| `GET /health` | Service health check (`{"status": "ok"}`) |
| `POST /chat` | Streams multi-agent responses and execution events via `text/event-stream` (SSE) |
| `POST /payment/webhook` | Receives SePay bank-transfer webhooks (`Authorization: Apikey <SEPAY_API_KEY>`) and marks matching `HL*` orders as `PAID` / `PREPARING` |
| `GET /payment/status/{session_id}` | Returns current payment/kitchen state and queued order notifications for a session |
| `GET /kitchen/orders` | Lists active and non-archived KDS orders |
| `POST /kitchen/orders/{order_code}/advance` | Advances kitchen status (`PENDING_PAYMENT` -> `PREPARING` -> `COMPLETED`; blocks unpaid QR orders) |
| `POST /kitchen/orders/{order_code}/cancel` | Cancels an order from the KDS/cashier board |
| `POST /kitchen/orders/clear-completed` | Archives completed orders from the KDS board while keeping revenue records |
| `GET /kitchen/revenue` | Returns daily paid order and item revenue report (optional `?date=YYYY-MM-DD`) |

## Configuration

Copy `.env.example` to `.env` and configure as needed:

| Variable | Default / Example | Purpose |
|---|---|---|
| `GEMINI_API_KEY` | — | Primary Google Gemini API key |
| `GEMINI_API_KEYS` | — | Optional comma-separated Gemini keys for `429` rotation |
| `GEMINI_MODEL` | `models/gemini-3.5-flash-lite` | Primary Gemini generation model |
| `GEMINI_FALLBACK_MODELS` | `models/gemini-flash-lite-latest,...` | Comma-separated fallback models |
| `GEMINI_EMBED_MODEL` | `models/gemini-embedding-001` | Embedding model for Graph-RAG & `SemanticCache` |
| `ROUTER_MODEL_PATH` | `models/model_router_gguf/Qwen2.5-1.5B-Instruct.Q4_K_M.gguf` | Path to local GGUF router weights |
| `GRAPH_BACKEND` | `memory` | `memory` (NetworkX/In-Memory) or `neo4j` |
| `NEO4J_URI`, `NEO4J_USERNAME`, `NEO4J_PASSWORD`, `NEO4J_DATABASE` | `bolt://localhost:7687`, `neo4j` | Neo4j connection settings when `GRAPH_BACKEND=neo4j` |
| `SEMANTIC_CACHE_THRESHOLD` | `0.95` | Cosine similarity threshold for `SemanticCache` |
| `RERANK_THRESHOLD` | `0.70` | Relevance threshold for `BGEReranker` |
| `PAYMENT_BANK_BIN`, `PAYMENT_ACCOUNT_NO`, `PAYMENT_ACCOUNT_NAME` | `970418` (BIDV) | VietQR bank account configuration |
| `SEPAY_API_KEY` | — | Optional webhook verification key (`Apikey <key>`) |
| `BACKEND_HOST`, `BACKEND_PORT` | `127.0.0.1`, `8000` | FastAPI/Uvicorn bind host and port |
| `MAS_BACKEND_URL` | `http://127.0.0.1:8000/chat` | Backend `/chat` URL used by the Gradio UI |
| `GRADIO_SERVER_PORT`, `GRADIO_SHARE` | `7860`, `false` | Gradio Web UI port and public share toggle |

## Quick Start

### 1. Local Setup (Python 3.12+)

```bash
pip install -r requirements.txt
# Optional: install llama-cpp-python if running the local Qwen2.5-1.5B GGUF router
cp .env.example .env
```

Start the FastAPI backend in Terminal 1 (port `8000`):

```powershell
python main.py
```

Or with Uvicorn auto-reload during development:

```powershell
uvicorn mas_fnb.serving.api:app --app-dir src --reload --port 8000
```

Start the Gradio Web UI in Terminal 2 (port `7860`):

```powershell
python src/mas_fnb/serving/gradio_app.py
```

Verify the backend health endpoint:

```bash
curl http://localhost:8000/health
```

### 2. Docker Compose

```bash
docker compose up -d --build
```

This starts `backend` on port `8000` and `web` (Gradio UI) on port `7860`, mounting `./data`, `./models`, and `./src`.

## Scripts & Testing

Utility scripts in `scripts/`:
- `scripts/seed_graph.py` — Seed the Knowledge Graph (`--backend memory|neo4j`, `--clear`).
- `scripts/benchmark_latency.py` — Benchmark TTFT, end-to-end latency, and `SemanticCache` performance.
- `scripts/augment_router_dataset.py` — Synthesize and validate router training examples.

Run the full unit test suite (7 modules, 152 tests):

**PowerShell:**
```powershell
$env:PYTHONPATH="src"
python -m unittest discover -s tests
```

**Bash:**
```bash
PYTHONPATH=src python -m unittest discover -s tests
```

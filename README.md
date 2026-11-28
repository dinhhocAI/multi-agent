# MAS-LLM-FNB

Multi-Agent LLM system for Highlands Coffee F&B ordering and customer support.
A fine-tuned Qwen2.5-1.5B router splits each message into intents, then an
orchestrator runs the matching sub-agents in parallel and merges the answers.

> 📖 **AI Context Primer**: Khi bắt đầu một phiên làm việc mới (new conversation), xem file [docs/PROJECT_OVERVIEW.md](docs/PROJECT_OVERVIEW.md) để nắm toàn bộ kiến trúc, dữ liệu, file map và quy tắc vận hành mà không cần quét lại mã nguồn.

## Repository Map

```
src/mas_fnb/
├── config.py        # Central paths, LLM, Neo4j & cache settings
├── router/          # Qwen GGUF router: segments + actions classification
├── orchestrator/    # Supervisor (AgentOrchestrator), RequestQueue, TurnLogger
├── agents/          # BaseSubAgent, OrderAgent (order/), ConsultantAgent, FAQAgent, prompts
├── graph/           # Knowledge Graph models, repositories, ingestion, seeder, reranker
├── memory/          # SessionStore + GeminiSessionSummarizer
├── retrieval/       # Menu/FAQ repositories, HybridRetriever, GraphRagRetriever
└── serving/         # FastAPI gateway (api.py), CachedChatService, ClauseStreamBuffer, Gradio UI
data/
├── raw/             # menu.csv, faq.csv (canonical runtime data)
├── documents/       # Beverage standards & store operations handbooks
├── incoming/        # Realtime hot-reload drop folder for watcher
└── router/          # Router training/eval datasets (train/val/test.jsonl)
docs/                # Architecture diagrams, walkthroughs, latency reports
models/              # Fine-tuned GGUF weights
scripts/             # CLI tools (seed_graph, run_watcher, benchmark_latency, augment_router_dataset)
tests/               # Consolidated unit test suite (7 domain modules)
Dockerfile           # Container build definition
docker-compose.yml   # Local service stack (backend + Gradio web UI)
```

## Run Locally

Start the backend first:

```powershell
python main.py
```

Then, in a second terminal, start the Web UI:

```powershell
python src/mas_fnb/serving/gradio_app.py
```

Dev server with reload:

```powershell
uvicorn mas_fnb.serving.api:app --app-dir src --reload --port 8000
```

Run all tests:

```powershell
python -m unittest
```

Health check: `curl http://localhost:8000/health`

## Service Stack

```powershell
docker compose up -d --build
```

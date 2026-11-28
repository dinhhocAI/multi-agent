"""Central project paths and runtime settings."""

from __future__ import annotations

import os
from contextlib import suppress
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
MENU_CSV = RAW_DATA_DIR / "menu.csv"
FAQ_CSV = RAW_DATA_DIR / "faq.csv"
DOCUMENTS_DIR = DATA_DIR / "documents"
CACHE_DIR = PROJECT_ROOT / ".cache"


def _load_env_file(path: Path) -> None:
    """Export KEY=VALUE pairs from a .env file without overriding real environment variables."""
    with suppress(OSError):
        pairs = (
            line.strip().partition("=")
            for line in path.read_text(encoding="utf-8").splitlines()
        )
        for key, _, value in pairs:
            if key.strip() and not key.strip().startswith("#"):
                os.environ.setdefault(key.strip(), value.strip())


_load_env_file(PROJECT_ROOT / ".env")

# Router GGUF weights live outside git; override with ROUTER_MODEL_PATH.
ROUTER_MODEL_PATH = os.getenv(
    "ROUTER_MODEL_PATH",
    str(PROJECT_ROOT / "models" / "model_router_gguf" / "Qwen2.5-1.5B-Instruct.Q4_K_M.gguf"),
)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
_raw_keys = os.getenv("GEMINI_API_KEYS", "")
GEMINI_API_KEYS: tuple[str, ...] = tuple(
    dict.fromkeys(
        k.strip() for k in (_raw_keys.split(",") if _raw_keys.strip() else [GEMINI_API_KEY]) if k.strip()
    )
)
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "models/gemini-3.5-flash-lite")
_default_fallbacks = (
    "models/gemini-flash-lite-latest",
    "models/gemini-3.5-flash",
    "models/gemini-3.6-flash",
    "models/gemini-3-flash-preview",
)
_raw_fallbacks = os.getenv("GEMINI_FALLBACK_MODELS", "")
GEMINI_FALLBACK_MODELS: tuple[str, ...] = tuple(
    dict.fromkeys(m.strip() for m in _raw_fallbacks.split(",") if m.strip())
) or _default_fallbacks
GEMINI_EMBED_MODEL = os.getenv("GEMINI_EMBED_MODEL", "models/gemini-embedding-001")

SEMANTIC_CACHE_THRESHOLD = float(os.getenv("SEMANTIC_CACHE_THRESHOLD", "0.95"))
RERANK_THRESHOLD = float(os.getenv("RERANK_THRESHOLD", "0.70"))

# Graph Database & Vector Index configuration
NEO4J_URI: str = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USERNAME: str = os.getenv("NEO4J_USERNAME", "neo4j")
NEO4J_PASSWORD: str = os.getenv("NEO4J_PASSWORD", "password")
NEO4J_DATABASE: str = os.getenv("NEO4J_DATABASE", "neo4j")
GRAPH_VECTOR_DIM: int = int(os.getenv("GRAPH_VECTOR_DIM", "768"))
GRAPH_SIMILARITY_METRIC: str = os.getenv("GRAPH_SIMILARITY_METRIC", "cosine")

# VietQR & SePay Payment configuration (BIDV VA)
PAYMENT_BANK_BIN: str = os.getenv("PAYMENT_BANK_BIN", "970418")
PAYMENT_ACCOUNT_NO: str = os.getenv("PAYMENT_ACCOUNT_NO", "YOUR_ACCOUNT_NO")
PAYMENT_ACCOUNT_NAME: str = os.getenv("PAYMENT_ACCOUNT_NAME", "YOUR_ACCOUNT_NAME")
SEPAY_API_KEY: str = os.getenv("SEPAY_API_KEY", "")

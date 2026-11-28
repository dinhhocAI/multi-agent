"""Shared application backend used by the web UI and test scripts."""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Allow ``python main.py`` without installing the package (code lives in src/).
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from mas_fnb.orchestrator.agent_orchestrator import AgentOrchestrator  # noqa: E402
from mas_fnb.orchestrator.turn_logger import ColoredFormatter, configure_logging  # noqa: E402

EXIT_COMMANDS = frozenset({"q", "quit", "exit", "thoát", "thoat"})


def is_exit_command(value: str) -> bool:
    """Keep the small legacy helper available for existing callers/tests."""
    return value.strip().casefold() in EXIT_COMMANDS


def create_orchestrator() -> AgentOrchestrator:
    """Create the shared Router -> Specialized Agent pipeline."""
    return AgentOrchestrator()


def create_backend_app():
    """Return the HTTP backend consumed by the separate web UI process."""
    from mas_fnb.serving.api import app

    return app


def run_backend() -> None:
    """Run the chat backend; the Gradio UI is started separately."""
    import uvicorn

    os.environ.setdefault("SESSION_STORAGE_DIR", "data/sessions")
    configure_logging()
    uvicorn.run(
        create_backend_app(),
        host=os.getenv("BACKEND_HOST", "127.0.0.1"),
        port=int(os.getenv("BACKEND_PORT", "8000")),
        log_config=None,
    )


if __name__ == "__main__":
    run_backend()

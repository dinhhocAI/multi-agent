"""Per-turn file logging organized by daily subdirectories with live server trace."""

from __future__ import annotations

import contextvars
import datetime
import logging
import os
import re
import sys
from pathlib import Path

LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"

current_turn_logs: contextvars.ContextVar[list[str] | None] = contextvars.ContextVar(
    "current_turn_logs", default=None
)
current_turn_intents: contextvars.ContextVar[tuple[str, ...]] = contextvars.ContextVar(
    "current_turn_intents", default=()
)


class TurnLogCaptureHandler(logging.Handler):
    """Capture log records for the active chat turn into a contextvar buffer."""

    def emit(self, record: logging.LogRecord) -> None:
        buf = current_turn_logs.get()
        try:
            buf.append(self.format(record))
        except (AttributeError, TypeError):
            pass


class DailyFileHandler(logging.Handler):
    """Appends all application logs to logs/YYYY-MM-DD/server.log with date-rollover."""

    def __init__(self, base_log_dir: Path | str = "logs") -> None:
        super().__init__()
        self.base_dir = Path(base_log_dir)
        self._current_date: str = ""
        self._stream = None

    def _get_stream(self):
        today_str = datetime.date.today().strftime("%Y-%m-%d")
        needs_rollover = (
            self._stream is None
            or getattr(self._stream, "closed", False)
            or self._current_date != today_str
        )
        if needs_rollover:
            try:
                self._rollover(today_str)
            except Exception:
                pass
        return self._stream

    def _rollover(self, today_str: str) -> None:
        try:
            if self._stream and not getattr(self._stream, "closed", False):
                self._stream.close()
        except Exception:
            pass
        today_folder = self.base_dir / today_str
        today_folder.mkdir(parents=True, exist_ok=True)
        self._current_date = today_str
        self._stream = open(today_folder / "server.log", mode="a", encoding="utf-8", buffering=1)

    def emit(self, record: logging.LogRecord) -> None:
        self.acquire()
        try:
            stream = self._get_stream()
            if stream and not getattr(stream, "closed", False):
                msg = self.format(record) + "\n"
                stream.write(msg)
                stream.flush()
        except Exception:
            self.handleError(record)
        finally:
            self.release()

    def close(self) -> None:
        self.acquire()
        try:
            if self._stream and not getattr(self._stream, "closed", False):
                self._stream.close()
            self._stream = None
        except Exception:
            pass
        finally:
            self.release()
        super().close()


class ColoredFormatter(logging.Formatter):
    """ANSI colors for terminal streams."""

    COLORS = {
        logging.DEBUG: "\033[36m",
        logging.INFO: "\033[32m",
    }
    RESET = "\033[0m"

    def __init__(self, fmt: str, use_color: bool | None = None) -> None:
        super().__init__(fmt)
        auto_color = (
            os.getenv("FORCE_COLOR", "").casefold() in {"1", "true", "yes"}
            or (
                hasattr(sys.stdout, "isatty")
                and sys.stdout.isatty()
                and "NO_COLOR" not in os.environ
            )
        )
        self.use_color = auto_color if use_color is None else use_color

    def format(self, record: logging.LogRecord) -> str:
        message = super().format(record)
        color = self.COLORS.get(record.levelno, "")
        should_color = self.use_color and bool(color)
        padded_level = f"{record.levelname:<8}"
        level_text = padded_level if padded_level in message else record.levelname
        colored_level = f"{color}{level_text}{self.RESET}"
        return message.replace(level_text, colored_level, 1) if should_color else message


def configure_logging(base_log_dir: str | Path = "logs", log_level: str | None = None) -> None:
    """Configure dual logging: colored terminal + date-partitioned server.log + turn capture."""
    getattr(sys.stdout, "reconfigure", lambda **_: None)(encoding="utf-8")
    getattr(sys.stderr, "reconfigure", lambda **_: None)(encoding="utf-8")

    level_str = log_level or os.getenv("LOG_LEVEL", "DEBUG").upper()
    level = getattr(logging, level_str, logging.DEBUG)

    formatter = logging.Formatter(LOG_FORMAT)
    colored_formatter = ColoredFormatter(LOG_FORMAT)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(colored_formatter)

    daily_file_handler = DailyFileHandler(base_log_dir=base_log_dir)
    daily_file_handler.setFormatter(formatter)

    turn_capture_handler = TurnLogCaptureHandler()
    turn_capture_handler.setFormatter(formatter)

    logging.basicConfig(
        level=level,
        handlers=[console_handler, daily_file_handler, turn_capture_handler],
        force=True,
    )


class TurnLogger:
    """Writes detailed per-turn diagnostic log files into date-partitioned folders: logs/YYYY-MM-DD/."""

    def __init__(self, base_log_dir: str | Path = "logs", log_dir: str | Path | None = None) -> None:
        self.base_dir = Path(log_dir or base_log_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        root = logging.getLogger()
        existing = {type(h) for h in root.handlers}
        formatter = logging.Formatter(LOG_FORMAT)
        if TurnLogCaptureHandler not in existing:
            capture = TurnLogCaptureHandler()
            capture.setFormatter(formatter)
            capture.setLevel(logging.DEBUG)
            root.addHandler(capture)
        if DailyFileHandler not in existing:
            daily = DailyFileHandler(base_log_dir=self.base_dir)
            daily.setFormatter(formatter)
            daily.setLevel(logging.DEBUG)
            root.addHandler(daily)
        root.setLevel(logging.DEBUG)

    def get_daily_dir(self, date_val: datetime.date | None = None) -> Path:
        """Return or create a subfolder for the target date (e.g. logs/2026-10-27/)."""
        target_date = date_val or datetime.date.today()
        day_dir = self.base_dir / target_date.strftime("%Y-%m-%d")
        day_dir.mkdir(parents=True, exist_ok=True)
        return day_dir

    def log_turn(
        self,
        session_id: str,
        query: str,
        route_label: str,
        plan: list[tuple[str, str]],
        events: list[dict[str, str]],
        response: str,
        cart_summary: str = "",
        error: str = "",
        turn_logs: list[str] | None = None,
        request_id: str = "",
    ) -> Path:
        """Append a completed chat turn into the conversation's diagnostic log file."""
        now = datetime.datetime.now()
        timestamp_str = now.strftime("%Y-%m-%d %H:%M:%S")
        safe_session = re.sub(r"[^a-zA-Z0-9_\-]+", "_", session_id) or "default"
        req_id = request_id or session_id or f"req-{safe_session}"

        daily_folder = self.get_daily_dir(now.date())
        file_path = daily_folder / f"{safe_session}.log"

        plan_lines = [
            f"  - Agent: {agent} | Sub-query: '{sub_q}'"
            for agent, sub_q in plan
        ]
        plan_block = "\n".join(plan_lines) or "  - (No specialized agents dispatched)"

        captured_logs = turn_logs or []
        logs_block = "\n".join(captured_logs) or "  - (No debug logs recorded for this turn)"

        trace_lines = [
            f"  - [{evt.get('event', '')}] {evt.get('data', '')}"
            for evt in events
            if evt.get("event") != "message"
        ]
        trace_block = "\n".join(trace_lines) or "  - (No tool events recorded)"

        error_block = error or "None (Successful)"
        cart_block = cart_summary or "Giỏ hàng trống"
        response_block = response or "(No response generated)"

        content = f"""================================================================================
CHAT TURN EXECUTION LOG
Request ID : {req_id}
Session ID : {session_id}
Timestamp  : {timestamp_str}
================================================================================

[1. USER QUERY]
{query}

[2. ROUTER CLASSIFICATION]
Route Selected: {route_label}

[3. DISPATCH PLAN]
{plan_block}

[4. DETAILED EXECUTION LOGS (From server trace)]
{logs_block}

[5. SSE TRACE & TOOL EVENTS]
{trace_block}

[6. FINAL ASSISTANT RESPONSE]
{response_block}

[7. CURRENT CART STATE]
{cart_block}

[8. ERROR STATUS]
{error_block}
================================================================================

"""
        with file_path.open("a", encoding="utf-8") as log_file:
            log_file.write(content)
        return file_path

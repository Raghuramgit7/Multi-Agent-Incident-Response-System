"""Centralized structured logging.

Why this matters for a production-grade agent:
  - Every run leaves an auditable trail (who/what/when) on disk, not just console.
  - A correlation id ties all log lines from one incident together, so you can
    reconstruct exactly what the agent did — essential for debugging and for
    catching issues like the model fabricating log evidence.

We log to the console (human-friendly) AND to logs/agent.log (persistent audit).
"""

import logging
import sys
import uuid
from pathlib import Path

from src import config

_LOG_DIR = config.PROJECT_ROOT / "logs"
_LOG_FILE = _LOG_DIR / "agent.log"

_CONFIGURED = False


def setup_logging(level: int = logging.INFO) -> None:
    """Configure root logging once (idempotent)."""
    global _CONFIGURED
    if _CONFIGURED:
        return

    _LOG_DIR.mkdir(parents=True, exist_ok=True)

    fmt = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
    formatter = logging.Formatter(fmt, datefmt="%Y-%m-%dT%H:%M:%S")

    root = logging.getLogger()
    root.setLevel(level)

    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(formatter)
    root.addHandler(console)

    file_handler = logging.FileHandler(_LOG_FILE)
    file_handler.setFormatter(formatter)
    root.addHandler(file_handler)

    # Quiet noisy third-party loggers so our signal stays readable.
    for noisy in ("httpx", "httpcore", "LiteLLM", "litellm", "urllib3", "chromadb"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    # These two emit benign-but-noisy errors (Chroma's telemetry can't phone home;
    # OpenTelemetry warns about provider overrides). Silence them entirely.
    logging.getLogger("chromadb.telemetry").setLevel(logging.CRITICAL)
    logging.getLogger("chromadb.telemetry.product.posthog").setLevel(logging.CRITICAL)
    logging.getLogger("opentelemetry").setLevel(logging.CRITICAL)

    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    """Get a logger, ensuring logging is configured first."""
    setup_logging()
    return logging.getLogger(name)


def new_correlation_id() -> str:
    """A short id to tie together all log lines from one incident run."""
    return uuid.uuid4().hex[:8]

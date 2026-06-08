"""Central configuration. Reads settings from environment / .env once,
so the rest of the code never touches os.environ directly."""

from pathlib import Path
from dotenv import load_dotenv
import os

# Project root = two levels up from this file (src/config.py -> project/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Load .env if present (does nothing if the file is missing).
load_dotenv(PROJECT_ROOT / ".env")

# Data locations the tools read from.
DATA_DIR = PROJECT_ROOT / "data"
LOGS_DIR = DATA_DIR / "logs"
METRICS_DIR = DATA_DIR / "metrics"
RUNBOOKS_DIR = DATA_DIR / "runbooks"

# LLM / model settings (used from Phase 2 on).
# LLM_PROVIDER selects the backend: "ollama" (free, local) or "openai".
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama")

# For Ollama (local, no API key needed).
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
# Embedding model for the long-term-memory vector store (Phase 3).
OLLAMA_EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")

# Where the Chroma vector store is persisted on disk.
VECTOR_DB_DIR = PROJECT_ROOT / "chroma_db"

# For OpenAI (only used if LLM_PROVIDER=openai).
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

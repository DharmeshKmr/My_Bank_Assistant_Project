"""Central configuration. Every value can be overridden from the .env file."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent

try:  # python-dotenv is optional at import time
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
except ImportError:  # pragma: no cover
    pass

# ---- Privacy: switch off every telemetry channel used by the stack ----------
for _k, _v in {
    "CREWAI_DISABLE_TELEMETRY": "true",
    "OTEL_SDK_DISABLED": "true",
    "ANONYMIZED_TELEMETRY": "False",
    "CHROMA_TELEMETRY": "False",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "TOKENIZERS_PARALLELISM": "false",
    "LITELLM_LOG": "ERROR",
}.items():
    os.environ.setdefault(_k, _v)


def _path(env: str, default: str) -> Path:
    p = Path(os.getenv(env, default))
    return p if p.is_absolute() else ROOT / p


@dataclass(frozen=True)
class Settings:
    # LLM (anything LiteLLM understands: openai/..., anthropic/..., ollama/..., azure/...)
    llm_model: str = os.getenv("LLM_MODEL", "openai/gpt-4o-mini")
    llm_base_url: str | None = os.getenv("LLM_BASE_URL") or None
    llm_temperature: float = float(os.getenv("LLM_TEMPERATURE", "0"))
    llm_max_tokens: int = int(os.getenv("LLM_MAX_TOKENS", "1500"))

    # Orchestration: "sequential" (default, fastest) or "hierarchical" (manager LLM)
    crew_process: str = os.getenv("CREW_PROCESS", "sequential").lower()
    agent_max_iter: int = int(os.getenv("AGENT_MAX_ITER", "6"))

    # RAG
    embed_model: str = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "1000"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "150"))
    top_k: int = int(os.getenv("TOP_K", "6"))
    min_similarity: float = float(os.getenv("MIN_SIMILARITY", "0.35"))

    # Guardrails / limits
    max_question_chars: int = int(os.getenv("MAX_QUESTION_CHARS", "1500"))
    max_upload_mb: int = int(os.getenv("MAX_UPLOAD_MB", "25"))
    max_history_turns: int = int(os.getenv("MAX_HISTORY_TURNS", "6"))
    max_tool_chars: int = int(os.getenv("MAX_TOOL_CHARS", "6000"))

    # Paths
    transactions_dir: Path = _path("TRANSACTIONS_DIR", "data/transactions")
    pdf_dir: Path = _path("PDF_DIR", "data/pdfs")
    chroma_dir: Path = _path("CHROMA_DIR", "storage/chroma")
    cache_dir: Path = _path("CACHE_DIR", "storage/cache")
    texts_dir: Path = _path("TEXTS_DIR", "storage/texts")
    manifest_path: Path = _path("MANIFEST_PATH", "storage/manifest.json")
    audit_log: Path = _path("AUDIT_LOG", "logs/audit.jsonl")


settings = Settings()

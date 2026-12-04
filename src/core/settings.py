from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv


load_dotenv()

# Groq exposes an OpenAI-compatible endpoint, so any OpenAI-style client can use it.
GROQ_BASE_URL = "https://api.groq.com/openai/v1"

# 120B-parameter open model served by Groq. Model names get renamed/retired over
# time: if this stops working, set LLM_MODEL in your .env (see the model list at
# console.groq.com/docs/models) instead of editing this file.
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"


@dataclass(frozen=True)
class AppSettings:
    active_project: str
    qdrant_host: str
    qdrant_port: int

    # LLM (Groq free tier)
    groq_api_key: str | None = field(repr=False)  # repr=False keeps it out of logs
    groq_base_url: str
    llm_model: str
    llm_temperature: float
    # Reasoning models count their "thinking" tokens toward this limit, so keep
    # it comfortably above the length of the answer you want.
    llm_max_output_tokens: int
    # "low" | "medium" | "high" for reasoning models. Empty string = don't send
    # it (use that for non-reasoning models such as Llama).
    llm_reasoning_effort: str | None
    llm_requests_per_minute: int

    # Embeddings (local open-source model, free)
    embedding_model: str
    embedding_output_dimensionality: int
    embedding_batch_size: int

    # Chunking / retrieval (kept small to save LLM tokens per query)
    chunk_size: int
    chunk_overlap: int
    query_mode: str
    similarity_top_k: int
    sparse_top_k: int
    hybrid_alpha: float

    def validate_llm(self) -> None:
        """Call before building the LLM client (not needed for ingestion)."""
        if not self.groq_api_key:
            raise ValueError(
                "GROQ_API_KEY is missing. Create a free key at "
                "console.groq.com and add GROQ_API_KEY=... to your .env file."
            )

    @classmethod
    def from_env(cls) -> "AppSettings":
        return cls(
            active_project=os.getenv("ACTIVE_PROJECT", "medrag"),
            qdrant_host=os.getenv("QDRANT_HOST", "localhost"),
            qdrant_port=int(os.getenv("QDRANT_PORT", "6333")),
            groq_api_key=os.getenv("GROQ_API_KEY"),
            groq_base_url=os.getenv("GROQ_BASE_URL", GROQ_BASE_URL),
            llm_model=os.getenv("LLM_MODEL", DEFAULT_GROQ_MODEL),
            llm_temperature=float(os.getenv("LLM_TEMPERATURE", "0.1")),
            llm_max_output_tokens=int(os.getenv("LLM_MAX_OUTPUT_TOKENS", "1024")),
            llm_reasoning_effort=(
                os.getenv("LLM_REASONING_EFFORT", "low").strip().lower() or None
            ),
            # Conservative default so free-tier rate limits are not hit.
            llm_requests_per_minute=int(os.getenv("LLM_REQUESTS_PER_MINUTE", "10")),
            embedding_model=os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"),
            embedding_output_dimensionality=int(
                os.getenv("EMBEDDING_OUTPUT_DIMENSIONALITY", "384")
            ),
            embedding_batch_size=int(os.getenv("EMBEDDING_BATCH_SIZE", "16")),
            # bge-small-en-v1.5 reads at most 512 tokens, so 1024 was being
            # truncated anyway. Re-ingest your documents after changing this
            # (or set CHUNK_SIZE=1024 / CHUNK_OVERLAP=100 in .env to keep the
            # old values and your existing Qdrant data).
            chunk_size=int(os.getenv("CHUNK_SIZE", "512")),
            chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "50")),
            query_mode=os.getenv("VECTOR_STORE_QUERY_MODE", "default"),
            similarity_top_k=int(os.getenv("SIMILARITY_TOP_K", "4")),
            sparse_top_k=int(os.getenv("SPARSE_TOP_K", "4")),
            hybrid_alpha=float(os.getenv("HYBRID_ALPHA", "0.5")),
        )


@lru_cache(maxsize=1)
def get_settings() -> AppSettings:
    return AppSettings.from_env()


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]
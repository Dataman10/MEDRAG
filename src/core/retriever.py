from __future__ import annotations

from src.core.base import ProjectConfig
from src.core.settings import AppSettings


def _build_llm(config: ProjectConfig, settings: AppSettings):
    # pip/uv package: llama-index-llms-groq
    from llama_index.llms.groq import Groq

    # Fails early with a clear message if GROQ_API_KEY is missing.
    settings.validate_llm()

    llm_kwargs = {
        "model": settings.llm_model,  # e.g. "openai/gpt-oss-120b" (set in .env)
        "api_key": settings.groq_api_key,
        "api_base": settings.groq_base_url,
        "temperature": settings.llm_temperature,
        # Reasoning models spend part of this budget on thinking tokens.
        "max_tokens": settings.llm_max_output_tokens,
        # Retries (with backoff) when the free tier returns a 429 rate-limit error.
        "max_retries": 5,
        "timeout": 60.0,
        # LlamaIndex assumes a small default context window for OpenAI-compatible
        # LLMs. Groq's 120B-class models support far more, so tell it explicitly.
        "context_window": 32768,
        "system_prompt": config.system_prompt,
    }

    # Only send reasoning_effort when set (leave LLM_REASONING_EFFORT empty
    # for non-reasoning models such as Llama).
    if settings.llm_reasoning_effort:
        llm_kwargs["additional_kwargs"] = {
            "reasoning_effort": settings.llm_reasoning_effort
        }

    return Groq(**llm_kwargs)


def build_query_engine(index, config: ProjectConfig, settings: AppSettings):
    llm = _build_llm(config, settings)
    query_kwargs = {
        "llm": llm,
        "similarity_top_k": settings.similarity_top_k,
        "response_mode": "compact",
    }
    if settings.query_mode == "hybrid":
        query_kwargs.update(
            {
                "vector_store_query_mode": "hybrid",
                "sparse_top_k": settings.sparse_top_k,
                "alpha": settings.hybrid_alpha,
            }
        )
    return index.as_query_engine(**query_kwargs)

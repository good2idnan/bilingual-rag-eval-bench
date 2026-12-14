"""Centralized Pydantic settings for Bilingual RAG Eval Bench."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Runtime configuration loaded from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Runtime modes
    rag_backend: Literal["local", "qdrant"] = "local"
    embedder_provider: Literal["local", "huggingface", "openai"] = "local"
    reranker_provider: Literal["local", "huggingface", "cohere"] = "local"
    llm_provider: Literal["extractive", "openai", "anthropic", "gemini", "ollama"] = "extractive"
    eval_mode: Literal["offline", "ragas"] = "offline"

    # Paths
    corpus_path: Path = PROJECT_ROOT / "data" / "corpus" / "regulatory_corpus.jsonl"
    golden_dataset_path: Path = PROJECT_ROOT / "data" / "golden_dataset.jsonl"
    thresholds_path: Path = PROJECT_ROOT / "configs" / "eval_thresholds.yaml"

    # Qdrant configuration
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str = ""
    qdrant_collection: str = "bilingual_regulatory_rag"

    # Neural model names (used when provider != local)
    hf_embedding_model: str = "BAAI/bge-m3"
    hf_reranker_model: str = "BAAI/bge-reranker-v2-m3"
    openai_embedding_model: str = "text-embedding-3-large"

    # Optional LLM provider credentials
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    anthropic_api_key: str = ""
    gemini_api_key: str = ""
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "gemma3:4b"
    cohere_api_key: str = ""

    # Langfuse observability
    langfuse_enabled: bool = False
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "https://cloud.langfuse.com"

    # Retrieval & safety guardrails
    pii_masking_enabled: bool = True
    refusal_confidence_threshold: float = 0.36
    top_k_retrieve: int = 12
    top_k_final: int = 5
    rrf_k: int = 60


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached singleton settings instance."""
    return Settings()

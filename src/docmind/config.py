"""Application settings, loaded from environment variables or a .env file."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="DOCMIND_", extra="ignore")

    # Vector store: a Qdrant server URL, a local folder such as "data/qdrant" (embedded Qdrant,
    # persists without Docker), or ":memory:" (temporary; handy for tests and quick demos).
    qdrant_url: str = "http://localhost:6333"
    collection: str = "documents"

    # Embeddings
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    reranker_model: str | None = None  # e.g. "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # Chunking
    chunk_size: int = Field(default=800, description="Target chunk size in characters")
    chunk_overlap: int = 150

    # Retrieval
    top_k: int = 5
    candidate_k: int = Field(default=20, description="Candidates fetched before reranking")
    min_score: float = 0.0
    search_mode: Literal["hybrid", "dense", "sparse"] = "hybrid"
    history_turns: int = Field(default=6, description="Previous messages sent with a follow-up")

    # Uploaded originals are kept here so citations can link to the source file
    data_dir: str = "data/files"
    # Chats, their history, attached documents and settings (SQLite)
    chats_db: str = "data/chats.db"

    # LLM
    llm_provider: Literal["anthropic", "openrouter", "ollama", "fake"] = "anthropic"
    anthropic_model: str = "claude-opus-5-5"
    anthropic_effort: Literal["low", "medium", "high", "xhigh", "max"] = "medium"
    # OpenRouter (or any OpenAI-compatible API): one key for Claude, GPT, Llama, free models…
    openrouter_api_key: str = Field(
        default="", validation_alias=AliasChoices("OPENROUTER_API_KEY", "DOCMIND_OPENROUTER_API_KEY")
    )
    openrouter_model: str = "openrouter/auto"
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    ollama_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.1:8b"
    max_answer_tokens: int = 4096


@lru_cache
def get_settings() -> Settings:
    return Settings()

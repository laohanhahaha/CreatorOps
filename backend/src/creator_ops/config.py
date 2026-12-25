"""Application settings loaded from environment variables and `.env`."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    """Typed runtime configuration for CreatorOps (LangGraph-native)."""

    model_config = SettingsConfigDict(
        env_prefix="CREATOR_OPS_",
        env_file=(str(PROJECT_ROOT / ".env"), ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Cloud LLM (OpenAI-compatible / DeepSeek)
    llm_model: str = Field(default="deepseek/deepseek-chat")
    llm_base_url: str | None = Field(default=None)
    deepseek_api_key: SecretStr | None = Field(
        default=None, validation_alias="DEEPSEEK_API_KEY", exclude=True, repr=False
    )
    openai_api_key: SecretStr | None = Field(
        default=None, validation_alias="OPENAI_API_KEY", exclude=True, repr=False
    )

    def provider_key(self, variable: str) -> str:
        """Read the configured provider only, without exporting secrets into the process."""
        secret = {
            "DEEPSEEK_API_KEY": self.deepseek_api_key,
            "OPENAI_API_KEY": self.openai_api_key,
        }.get(variable)
        return (os.environ.get(variable) or (secret.get_secret_value() if secret else "")).strip()

    # LangGraph Agentic RAG & execution budgets
    max_search_rounds: int = Field(default=3, ge=1, le=5)
    max_tool_calls: int = Field(default=20, ge=4, le=50)
    max_turns: int = Field(default=12, ge=3, le=30)
    max_correction_attempts: int = Field(default=3, ge=1, le=6)
    max_analysis_steps: int = Field(default=8, ge=2, le=16)
    max_parallel_workers: int = Field(default=4, ge=1, le=12)
    max_delegation_depth: int = Field(default=2, ge=1, le=4)
    worker_timeout_sec: float = Field(default=45.0, ge=5.0, le=180.0)
    auto_rag_followup: bool = Field(default=True)
    enable_llm_query_planner: bool = Field(default=False)
    enable_llm_evidence_judge: bool = Field(default=False)
    enable_llm_data_planner: bool = Field(default=False)
    enable_llm_reflection: bool = Field(default=False)
    enable_long_term_memory: bool = Field(default=True)
    context_token_budget: int = Field(default=96_000, ge=4_000, le=256_000)

    # Local GPU models (Qwen3 0.6B pair)
    embedding_model: str = Field(default="Qwen/Qwen3-Embedding-0.6B")
    reranker_model: str = Field(default="Qwen/Qwen3-Reranker-0.6B")
    embedding_dim: int = Field(default=1024, ge=64, le=4096)
    model_device: Literal["auto", "cuda", "cpu"] = Field(default="auto")
    model_dtype: Literal["bfloat16", "float16", "float32"] = Field(default="bfloat16")
    embedding_max_length: int = Field(default=1024, ge=128, le=8192)
    reranker_max_length: int = Field(default=2048, ge=256, le=8192)
    hf_endpoint: str | None = Field(default=None)

    # Storage
    milvus_uri: str = Field(default="http://127.0.0.1:19530")
    milvus_token: str = Field(default="")
    milvus_collection: str = Field(default="creator_ops_chunks")
    platform_milvus_collection: str = Field(default="creator_ops_platform_kb")
    video_milvus_collection: str = Field(default="creator_ops_video_content")
    sqlite_path: Path = Field(default=PROJECT_ROOT / "data" / "creator_ops.sqlite")
    kuairec_sqlite_path: Path = Field(default=PROJECT_ROOT / "data" / "kuairec_analytics.sqlite")

    # API
    api_host: str = Field(default="127.0.0.1")
    api_port: int = Field(default=8000, ge=1, le=65535)

    def resolved_sqlite_path(self) -> Path:
        if self.sqlite_path.is_absolute():
            return self.sqlite_path
        return (PROJECT_ROOT / self.sqlite_path).resolve()

    def resolved_kuairec_sqlite_path(self) -> Path:
        if self.kuairec_sqlite_path.is_absolute():
            return self.kuairec_sqlite_path
        return (PROJECT_ROOT / self.kuairec_sqlite_path).resolve()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()

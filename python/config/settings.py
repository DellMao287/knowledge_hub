"""
应用配置 — 通过环境变量或 .env 文件加载

支持分层配置:
  - .env              : 基础配置
  - .env.local        : 本地覆盖（git 忽略）
  - .env.{env}        : 环境特定配置 (development/production/test)
  - .env.{env}.local  : 环境特定本地覆盖

配置优先级（从低到高）:
  1. 默认值
  2. .env
  3. .env.local
  4. .env.{env}
  5. .env.{env}.local
  6. 环境变量
"""

from __future__ import annotations

import os
from enum import Enum
from typing import Any, Optional

from pydantic import AnyUrl, Field, ValidationInfo, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Environment(str, Enum):
    DEVELOPMENT = "development"
    TESTING = "testing"
    PRODUCTION = "production"


class VectorStoreType(str, Enum):
    CHROMA = "chroma"
    PGVECTOR = "pgvector"


class Settings(BaseSettings):
    # ── Environment ──────────────────────────────────────────
    environment: Environment = Field(default=Environment.DEVELOPMENT, alias="ENV")
    debug: bool = False

    # ── LLM Configuration ────────────────────────────────────
    openai_api_key: str = Field(..., description="OpenAI API Key")
    openai_base_url: AnyUrl = Field(default="https://api.openai.com/v1", description="OpenAI API Base URL")
    openai_model: str = Field(default="gpt-4o", description="LLM Model Name")
    embedding_model: str = Field(default="text-embedding-3-small", description="Embedding Model Name")
    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0, description="LLM Temperature")
    llm_max_tokens: int = Field(default=4096, ge=128, le=16384, description="Max Tokens per Request")
    llm_timeout: int = Field(default=60, ge=10, le=300, description="LLM Request Timeout (seconds)")

    # ── Neo4j Configuration ──────────────────────────────────
    neo4j_uri: AnyUrl = Field(default="bolt://localhost:7687", description="Neo4j Connection URI")
    neo4j_user: str = Field(default="neo4j", description="Neo4j Username")
    neo4j_password: str = Field(default="password", description="Neo4j Password")
    neo4j_max_connection_pool_size: int = Field(default=50, ge=5, le=200, description="Max Neo4j Connections")
    neo4j_connection_timeout: int = Field(default=30, ge=5, le=120, description="Neo4j Connection Timeout")

    # ── Vector Store Configuration ───────────────────────────
    vector_store_type: VectorStoreType = Field(default=VectorStoreType.CHROMA, description="Vector Store Backend")
    
    # Chroma Settings
    chroma_host: str = Field(default="localhost", description="ChromaDB Host")
    chroma_port: int = Field(default=8000, ge=1, le=65535, description="ChromaDB Port")
    chroma_collection_name: str = Field(default="knowledge_chunks", description="Chroma Collection Name")
    
    # PGVector Settings
    pgvector_dsn: str = Field(default="postgresql://postgres:postgres@localhost:5432/knowledge", description="PGVector DSN")
    pgvector_collection_name: str = Field(default="knowledge_chunks", description="PGVector Collection Name")

    # ── Kafka Configuration ──────────────────────────────────
    kafka_enabled: bool = Field(default=False, description="Enable Kafka CDC")
    kafka_bootstrap_servers: str = Field(default="localhost:9092", description="Kafka Bootstrap Servers")
    kafka_topic_doc_changes: str = Field(default="doc-changes", description="Document Changes Topic")
    kafka_topic_kg_updates: str = Field(default="kg-updates", description="Knowledge Graph Updates Topic")
    kafka_group_id: str = Field(default="knowledge-hub", description="Kafka Consumer Group ID")
    kafka_auto_offset_reset: str = Field(default="latest", description="Kafka Offset Reset Policy")

    # ── API Configuration ────────────────────────────────────
    api_host: str = Field(default="0.0.0.0", description="API Host")
    api_port: int = Field(default=8080, ge=1, le=65535, description="API Port")
    api_workers: int = Field(default=4, ge=1, le=32, description="Number of API Workers")
    api_timeout: int = Field(default=120, ge=30, le=600, description="API Request Timeout")

    # ── Document Store ───────────────────────────────────────
    upload_dir: str = Field(default="./uploads", description="Document Upload Directory")
    supported_extensions: list[str] = Field(default=[".pdf", ".txt", ".md", ".png", ".jpg", ".csv", ".xlsx"], description="Supported File Extensions")

    # ── Rate Limiting ────────────────────────────────────────
    rate_limit_enabled: bool = Field(default=True, description="Enable Rate Limiting")
    rate_limit_requests: int = Field(default=100, ge=10, description="Requests per Minute")
    rate_limit_window_seconds: int = Field(default=60, description="Rate Limit Window (seconds)")

    # ── Retry Configuration ──────────────────────────────────
    retry_max_attempts: int = Field(default=3, ge=1, le=10, description="Max Retry Attempts")
    retry_backoff_factor: float = Field(default=1.0, ge=0.1, le=5.0, description="Retry Backoff Factor")

    # ── Logging ──────────────────────────────────────────────
    log_level: str = Field(default="INFO", description="Logging Level")
    log_format: str = Field(default="json", description="Log Format (json/text)")
    log_file: Optional[str] = Field(default=None, description="Log File Path")

    # ── Caching ──────────────────────────────────────────────
    cache_enabled: bool = Field(default=True, description="Enable Response Caching")
    cache_ttl_seconds: int = Field(default=300, ge=60, description="Cache TTL (seconds)")

    model_config = SettingsConfigDict(
        env_file=get_env_files(),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    @field_validator("openai_api_key")
    @classmethod
    def validate_api_key(cls, v: str, info: ValidationInfo) -> str:
        if not v and info.data.get("environment") == Environment.PRODUCTION:
            raise ValueError("OpenAI API Key is required in production environment")
        return v

    @field_validator("environment")
    @classmethod
    def validate_environment(cls, v: str | Environment) -> Environment:
        if isinstance(v, str):
            return Environment(v.lower())
        return v

    @property
    def is_production(self) -> bool:
        return self.environment == Environment.PRODUCTION

    @property
    def is_development(self) -> bool:
        return self.environment == Environment.DEVELOPMENT

    @property
    def is_testing(self) -> bool:
        return self.environment == Environment.TESTING


def get_env_files() -> list[str]:
    """
    Generate list of env files in order of priority (lowest to highest)
    """
    env_files = []
    env = os.getenv("ENV", "development").lower()
    
    # Base .env
    if os.path.exists(".env"):
        env_files.append(".env")
    
    # Local overrides
    if os.path.exists(".env.local"):
        env_files.append(".env.local")
    
    # Environment-specific
    env_specific = f".env.{env}"
    if os.path.exists(env_specific):
        env_files.append(env_specific)
    
    # Environment-specific local
    env_specific_local = f".env.{env}.local"
    if os.path.exists(env_specific_local):
        env_files.append(env_specific_local)
    
    return env_files


# Global settings instance
settings = Settings()


# ── Configuration Validation ───────────────────────────────────
def validate_settings() -> None:
    """Validate critical settings before application startup"""
    errors: list[str] = []
    
    # Validate required fields
    if not settings.openai_api_key and settings.is_production:
        errors.append("OPENAI_API_KEY is required in production")
    
    # Validate URLs
    if settings.openai_base_url.scheme not in ("http", "https"):
        errors.append("OPENAI_BASE_URL must use http or https scheme")
    
    # Validate ports
    if not (1 <= settings.api_port <= 65535):
        errors.append("API_PORT must be between 1 and 65535")
    
    # Validate Neo4j
    if settings.neo4j_uri.scheme not in ("bolt", "bolt+s", "neo4j", "neo4j+s"):
        errors.append("NEO4J_URI must use bolt or neo4j scheme")
    
    if errors:
        raise ValueError(f"Configuration validation failed:\n" + "\n".join(f"  - {e}" for e in errors))


# ── Configuration Dumper ──────────────────────────────────────
def dump_settings() -> dict[str, Any]:
    """Return current settings as a dictionary (excluding sensitive data)"""
    data = settings.model_dump(exclude={"openai_api_key", "neo4j_password"})
    return {k: v for k, v in data.items() if not str(v).startswith("***")}

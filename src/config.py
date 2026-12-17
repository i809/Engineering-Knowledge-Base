import os
from pathlib import Path
from typing import Literal, Optional

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import make_url

PROJECT_ROOT = Path(__file__).parent.parent
ENV_FILE_PATH = PROJECT_ROOT / ".env"


class BaseConfigSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=[".env", str(ENV_FILE_PATH)],
        extra="ignore",
        frozen=True,
        env_nested_delimiter="__",
        case_sensitive=False,
    )


def _prefixed(prefix: str) -> SettingsConfigDict:
    return SettingsConfigDict(
        env_file=[".env", str(ENV_FILE_PATH)],
        env_prefix=prefix,
        extra="ignore",
        frozen=True,
        case_sensitive=False,
    )


class ChunkingSettings(BaseConfigSettings):
    model_config = _prefixed("CHUNKING__")

    chunk_size: int = 600  # Target words per chunk
    overlap_size: int = 100  # Words to overlap between chunks
    min_chunk_size: int = 100  # Minimum words for a valid chunk
    section_based: bool = True


class ModalSettings(BaseConfigSettings):
    """Modal service that hosts both the embedding and reranker models."""

    model_config = _prefixed("MODAL__")

    base_url: str = ""  # e.g. https://<workspace>--knowledge-models-models-web.modal.run
    api_key: str = ""  # must match MODELS_API_KEY in the Modal secret
    timeout_seconds: float = 180.0  # long enough for a cold start
    embed_batch_size: int = 64
    # Interactive search budget; a cold start exceeds it, so search degrades to BM25
    cooldown_seconds: float = 30.0  # skip Modal this long after a failure
    # Per-process admission limit: one A10G serialises work, so bound queued requests
    max_concurrent_requests: int = Field(default=2, ge=1)
    queue_timeout_seconds: float = Field(default=5.0, ge=0)
    # A10G list price (~$1.10/hour); used only for the per-request cost estimate in traces
    cost_per_second: float = 0.000306


class AgenticSettings(BaseConfigSettings):
    """End-to-end deadline for one agentic request."""

    model_config = _prefixed("AGENTIC__")

    timeout_seconds: float = Field(default=300.0, gt=0)


class EmbeddingsSettings(BaseConfigSettings):
    """Qwen3-Embedding-4B on Modal, truncated to 1024 dimensions."""

    model_config = _prefixed("EMBEDDINGS__")

    model_name: str = "Qwen/Qwen3-Embedding-4B"
    embedding_dimension: int = 1024

    @field_validator("embedding_dimension")
    @classmethod
    def validate_dimension(cls, v: int) -> int:
        if v < 128 or v > 4096:
            raise ValueError("Embedding dimension must be between 128 and 4096")
        return v


class VectorSearchSettings(BaseConfigSettings):
    model_config = _prefixed("VECTOR_SEARCH__")

    embedding_dimension: int = 1024  # must match embeddings.embedding_dimension
    rrf_k_constant: float = 60.0
    rrf_candidates: int = 20  # top-N after RRF, sent to the reranker (50: 6.6 s per warm search, 20: 3.6 s; top-5 unchanged)
    top_k_default: int = 10
    balance_max_per_company: int = 3  # lifted for a company named in the question
    balance_min_per_question: int = 2  # only where relevant hits exist
    balance_max_total: int = 12


class RerankerSettings(BaseConfigSettings):
    """Qwen3-Reranker-4B on Modal."""

    model_config = _prefixed("RERANKER__")

    enabled: bool = True
    model_name: str = "Qwen/Qwen3-Reranker-4B"
    low_confidence_threshold: float = 0.3  # tune on the evaluation set
    # Benchmark-only cap, bounded by the service default (1024). None keeps that default.
    max_length: Optional[int] = None

    @field_validator("max_length")
    @classmethod
    def validate_max_length(cls, v: Optional[int]) -> Optional[int]:
        if v is not None and (v < 128 or v > 1024):
            raise ValueError("Reranker max_length must be between 128 and 1024")
        return v


class NVIDIANIMSettings(BaseConfigSettings):
    """Server LLM: NVIDIA NIM (OpenAI-compatible endpoint)."""

    model_config = _prefixed("NVIDIA_NIM__")

    base_url: str = "https://integrate.api.nvidia.com/v1"
    api_key: str = ""
    model: str = "meta/llama-3.1-70b-instruct"
    temperature: float = 0.7
    top_p: float = 0.9
    max_tokens: int = 4096
    timeout_seconds: int = 300
    stream: bool = True
    health_check_enabled: bool = True


class IngestionSettings(BaseConfigSettings):
    """Fetch, search and diagram providers. A provider without a key/URL is skipped."""

    model_config = _prefixed("INGESTION__")

    tinyfish_api_key: str = ""
    exa_api_key: str = ""
    parallel_api_key: str = ""
    crawl4ai_api_key: str = ""  # cloud plan, tried before the local container
    crawl4ai_cloud_url: str = "https://api.crawl4ai.com"
    crawl4ai_url: str = ""
    crawl4ai_token: str = ""
    llamaparse_api_key: str = ""
    image_gate_enabled: bool = True  # skip logos/icons before paying to describe them
    max_urls_per_source: int = 200


class LangfuseSettings(BaseConfigSettings):
    model_config = _prefixed("LANGFUSE_")  # single underscore: same names the Langfuse SDK reads

    public_key: str = ""
    secret_key: str = ""
    # Langfuse Cloud (EU). US region: https://us.cloud.langfuse.com
    host: str = "https://cloud.langfuse.com"
    enabled: bool = True
    flush_at: int = 15
    flush_interval: float = 1.0
    max_retries: int = 3
    timeout: int = 30
    debug: bool = False


class RedisSettings(BaseConfigSettings):
    model_config = _prefixed("REDIS__")

    host: str = "localhost"
    port: int = 6379
    password: str = ""
    db: int = 0
    decode_responses: bool = True
    socket_timeout: int = 30
    socket_connect_timeout: int = 30
    ttl_hours: int = 6


class TelegramSettings(BaseConfigSettings):
    model_config = _prefixed("TELEGRAM__")

    bot_token: str = ""
    enabled: bool = False
    owner_user_id: int = 0  # the only Telegram user served; 0 refuses everyone (fail closed)


class AuthSettings(BaseConfigSettings):
    """Reader key: search, read, ask. Admin key: also add/disable sources.

    With both empty the API is open (local development); set them before exposure.
    """

    model_config = _prefixed("AUTH__")

    reader_key: str = ""
    admin_key: str = ""


class MCPSettings(BaseConfigSettings):
    """MCP server bind address and the public URL clients use for bearer auth."""

    model_config = _prefixed("MCP__")

    host: str = "127.0.0.1"
    port: int = 8765
    public_url: str = "http://127.0.0.1:8765/mcp"


class RateLimitSettings(BaseConfigSettings):
    model_config = _prefixed("RATE_LIMIT__")

    enabled: bool = True
    requests_per_minute: int = 120


class Settings(BaseConfigSettings):
    app_version: str = "0.1.0"
    debug: bool = True
    environment: Literal["development", "staging", "production"] = "development"
    service_name: str = "rag-api"

    postgres_database_url: str = "postgresql://rag_user:rag_password@localhost:5432/rag_db"
    postgres_echo_sql: bool = False
    postgres_pool_size: int = 20
    postgres_max_overflow: int = 0

    # Airflow admin user created by airflow/entrypoint.sh; required for Airflow
    # and enforced non-default in staging/production.
    airflow_admin_username: str = ""
    airflow_admin_password: str = ""

    chunking: ChunkingSettings = Field(default_factory=ChunkingSettings)
    ingestion: IngestionSettings = Field(default_factory=IngestionSettings)
    modal: ModalSettings = Field(default_factory=ModalSettings)
    agentic: AgenticSettings = Field(default_factory=AgenticSettings)
    embeddings: EmbeddingsSettings = Field(default_factory=EmbeddingsSettings)
    vector_search: VectorSearchSettings = Field(default_factory=VectorSearchSettings)
    reranker: RerankerSettings = Field(default_factory=RerankerSettings)
    nvidia_nim: NVIDIANIMSettings = Field(default_factory=NVIDIANIMSettings)
    langfuse: LangfuseSettings = Field(default_factory=LangfuseSettings)
    redis: RedisSettings = Field(default_factory=RedisSettings)
    telegram: TelegramSettings = Field(default_factory=TelegramSettings)
    auth: AuthSettings = Field(default_factory=AuthSettings)
    mcp: MCPSettings = Field(default_factory=MCPSettings)
    rate_limit: RateLimitSettings = Field(default_factory=RateLimitSettings)

    @field_validator("postgres_database_url")
    @classmethod
    def validate_database_url(cls, v: str) -> str:
        if not (v.startswith("postgresql://") or v.startswith("postgresql+psycopg2://")):
            raise ValueError(
                "Database URL must start with 'postgresql://' or 'postgresql+psycopg2://'"
            )
        return v

    @model_validator(mode="after")
    def validate_deployment_safety(self) -> "Settings":
        """Refuse to boot staging/production with development defaults or weak credentials."""
        if self.environment not in ("staging", "production"):
            return self

        problems = []
        if self.debug:
            problems.append("DEBUG must be false")

        try:
            db_password = make_url(self.postgres_database_url).password or ""
        except Exception:
            db_password = ""
        if not db_password or db_password == "rag_password":
            problems.append("POSTGRES_DATABASE_URL must not use the default or an empty password")

        reader_key, admin_key = self.auth.reader_key, self.auth.admin_key
        if len(reader_key) < 32 or len(admin_key) < 32:
            problems.append(
                "AUTH__READER_KEY and AUTH__ADMIN_KEY must be set to at least 32 characters"
            )
        elif reader_key == admin_key:
            problems.append("AUTH__READER_KEY and AUTH__ADMIN_KEY must be distinct")

        if not self.airflow_admin_username or self.airflow_admin_username == "admin":
            problems.append("AIRFLOW_ADMIN_USERNAME must be set to a non-default value")
        if len(self.airflow_admin_password) < 8 or self.airflow_admin_password == "admin":
            problems.append(
                "AIRFLOW_ADMIN_PASSWORD must be at least 8 characters and not 'admin'"
            )

        if problems:
            raise ValueError(
                f"Unsafe configuration for {self.environment}: " + "; ".join(problems)
            )
        return self


def get_settings() -> Settings:
    return Settings()

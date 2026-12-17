import os
import ssl
from typing import Any, Literal
from urllib.parse import quote, urlsplit

from dotenv import load_dotenv
from pydantic import AliasChoices, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

load_dotenv()


class Settings(BaseSettings):
    APP_NAME: str = "saas-chatbot"
    APP_VERSION: str = "0.1.0"
    APP_ENV: str = "production"
    LOG_LEVEL: str = "INFO"
    LOCAL_STORAGE_DIR: str = "storage/uploads"
    B2_KEY_ID: str | None = Field(
        default=None,
        validation_alias=AliasChoices("B2_KEY_ID", "backblaze_key_id"),
    )
    B2_APPLICATION_KEY: str | None = Field(
        default=None,
        validation_alias=AliasChoices("B2_APPLICATION_KEY", "backblaze_app_key"),
    )
    B2_BUCKET_NAME: str | None = Field(
        default=None,
        validation_alias=AliasChoices("B2_BUCKET_NAME", "backblaze_key_name"),
    )
    B2_BUCKET_REGION: str = "us-east-005"
    B2_ENDPOINT_URL: str | None = None
    B2_UPLOAD_URL_TTL_SECONDS: int = Field(default=600, ge=60, le=3600)
    UPLOAD_MAX_FILE_BYTES: int = Field(default=52_428_800, gt=0)
    UPLOAD_MAX_BATCH_ITEMS: int = Field(default=10, ge=1, le=50)
    URL_FETCH_TIMEOUT_SECONDS: float = Field(default=20.0, gt=0, le=120)
    URL_FETCH_MAX_URL_LENGTH: int = Field(default=4096, ge=256, le=16384)
    URL_FETCH_MAX_BYTES: int = Field(default=10_485_760, gt=0)
    URL_FETCH_MAX_REDIRECTS: int = Field(default=3, ge=0, le=5)
    URL_FETCH_MAX_ATTEMPTS: int = Field(default=3, ge=1, le=3)
    EMBEDDING_PROVIDER: str = "vllm"
    VLLM_API_URL: str = "https://utensil-dispersal-untracked.ngrok-free.dev"
    VLLM_API_TIMEOUT_SECONDS: float = Field(default=300.0, gt=0, le=600)
    VLLM_EMBEDDING_MODEL: str = "vllm-embedding"
    LLM_PROVIDER: str = "vllm"
    LLM_TIMEOUT_SECONDS: float = Field(default=120.0, gt=0, le=600)
    OLLAMA_BASE_URL: str = "http://127.0.0.1:11434"
    OLLAMA_EMBEDDING_MODEL: str = "nomic-embed-text:latest"
    OLLAMA_CHAT_MODEL: str = "gpt-oss:20b"
    OLLAMA_TIMEOUT_SECONDS: float = Field(default=120.0, gt=0, le=600)
    VLLM_BASE_URL: str = "http://127.0.0.1:8000/v1"
    VLLM_API_KEY: str = "EMPTY"
    VLLM_MODEL: str = "meta-llama/Meta-Llama-3.1-8B-Instruct"
    GROK_BASE_URL: str = "https://api.x.ai/v1"
    GROK_API_KEY: str | None = None
    GROK_MODEL: str = "grok-3-mini"
    QDRANT_URL: str = "http://127.0.0.1:6333"
    QDRANT_API_KEY: str | None = None
    QDRANT_VECTOR_SIZE: int = Field(default=768, gt=0)
    CHAT_RETRIEVAL_TOP_K: int = Field(default=7, ge=1, le=20)
    CHAT_HYBRID_PREFETCH_LIMIT: int = Field(default=30, ge=1, le=200)
    CHAT_CONTEXT_MAX_CHARS: int = Field(default=16000, ge=1000, le=100000)
    TRAINING_MAX_ZIP_MEMBERS: int = Field(default=1000, ge=1, le=10000)
    TRAINING_MAX_EXPANDED_BYTES: int = Field(default=209_715_200, gt=0)
    TRAINING_MAX_COMPRESSION_RATIO: float = Field(default=100.0, gt=1)
    # Tokenizer used to count tokens when sizing chunks.
    CHUNK_TOKENIZER_ENCODING: str = "cl100k_base"
    # OCR (Tesseract) for PDF pages without a text layer; slower but needed for scanned PDFs.
    PDF_OCR_ENABLED: bool = True

    # --- Celery worker ---
    # Hard and soft limits for one training job. The soft limit lets the job report a timeout cleanly.
    TRAINING_SOFT_TIME_LIMIT_SECONDS: int = Field(default=3300, ge=60)
    TRAINING_TIME_LIMIT_SECONDS: int = Field(default=3600, ge=120)
    # Redis re-delivers an unacknowledged task after this long; must be longer than the hard limit.
    CELERY_VISIBILITY_TIMEOUT_SECONDS: int = Field(default=7200, ge=300)
    # Celery retries of a whole job while the API server is unreachable.
    TRAINING_TASK_MAX_RETRIES: int = Field(default=5, ge=0, le=20)
    # How often beat asks the API server to recover stuck jobs.
    TRAINING_SWEEP_INTERVAL_SECONDS: int = Field(default=120, ge=30, le=3600)
    # How often a running job tells the API it is alive (keep well under the API's stale threshold).
    TRAINING_HEARTBEAT_INTERVAL_SECONDS: float = Field(default=30.0, ge=5, le=300)

    # --- API server callbacks (the worker has no database) ---
    API_INTERNAL_URL: str = "http://127.0.0.1:8000"
    INTERNAL_API_TOKEN: str | None = None
    API_CALLBACK_TIMEOUT_SECONDS: float = Field(default=60.0, gt=0, le=600)

    # ================== Redis (Celery broker): local or AWS ==================
    # Chosen at runtime: "local" (Redis/Memurai on your machine) or "aws" (ElastiCache).
    REDIS_TARGET: Literal["local", "aws"] = "local"
    # Local Redis. CELERY_BROKER_URL is still accepted so older .env files keep working.
    REDIS_LOCAL_URL: str = Field(
        default="redis://127.0.0.1:6379/0",
        validation_alias=AliasChoices("REDIS_LOCAL_URL", "CELERY_BROKER_URL"),
    )
    # AWS ElastiCache: set AWS_REDIS_URL, or the host/port/db parts below.
    AWS_REDIS_URL: str | None = None
    AWS_REDIS_HOST: str | None = None
    AWS_REDIS_PORT: int = Field(default=6379, ge=1, le=65535)
    AWS_REDIS_DB: int = Field(default=0, ge=0, le=15)
    # In-transit encryption (TLS); ElastiCache certificates are publicly trusted, so they are verified.
    AWS_REDIS_TLS: bool = True
    # AUTH token, plus the user name when ElastiCache RBAC users are used. Both optional.
    AWS_REDIS_USERNAME: str | None = None
    AWS_REDIS_AUTH_TOKEN: str | None = None

    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore",
    )


    # ------------------------------------------------------------ Redis runtime

    @property
    def redis_url(self) -> str:
        """Broker URL for the selected Redis (REDIS_TARGET)."""
        if self.REDIS_TARGET == "local":
            return self.REDIS_LOCAL_URL
        if self.AWS_REDIS_URL:
            return self.AWS_REDIS_URL
        scheme = "rediss" if self.AWS_REDIS_TLS else "redis"
        auth = ""
        if self.AWS_REDIS_AUTH_TOKEN:
            user = quote(self.AWS_REDIS_USERNAME or "", safe="")
            auth = f"{user}:{quote(self.AWS_REDIS_AUTH_TOKEN, safe='')}@"
        return f"{scheme}://{auth}{self.AWS_REDIS_HOST}:{self.AWS_REDIS_PORT}/{self.AWS_REDIS_DB}"

    @property
    def redis_ssl_options(self) -> dict[str, Any] | None:
        """Celery ``broker_use_ssl`` options when the selected Redis uses TLS (rediss://)."""
        if not self.redis_url.startswith("rediss://"):
            return None
        return {"ssl_cert_reqs": ssl.CERT_REQUIRED}

    @property
    def redis_description(self) -> str:
        """Where Redis points, without secrets (safe to log)."""
        parts = urlsplit(self.redis_url)
        return f"{self.REDIS_TARGET} ({parts.scheme}://{parts.hostname}:{parts.port or 6379}{parts.path or '/0'})"

    # ----------------------------------------------------------------- checks

    @model_validator(mode="after")
    def _check_runtime_targets(self) -> "Settings":
        """Fail at startup if the selected AWS target is missing settings."""
        if self.REDIS_TARGET == "aws" and not (self.AWS_REDIS_URL or self.AWS_REDIS_HOST):
            raise ValueError("REDIS_TARGET=aws needs AWS_REDIS_URL or AWS_REDIS_HOST")
        return self



def drop_celery_env_overrides() -> None:
    """Make REDIS_TARGET the only thing that decides the broker.

    Celery lets a ``CELERY_BROKER_URL`` environment variable override the broker
    passed in code. ``load_dotenv`` puts that old .env name into the environment,
    so after Settings has read it (as the local Redis URL) it is removed here.
    """
    os.environ.pop("CELERY_BROKER_URL", None)


settings = Settings()
drop_celery_env_overrides()

import os
import ssl
from typing import Any, Literal
from urllib.parse import quote, urlsplit

from dotenv import load_dotenv
from pydantic import AliasChoices, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import URL, make_url

load_dotenv()

# SQLAlchemy driver per AWS engine (RDS / Aurora).
_DB_DRIVERS = {"mysql": "mysql+pymysql", "postgresql": "postgresql+psycopg", "mssql": "mssql+pyodbc"}
_DB_DEFAULT_PORTS = {"mysql": 3306, "postgresql": 5432, "mssql": 1433}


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

    # --- Celery producer (broker URL comes from the Redis section below) ---
    # Seconds to wait for Redis when sending a task before giving up (the sweeper re-sends later).
    CELERY_PUBLISH_TIMEOUT_SECONDS: float = Field(default=3.0, gt=0, le=30)

    # --- Internal worker API (Celery server -> API server callbacks) ---
    # Shared secret the Celery server sends in X-Internal-Token. Unset = internal API disabled.
    INTERNAL_API_TOKEN: str | None = None

    # --- Training job recovery (used by the sweeper) ---
    # A processing job whose worker has not reported for this long is treated as lost.
    TRAINING_HEARTBEAT_STALE_SECONDS: int = Field(default=300, ge=60, le=86400)
    # A queued job not picked up for this long is sent to Redis again.
    TRAINING_REDISPATCH_AFTER_SECONDS: int = Field(default=1800, ge=60, le=86400)
    # How many times a job may be started before it is failed for good.
    TRAINING_MAX_ATTEMPTS: int = Field(default=3, ge=1, le=10)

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

    # ==================== SQL database: local or AWS ====================
    # Chosen at runtime: "local" (SQLite file) or "aws" (Amazon RDS / Aurora).
    DATABASE_TARGET: Literal["local", "aws"] = "local"
    # Local database. DATABASE_URL is still accepted so older .env files keep working.
    DATABASE_LOCAL_URL: str = Field(
        default="sqlite:///./saas_chatbot.db",
        validation_alias=AliasChoices("DATABASE_LOCAL_URL", "DATABASE_URL"),
    )
    # AWS: either a full SQLAlchemy URL in AWS_DB_URL, or the parts below.
    AWS_DB_URL: str | None = None
    AWS_DB_ENGINE: Literal["mysql", "postgresql", "mssql"] = "mysql"
    AWS_DB_HOST: str | None = None
    AWS_DB_PORT: int | None = Field(default=None, ge=1, le=65535)  # default: 3306 / 5432 / 1433
    AWS_DB_NAME: str | None = None
    AWS_DB_USER: str | None = None
    AWS_DB_PASSWORD: str | None = None
    # Encrypt the connection (TLS). With AWS_DB_SSL_CA_PATH (the RDS CA bundle, e.g. global-bundle.pem)
    # the server certificate is also verified; without it the connection is encrypted but not verified.
    AWS_DB_SSL: bool = True
    AWS_DB_SSL_CA_PATH: str | None = None
    # SQL Server only: installed ODBC driver name.
    AWS_DB_ODBC_DRIVER: str = "ODBC Driver 18 for SQL Server"
    # Connection pool (ignored for SQLite).
    DB_POOL_SIZE: int = Field(default=5, ge=1, le=100)
    DB_MAX_OVERFLOW: int = Field(default=10, ge=0, le=100)
    DB_POOL_TIMEOUT_SECONDS: int = Field(default=30, ge=1, le=300)
    # Recycle connections before RDS/proxies drop idle ones.
    DB_POOL_RECYCLE_SECONDS: int = Field(default=1800, ge=60, le=86400)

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

    # --------------------------------------------------------- Database runtime

    @property
    def database_url(self) -> str:
        """SQLAlchemy URL for the selected database (DATABASE_TARGET)."""
        if self.DATABASE_TARGET == "local":
            return self.DATABASE_LOCAL_URL
        if self.AWS_DB_URL:
            return self.AWS_DB_URL
        engine = self.AWS_DB_ENGINE
        query: dict[str, str] = {}
        if engine == "mysql":
            query["charset"] = "utf8mb4"
        elif engine == "mssql":
            query["driver"] = self.AWS_DB_ODBC_DRIVER
            query["Encrypt"] = "yes" if self.AWS_DB_SSL else "no"
            # Verify the certificate only when a CA is configured (install it in the OS trust store).
            query["TrustServerCertificate"] = "no" if self.AWS_DB_SSL_CA_PATH else "yes"
        url = URL.create(
            _DB_DRIVERS[engine],
            username=self.AWS_DB_USER,
            password=self.AWS_DB_PASSWORD,
            host=self.AWS_DB_HOST,
            port=self.AWS_DB_PORT or _DB_DEFAULT_PORTS[engine],
            database=self.AWS_DB_NAME,
            query=query,
        )
        return url.render_as_string(hide_password=False)

    @property
    def database_engine_kwargs(self) -> dict[str, Any]:
        """``create_engine`` options for the selected database: pooling and TLS."""
        url = make_url(self.database_url)
        backend = url.get_backend_name()
        if backend == "sqlite":
            return {"connect_args": {"check_same_thread": False}, "pool_pre_ping": True}
        kwargs: dict[str, Any] = {
            "pool_pre_ping": True,
            "pool_size": self.DB_POOL_SIZE,
            "max_overflow": self.DB_MAX_OVERFLOW,
            "pool_timeout": self.DB_POOL_TIMEOUT_SECONDS,
            "pool_recycle": self.DB_POOL_RECYCLE_SECONDS,
        }
        connect_args: dict[str, Any] = {}
        if self.DATABASE_TARGET == "aws" and self.AWS_DB_SSL:
            ca = self.AWS_DB_SSL_CA_PATH
            if backend == "mysql":
                # PyMySQL: with a CA the certificate and host name are verified.
                connect_args["ssl"] = {"ca": ca} if ca else {"check_hostname": False}
            elif backend == "postgresql":
                connect_args.update({"sslmode": "verify-full", "sslrootcert": ca} if ca else {"sslmode": "require"})
        if connect_args:
            kwargs["connect_args"] = connect_args
        return kwargs

    @property
    def database_description(self) -> str:
        """Where the database points, without secrets (safe to log)."""
        url = make_url(self.database_url)
        if url.get_backend_name() == "sqlite":
            return f"{self.DATABASE_TARGET} (sqlite {url.database})"
        return f"{self.DATABASE_TARGET} ({url.drivername} {url.host}:{url.port}/{url.database})"

    # ----------------------------------------------------------------- checks

    @model_validator(mode="after")
    def _check_runtime_targets(self) -> "Settings":
        """Fail at startup if the selected AWS target is missing settings."""
        if self.REDIS_TARGET == "aws" and not (self.AWS_REDIS_URL or self.AWS_REDIS_HOST):
            raise ValueError("REDIS_TARGET=aws needs AWS_REDIS_URL or AWS_REDIS_HOST")
        if self.DATABASE_TARGET == "aws" and not self.AWS_DB_URL:
            missing = [
                name
                for name in ("AWS_DB_HOST", "AWS_DB_NAME", "AWS_DB_USER", "AWS_DB_PASSWORD")
                if not getattr(self, name)
            ]
            if missing:
                raise ValueError(f"DATABASE_TARGET=aws needs AWS_DB_URL or {', '.join(missing)}")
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

"""Runtime choice of local vs AWS for the SQL database and Redis (config-driven)."""

import os
import ssl
import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError
from sqlalchemy.engine import make_url

from infrastructure.database.session import create_database_engine
from infrastructure.messaging.celery_dispatcher import create_producer
from modules.chatbots.uploads import MAX_STORAGE_KEY_LENGTH, UploadService
from shared.config.config import Settings
from shared.schemas.models import TenantContext

API_ROOT = Path(__file__).resolve().parents[2]
AWS_DB = {
    "DATABASE_TARGET": "aws",
    "AWS_DB_HOST": "mydb.abc123.us-east-1.rds.amazonaws.com",
    "AWS_DB_NAME": "chatbot",
    "AWS_DB_USER": "app",
    "AWS_DB_PASSWORD": "p@ss:w/rd%#",
}


def settings(**values) -> Settings:
    # _env_file=None: ignore any local .env so each test sees only its own values.
    return Settings(_env_file=None, **values)


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch):
    for name in list(os.environ):
        if name.startswith(("AWS_DB_", "AWS_REDIS_", "DATABASE_", "REDIS_")) or name == "CELERY_BROKER_URL":
            monkeypatch.delenv(name, raising=False)


# ----------------------------------------------------------------- defaults


def test_defaults_are_local_sqlite_and_local_redis():
    config = settings()
    assert config.database_url == "sqlite:///./saas_chatbot.db"
    assert config.redis_url == "redis://127.0.0.1:6379/0"
    assert config.redis_ssl_options is None
    assert config.database_engine_kwargs["connect_args"] == {"check_same_thread": False}


def test_old_env_names_still_work_for_local_targets(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "sqlite:///./other.db")
    monkeypatch.setenv("CELERY_BROKER_URL", "redis://10.0.0.5:6379/2")
    config = settings()
    assert config.database_url == "sqlite:///./other.db"
    assert config.redis_url == "redis://10.0.0.5:6379/2"


# -------------------------------------------------------------------- Redis


def test_aws_redis_uses_tls_and_escapes_the_auth_token():
    config = settings(REDIS_TARGET="aws", AWS_REDIS_HOST="master.cache.amazonaws.com", AWS_REDIS_AUTH_TOKEN="t/k@n:1")
    assert config.redis_url == "rediss://:t%2Fk%40n%3A1@master.cache.amazonaws.com:6379/0"
    assert config.redis_ssl_options == {"ssl_cert_reqs": ssl.CERT_REQUIRED}
    assert "t/k@n" not in config.redis_description and "t%2F" not in config.redis_description


def test_aws_redis_with_rbac_user_db_and_without_tls():
    config = settings(
        REDIS_TARGET="aws",
        AWS_REDIS_HOST="h",
        AWS_REDIS_PORT=6380,
        AWS_REDIS_DB=3,
        AWS_REDIS_TLS=False,
        AWS_REDIS_USERNAME="app",
        AWS_REDIS_AUTH_TOKEN="secret",
    )
    assert config.redis_url == "redis://app:secret@h:6380/3"
    assert config.redis_ssl_options is None


def test_aws_redis_full_url_overrides_parts():
    config = settings(REDIS_TARGET="aws", AWS_REDIS_URL="rediss://x.cache.amazonaws.com:6379/1", AWS_REDIS_HOST="ignored")
    assert config.redis_url == "rediss://x.cache.amazonaws.com:6379/1"
    assert config.redis_ssl_options is not None


def test_aws_redis_without_host_fails_at_startup():
    with pytest.raises(ValidationError, match="AWS_REDIS_URL or AWS_REDIS_HOST"):
        settings(REDIS_TARGET="aws")


def test_celery_producer_uses_selected_redis_and_tls():
    producer = create_producer(settings(REDIS_TARGET="aws", AWS_REDIS_HOST="master.cache.amazonaws.com"))
    assert producer.conf.broker_url == "rediss://master.cache.amazonaws.com:6379/0"
    assert producer.conf.broker_use_ssl == {"ssl_cert_reqs": ssl.CERT_REQUIRED}
    local = create_producer(settings())
    assert local.conf.broker_url == "redis://127.0.0.1:6379/0"
    assert not local.conf.broker_use_ssl


# ----------------------------------------------------------------- database


def test_aws_mysql_url_pool_and_tls():
    config = settings(**AWS_DB)
    url = make_url(config.database_url)
    assert url.drivername == "mysql+pymysql"
    assert (url.host, url.port, url.database, url.username) == (AWS_DB["AWS_DB_HOST"], 3306, "chatbot", "app")
    assert url.password == "p@ss:w/rd%#"  # special characters survive
    assert url.query["charset"] == "utf8mb4"
    kwargs = config.database_engine_kwargs
    assert kwargs["pool_pre_ping"] and kwargs["pool_size"] == 5 and kwargs["pool_recycle"] == 1800
    assert kwargs["connect_args"] == {"ssl": {"check_hostname": False}}
    assert "p@ss" not in config.database_description


def test_aws_mysql_verifies_certificate_with_rds_ca_bundle():
    config = settings(**AWS_DB, AWS_DB_SSL_CA_PATH="/etc/ssl/rds/global-bundle.pem")
    assert config.database_engine_kwargs["connect_args"] == {"ssl": {"ca": "/etc/ssl/rds/global-bundle.pem"}}


def test_aws_postgresql_url_and_sslmode():
    config = settings(**AWS_DB, AWS_DB_ENGINE="postgresql")
    url = make_url(config.database_url)
    assert (url.drivername, url.port) == ("postgresql+psycopg", 5432)
    assert config.database_engine_kwargs["connect_args"] == {"sslmode": "require"}
    verified = settings(**AWS_DB, AWS_DB_ENGINE="postgresql", AWS_DB_SSL_CA_PATH="/ca.pem")
    assert verified.database_engine_kwargs["connect_args"] == {"sslmode": "verify-full", "sslrootcert": "/ca.pem"}


def test_aws_sql_server_url_uses_odbc_driver_and_encryption():
    config = settings(**AWS_DB, AWS_DB_ENGINE="mssql")
    url = make_url(config.database_url)
    assert (url.drivername, url.port) == ("mssql+pyodbc", 1433)
    assert url.query["driver"] == "ODBC Driver 18 for SQL Server"
    assert url.query["Encrypt"] == "yes" and url.query["TrustServerCertificate"] == "yes"
    assert "connect_args" not in config.database_engine_kwargs


def test_aws_ssl_can_be_disabled_and_port_overridden():
    config = settings(**AWS_DB, AWS_DB_SSL=False, AWS_DB_PORT=3307)
    assert make_url(config.database_url).port == 3307
    assert "connect_args" not in config.database_engine_kwargs


def test_aws_full_url_overrides_parts():
    config = settings(DATABASE_TARGET="aws", AWS_DB_URL="postgresql+psycopg://u:p@h:5432/d")
    assert config.database_url == "postgresql+psycopg://u:p@h:5432/d"


def test_aws_database_without_credentials_fails_at_startup():
    with pytest.raises(ValidationError, match="AWS_DB_HOST, AWS_DB_NAME, AWS_DB_USER, AWS_DB_PASSWORD"):
        settings(DATABASE_TARGET="aws")


def test_engine_is_built_for_aws_without_connecting():
    engine = create_database_engine(config=settings(**AWS_DB, DB_POOL_SIZE=7))
    try:
        assert engine.url.drivername == "mysql+pymysql"
        assert engine.pool.size() == 7
    finally:
        engine.dispose()


@pytest.mark.parametrize(
    ("engine_name", "expected"),
    [("mysql", "VARCHAR(768)"), ("postgresql", "VARCHAR(768)"), ("mssql", "VARCHAR(768)")],
)
def test_all_migrations_compile_for_each_aws_engine(engine_name, expected):
    """Offline Alembic run: the whole schema history renders as valid DDL for each engine."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(("AWS_DB_", "DATABASE_"))}
    env.update({**AWS_DB, "AWS_DB_ENGINE": engine_name})
    result = subprocess.run(
        [sys.executable, "-m", "alembic", "upgrade", "head", "--sql"],
        cwd=API_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    sql = result.stdout
    assert "CREATE TABLE uploads" in sql and "CREATE TABLE training_jobs" in sql
    assert f"storage_key {expected}" in sql
    assert "heartbeat_at" in sql and "0004_training_job_lifecycle" in sql


# --------------------------------------------------------------- storage key


def test_storage_key_fits_column_even_for_long_non_english_filenames():
    context = TenantContext("t" * 128, "owner")
    name = "اردو" * 60 + ".pdf"  # 244 chars (under the 255 filename limit) -> ~1400 when URL-encoded
    key = UploadService._object_key(context, "pending/" + "a" * 36, name)
    assert len(key) <= MAX_STORAGE_KEY_LENGTH
    assert key.endswith(".pdf")
    normal = UploadService._object_key(context, "abc", "report final.pdf")
    assert normal.endswith("abc-report%20final.pdf")


def test_stale_celery_broker_env_var_cannot_override_the_selected_redis(monkeypatch):
    """Celery prefers CELERY_BROKER_URL from the environment; REDIS_TARGET must still win."""
    monkeypatch.setenv("CELERY_BROKER_URL", "redis://REDIS_HOST:6379/0")
    producer = create_producer(settings(REDIS_TARGET="aws", AWS_REDIS_HOST="master.cache.amazonaws.com"))
    assert producer.conf.broker_url == "rediss://master.cache.amazonaws.com:6379/0"
    assert "CELERY_BROKER_URL" not in os.environ

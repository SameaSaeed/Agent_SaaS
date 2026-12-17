"""The Celery server picks local Redis or AWS ElastiCache at runtime from config."""

import os
import ssl

import pytest
from pydantic import ValidationError

from shared.config.config import Settings


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch):
    for name in list(os.environ):
        if name.startswith(("AWS_REDIS_", "REDIS_")) or name == "CELERY_BROKER_URL":
            monkeypatch.delenv(name, raising=False)


def settings(**values) -> Settings:
    return Settings(_env_file=None, **values)


def test_default_is_local_redis_without_tls():
    config = settings()
    assert config.redis_url == "redis://127.0.0.1:6379/0"
    assert config.redis_ssl_options is None


def test_old_celery_broker_url_name_still_sets_local_redis(monkeypatch):
    monkeypatch.setenv("CELERY_BROKER_URL", "redis://192.168.1.9:6379/4")
    assert settings().redis_url == "redis://192.168.1.9:6379/4"


def test_aws_elasticache_with_tls_and_auth_token():
    config = settings(REDIS_TARGET="aws", AWS_REDIS_HOST="master.x.cache.amazonaws.com", AWS_REDIS_AUTH_TOKEN="s3cr3t")
    assert config.redis_url == "rediss://:s3cr3t@master.x.cache.amazonaws.com:6379/0"
    assert config.redis_ssl_options == {"ssl_cert_reqs": ssl.CERT_REQUIRED}
    assert "s3cr3t" not in config.redis_description


def test_aws_without_host_fails_at_startup():
    with pytest.raises(ValidationError):
        settings(REDIS_TARGET="aws")


def test_worker_has_no_database_settings():
    assert not hasattr(settings(), "database_url")


def test_worker_broker_ignores_stale_celery_broker_env_var(monkeypatch):
    monkeypatch.setenv("CELERY_BROKER_URL", "redis://REDIS_HOST:6379/0")
    import importlib

    import worker.celeryconfig as celeryconfig

    reloaded = importlib.reload(celeryconfig)
    assert "REDIS_HOST" not in reloaded.broker_url
    assert "CELERY_BROKER_URL" not in os.environ

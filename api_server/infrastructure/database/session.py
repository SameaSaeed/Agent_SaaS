"""SQLAlchemy engine and request-scoped session lifecycle.

The database is chosen at runtime from config (``DATABASE_TARGET``): the local
SQLite file or AWS RDS/Aurora (MySQL, PostgreSQL, or SQL Server), with pooling
and TLS options built in ``Settings.database_engine_kwargs``.
"""

from collections.abc import Generator

from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from shared.config.config import Settings, settings


def create_database_engine(database_url: str | None = None, *, config: Settings = settings) -> Engine:
    """Create the engine for the configured database, or for an explicit URL (tests/tools)."""
    if database_url is None:
        return create_engine(config.database_url, **config.database_engine_kwargs)
    connect_args = {"check_same_thread": False} if database_url.startswith("sqlite") else {}
    return create_engine(database_url, connect_args=connect_args, pool_pre_ping=True)


engine = create_database_engine()
SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


def get_db_session() -> Generator[Session, None, None]:
    """Yield a request-scoped database session and always close it."""
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()

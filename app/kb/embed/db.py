"""Database wiring.

The application runs on PostgreSQL 16 with pgvector; the test suite runs on an
in-memory SQLite database so the pipeline can be exercised without a server.
Both paths share the same ORM models and the same job code.
"""
from __future__ import annotations

import os

from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from .models import Base

DSN_ENV = "KB_DATABASE_URL"

MEMORY_DSN = "sqlite+pysqlite://"


def make_engine(dsn: str | None = None, *, echo: bool = False) -> Engine:
    """Create an engine for the given DSN (defaults to KB_DATABASE_URL)."""
    url = dsn or os.environ.get(DSN_ENV) or ""
    if not url:
        raise RuntimeError(
            f"{DSN_ENV} is not set; point it at the PostgreSQL 16 + pgvector database"
        )
    kwargs: dict[str, object] = {"echo": echo, "future": True}
    if url.startswith("sqlite") and ":memory:" in url:
        # One shared connection so every session sees the same in-memory schema.
        kwargs["poolclass"] = StaticPool
        kwargs["connect_args"] = {"check_same_thread": False}
    return create_engine(url, **kwargs)


def make_session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(bind=engine, expire_on_commit=False, future=True)


def create_all(engine: Engine) -> None:
    """Create the tables directly (tests and local demos only)."""
    Base.metadata.create_all(engine)

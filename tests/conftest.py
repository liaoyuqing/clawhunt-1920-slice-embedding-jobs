"""Shared fixtures.

Two tracks, chosen by the environment:

* **PostgreSQL 16 + pgvector** when ``KB_TEST_DATABASE_URL`` points at a
  postgres DSN. The schema is built once per session by running the real
  Alembic migration (``alembic upgrade head``) against a freshly dropped
  database, so the ``vector(1024)`` column and the unified business fields
  are the ones the migration actually creates. Each test then resets the two
  tables with ``TRUNCATE ... RESTART IDENTITY CASCADE``.
* **In-memory SQLite** when no DSN is set, so the suite still runs on a
  machine without a database server. The same models and job code run; only
  the vector column degrades to JSON.

On the PostgreSQL track the fixture vectors are 1024-wide, matching the real
``vector(1024)`` column, so a wrong-width vector is rejected by the database as
well as by the job guard.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.kb.embed.config import EmbedConfig
from app.kb.embed.models import Base, KbChunk

REPO_ROOT = Path(__file__).resolve().parents[1]
PG_URL = os.environ.get("KB_TEST_DATABASE_URL", "").strip()
USE_PG = PG_URL.startswith("postgresql")

# On PostgreSQL the real column is vector(1024); mirror it so a wrong width is
# rejected by the database too. On SQLite the width is irrelevant.
TEST_DIM = 1024 if USE_PG else 16
TEST_VERSION = "stub-embed-v1"


def _alembic_upgrade() -> None:
    """Build the schema from an empty database with the shipped migration."""
    from alembic import command
    from alembic.config import Config

    os.environ["KB_DATABASE_URL"] = PG_URL
    os.environ["KB_EMBED_DIM"] = str(TEST_DIM)
    config = Config(str(REPO_ROOT / "alembic.ini"))
    command.upgrade(config, "head")


@pytest.fixture(scope="session")
def _pg_schema():
    """Drop any leftover objects, then build the schema with alembic."""
    if not USE_PG:
        yield None
        return
    engine = create_engine(PG_URL, future=True)
    with engine.begin() as conn:
        conn.execute(text("DROP TABLE IF EXISTS kb_embed_progress CASCADE"))
        conn.execute(text("DROP TABLE IF EXISTS kb_chunk CASCADE"))
        conn.execute(text("DROP TABLE IF EXISTS alembic_version CASCADE"))
    engine.dispose()
    _alembic_upgrade()
    yield None


@pytest.fixture()
def engine(_pg_schema):
    if USE_PG:
        eng = create_engine(PG_URL, future=True)
        with eng.begin() as conn:
            conn.execute(text("TRUNCATE kb_chunk, kb_embed_progress RESTART IDENTITY CASCADE"))
        yield eng
        eng.dispose()
        return
    eng = create_engine(
        "sqlite+pysqlite://",
        future=True,
        poolclass=StaticPool,
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(eng)
    yield eng
    eng.dispose()


@pytest.fixture()
def session(engine):
    factory = sessionmaker(bind=engine, expire_on_commit=False, future=True)
    with factory() as sess:
        yield sess


@pytest.fixture()
def config():
    return EmbedConfig(dim=TEST_DIM, model_version=TEST_VERSION, batch_size=32, backoff_base=1.0)


def make_chunks(session, count: int, *, doc_size: int = 1, prefix: str = "slice") -> list[KbChunk]:
    """Insert `count` fictional slices spread over documents of `doc_size`."""
    chunks: list[KbChunk] = []
    for index in range(count):
        doc_number = index // doc_size
        ordinal = index % doc_size
        chunk = KbChunk(
            doc_id="11111111-1111-4111-8111-%012d" % doc_number,
            ordinal=ordinal,
            content="%s %05d fictional policy text" % (prefix, index),
        )
        session.add(chunk)
        chunks.append(chunk)
    session.commit()
    return chunks


@pytest.fixture()
def chunks(session):
    return make_chunks(session, 40)


class FakeClock:
    """Records requested sleeps instead of waiting."""

    def __init__(self) -> None:
        self.delays: list[float] = []

    def __call__(self, seconds: float) -> None:
        self.delays.append(seconds)

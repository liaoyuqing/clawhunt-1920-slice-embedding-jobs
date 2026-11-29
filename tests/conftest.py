"""Shared fixtures: an in-memory database, a config and fictional slices.

All data is invented for this ticket. No real person or company appears.
"""
from __future__ import annotations

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.kb.embed.config import EmbedConfig
from app.kb.embed.models import Base, KbChunk

TEST_DIM = 16
TEST_VERSION = "stub-embed-v1"


@pytest.fixture()
def engine():
    engine = create_engine(
        "sqlite+pysqlite://",
        future=True,
        poolclass=StaticPool,
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(engine)
    yield engine
    engine.dispose()


@pytest.fixture()
def session(engine):
    factory = sessionmaker(bind=engine, expire_on_commit=False, future=True)
    with factory() as session:
        yield session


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
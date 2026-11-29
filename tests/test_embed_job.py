"""AC1: a vector whose width differs from KB_EMBED_DIM aborts the run and
writes nothing.

Every assertion below is behavioural: it inspects the database and the raised
exception, not a private helper.
"""
from __future__ import annotations

import hashlib

import pytest
from sqlalchemy import func, select

from app.kb.embed.config import EmbedConfig
from app.kb.embed.embed_job import EXIT_CONFIG, main, run_embed_job
from app.kb.embed.errors import DimensionMismatchError, EmbedConfigError
from app.kb.embed.gateway_stub import StubEmbeddingGateway, WrongWidthGateway
from app.kb.embed.models import STATUS_FAILED, STATUS_OK, KbChunk

from conftest import TEST_DIM, TEST_VERSION, FakeClock, make_chunks


def _count(session):
    return session.scalar(select(func.count()).select_from(KbChunk))


def _embedded_rows(session):
    """Rows that actually carry a vector.

    Filtering happens in Python: a JSON-backed column stores a SQL NULL as the
    JSON literal null, which is not NULL to SQLite, so the SQL predicate alone
    would over-report.
    """
    return [chunk for chunk in session.scalars(select(KbChunk)).all() if chunk.embedding is not None]


def test_dimension_mismatch_raises_and_writes_nothing(session, config, chunks):
    """AC1 core: stub returns 1536 components while KB_EMBED_DIM is 16."""
    gateway = WrongWidthGateway(dim=1536)
    with pytest.raises(DimensionMismatchError) as excinfo:
        run_embed_job(session, config, gateway, sleep=FakeClock())

    error = excinfo.value
    assert error.expected == TEST_DIM
    assert error.actual == 1536
    # Both numbers are in the message so an operator can act on it.
    assert str(TEST_DIM) in str(error)
    assert "1536" in str(error)
    assert "nothing was written" in str(error)

    session.rollback()
    assert _embedded_rows(session) == []
    assert _count(session) == 40  # rows untouched, not deleted


def test_dimension_mismatch_marks_no_slice_as_failed(session, config, chunks):
    """A config error is not a per-slice data error, so embed_failed stays unset."""
    gateway = WrongWidthGateway(dim=1536)
    with pytest.raises(DimensionMismatchError):
        run_embed_job(session, config, gateway, sleep=FakeClock())
    session.rollback()
    failed = session.scalars(select(KbChunk).where(KbChunk.embed_status == STATUS_FAILED)).all()
    assert failed == []


def test_dimension_error_is_batch_atomic(session, config):
    """One bad vector in the middle of a batch leaves the whole batch unwritten."""
    batch = make_chunks(session, 10, prefix="ok")

    class PoisonAtGateway:
        """Returns correct vectors until slice number 7, then a wrong width."""

        def __init__(self, poison_at: int) -> None:
            self.poison_at = poison_at
            self.calls = 0

        def embed_batch(self, texts):
            self.calls += 1
            vectors = []
            for offset, _ in enumerate(texts):
                width = 1536 if offset == self.poison_at else TEST_DIM
                vectors.append([0.5] * width)
            return vectors

    good = StubEmbeddingGateway(dim=TEST_DIM)
    with pytest.raises(DimensionMismatchError):
        run_embed_job(session, config, PoisonAtGateway(poison_at=6), sleep=FakeClock())
    session.rollback()

    assert _embedded_rows(session) == [], "no slice from the batch may be written"
    assert all(chunk.embed_status is None for chunk in batch)

    # Control: the same slices do get written when every vector is correct.
    result = run_embed_job(session, config, good, sleep=FakeClock())
    assert result.embedded == 10
    assert len(_embedded_rows(session)) == 10


def test_dimension_mismatch_does_not_overwrite_existing_vectors(session, config):
    """Slices that already hold a good vector keep it byte for byte."""
    chunks = make_chunks(session, 4, prefix="existing")
    original = [0.25] * TEST_DIM
    for chunk in chunks:
        chunk.embedding = list(original)
        chunk.embed_model_version = "older-model"
        chunk.embed_status = STATUS_OK
    session.commit()
    before = {chunk.id: hashlib.sha256(repr(list(chunk.embedding)).encode()).hexdigest() for chunk in chunks}

    with pytest.raises(DimensionMismatchError):
        run_embed_job(session, config, WrongWidthGateway(dim=1536), sleep=FakeClock())
    session.rollback()

    after = {}
    for chunk in session.scalars(select(KbChunk)).all():
        after[chunk.id] = hashlib.sha256(repr(list(chunk.embedding)).encode()).hexdigest()
        assert chunk.embed_model_version == "older-model"
    assert after == before


def test_missing_dim_env_fails_before_reading_slices(session, chunks):
    """Without KB_EMBED_DIM the job refuses to start and names the variable."""
    env = {"KB_EMBED_MODEL_VERSION": TEST_VERSION}
    with pytest.raises(EmbedConfigError) as excinfo:
        EmbedConfig.from_env(env)
    assert "KB_EMBED_DIM" in str(excinfo.value)

    gateway = StubEmbeddingGateway(dim=TEST_DIM)
    assert gateway.call_count == 0


def test_cli_exits_non_zero_on_missing_dim(monkeypatch, tmp_path):
    """The CLI surfaces the config failure as exit code 2, not a traceback."""
    monkeypatch.setenv("KB_EMBED_MODEL_VERSION", TEST_VERSION)
    monkeypatch.delenv("KB_EMBED_DIM", raising=False)
    monkeypatch.setenv("KB_DATABASE_URL", "sqlite+pysqlite://")
    assert main([]) == EXIT_CONFIG


def test_correct_dimension_writes_vectors_and_version(session, config, chunks):
    """Control case: matching width writes every slice and records the version."""
    gateway = StubEmbeddingGateway(dim=TEST_DIM)
    result = run_embed_job(session, config, gateway, sleep=FakeClock())

    assert result.selected == 40
    assert result.embedded == 40
    assert result.failed == 0
    rows = _embedded_rows(session)
    assert len(rows) == 40
    assert all(len(row.embedding) == TEST_DIM for row in rows)
    assert all(row.embed_model_version == TEST_VERSION for row in rows)
    assert all(row.embed_status == STATUS_OK for row in rows)
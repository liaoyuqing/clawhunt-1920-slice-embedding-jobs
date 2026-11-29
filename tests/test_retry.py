"""AC2: two consecutive gateway failures followed by a success still
produce a vector; failures that outlast the attempt budget are marked
embed_failed and retried on the next run.
"""
from __future__ import annotations

import hashlib

import pytest
from sqlalchemy import select

from app.kb.embed.embed_job import run_embed_job
from app.kb.embed.errors import GatewayRetryableError
from app.kb.embed.gateway_stub import AlwaysFailingGateway, FatalGateway, StubEmbeddingGateway
from app.kb.embed.models import STATUS_FAILED, STATUS_OK, KbChunk

from conftest import TEST_DIM, TEST_VERSION, FakeClock, make_chunks


def _rows(session):
    return list(session.scalars(select(KbChunk)).all())


def _embedded(session):
    return [chunk for chunk in _rows(session) if chunk.embedding is not None]


def test_two_failures_then_success_writes_the_vector(session, config):
    """AC2 core: call 1 and 2 time out, call 3 succeeds, the slice gets a vector."""
    make_chunks(session, 1, prefix="flaky")
    gateway = StubEmbeddingGateway(dim=TEST_DIM, raise_first=2, failure_error=GatewayRetryableError)
    clock = FakeClock()

    result = run_embed_job(session, config, gateway, sleep=clock)

    assert result.embedded == 1
    assert result.failed == 0
    assert gateway.call_count == 3, "exactly three gateway attempts"
    assert result.calls == 3
    rows = _rows(session)
    assert len(rows) == 1
    assert rows[0].embedding is not None
    assert len(rows[0].embedding) == TEST_DIM
    assert rows[0].embed_model_version == TEST_VERSION
    assert rows[0].embed_status == STATUS_OK


def test_retry_delays_double(session, config):
    """AC2: the wait between attempts grows 1s, then 2s."""
    make_chunks(session, 1, prefix="flaky")
    gateway = StubEmbeddingGateway(dim=TEST_DIM, raise_first=2)
    clock = FakeClock()

    run_embed_job(session, config, gateway, sleep=clock)

    assert clock.delays == [1.0, 2.0], "exponential backoff, base 1s"
    assert clock.delays == [config.backoff_delay(1), config.backoff_delay(2)]


def test_three_failures_mark_embed_failed(session, config):
    """AC2: exhausting the budget marks the slice instead of writing a vector."""
    make_chunks(session, 1, prefix="broken")
    gateway = AlwaysFailingGateway(GatewayRetryableError)

    result = run_embed_job(session, config, gateway, sleep=FakeClock())

    assert result.embedded == 0
    assert result.failed == 1
    assert gateway.call_count == 4, "three batch attempts, then one isolation attempt"
    assert result.delays == [1.0, 2.0], "backoff applies to the batch attempts only"
    row = _rows(session)[0]
    assert row.embedding is None
    assert row.embed_status == STATUS_FAILED
    assert row.embed_failed_at is not None
    assert row.embed_attempts == 1


def test_failed_slice_is_selected_again_next_run(session, config):
    """AC2: embed_failed is retried by the following run, not abandoned."""
    make_chunks(session, 1, prefix="broken")
    run_embed_job(session, config, AlwaysFailingGateway(), sleep=FakeClock())
    assert _rows(session)[0].embed_status == STATUS_FAILED

    healthy = StubEmbeddingGateway(dim=TEST_DIM)
    second = run_embed_job(session, config, healthy, sleep=FakeClock())

    assert second.selected == 1, "the failed slice is still pending"
    assert second.embedded == 1
    row = _rows(session)[0]
    assert row.embed_status == STATUS_OK
    assert row.embedding is not None
    assert row.embed_attempts == 0, "attempt counter resets after a success"


def test_failed_batch_isolates_only_the_bad_slice(session, config):
    """AC2: the batch keeps the retry budget; a single bad slice is isolated.

    The batch is retried three times as a unit (the retry unit is the batch, as
    the requirement's "32 slices per call" asks). Only after that budget is spent
    does a single-attempt isolation pass run, so the one poisoned slice is marked
    embed_failed while the other 31 still receive their vectors.
    """
    make_chunks(session, 32, prefix="mixed")
    poison = "mixed 00007 fictional policy text"

    class PoisonOne:
        """Fails any multi-slice call; single-slice calls fail only for the poison."""

        def __init__(self) -> None:
            self.calls = 0
            self._inner = StubEmbeddingGateway(dim=TEST_DIM)

        def embed_batch(self, texts):
            self.calls += 1
            if len(texts) > 1:
                raise GatewayRetryableError("batch endpoint timing out")
            if texts[0] == self.poison:
                raise GatewayRetryableError("this input always fails")
            return self._inner.embed_batch(texts)

        poison = "mixed 00007 fictional policy text"

    gateway = PoisonOne()
    result = run_embed_job(session, config, gateway, sleep=FakeClock())

    batch = result.batches[0]
    assert batch.mode == "isolated"
    assert batch.calls == 3 + 32, "3 whole-batch attempts, then 32 single attempts"
    assert result.calls == batch.calls
    assert result.failed == 1
    assert result.embedded == 31

    embedded = _embedded(session)
    assert len(embedded) == 31
    assert poison not in [chunk.content for chunk in embedded]
    failed = [chunk for chunk in _rows(session) if chunk.embed_status == STATUS_FAILED]
    assert [chunk.content for chunk in failed] == [poison]
    assert all(chunk.embedding is None for chunk in failed)

    retry = StubEmbeddingGateway(dim=TEST_DIM)
    second = run_embed_job(session, config, retry, sleep=FakeClock())
    assert second.selected == 1, "only the failed slice is retried next run"
    assert second.embedded == 1
    assert len(_embedded(session)) == 32


def test_dead_batch_does_not_block_the_next_batch(session, config):
    """AC2: a batch that keeps failing is marked failed and later batches still run."""
    chunks = make_chunks(session, 64, prefix="dead")
    dead = {chunk.content for chunk in chunks[:32]}

    class FailFirstBatch:
        """Any call touching the first batch fails; the second batch is healthy."""

        def __init__(self) -> None:
            self.calls = 0
            self._inner = StubEmbeddingGateway(dim=TEST_DIM)

        def embed_batch(self, texts):
            self.calls += 1
            if any(text in dead for text in texts):
                raise GatewayRetryableError("gateway unreachable")
            return self._inner.embed_batch(texts)

    result = run_embed_job(session, config, FailFirstBatch(), sleep=FakeClock())

    assert result.batch_sequence == [1, 2]
    assert result.batches[0].mode == "isolated"
    assert result.batches[0].failed == 32
    assert result.batches[0].embedded == 0
    assert result.batches[1].mode == "batch"
    assert result.batches[1].embedded == 32
    assert result.embedded == 32
    assert result.failed == 32
    assert len(_embedded(session)) == 32


@pytest.mark.parametrize("reason", ["read timeout", "429 too many requests"])
def test_timeout_and_rate_limit_are_retryable(session, config, reason):
    """AC2: both transient classes are retried, neither aborts the batch."""
    make_chunks(session, 1, prefix="transient")

    class ScriptedGateway:
        def __init__(self):
            self.calls = 0

        def embed_batch(self, texts):
            self.calls += 1
            if self.calls == 1:
                raise GatewayRetryableError(reason)
            return [[0.125] * TEST_DIM for _ in texts]

    gateway = ScriptedGateway()
    result = run_embed_job(session, config, gateway, sleep=FakeClock())

    assert gateway.calls == 2
    assert result.embedded == 1
    assert result.failed == 0


def test_fatal_4xx_is_not_retried(session, config):
    """AC2: a rejected request costs exactly one call and marks the slices."""
    make_chunks(session, 3, prefix="rejected")
    gateway = FatalGateway()

    result = run_embed_job(session, config, gateway, sleep=FakeClock())

    assert gateway.call_count == 1, "no retry on a fatal 4xx"
    assert result.failed == 3
    assert result.embedded == 0
    assert all(chunk.embed_status == STATUS_FAILED for chunk in _rows(session))


def test_stub_gateway_is_deterministic_across_runs(session, config):
    """Support for AC4: identical input yields identical vectors across runs."""
    make_chunks(session, 2, prefix="deterministic")
    run_embed_job(session, config, StubEmbeddingGateway(dim=TEST_DIM), sleep=FakeClock())
    # Compare the vectors as actually stored: pgvector keeps them single
    # precision, so read each snapshot back from the database rather than from
    # the in-memory Python floats.
    session.expire_all()
    before = {
        chunk.id: hashlib.sha256(repr(list(chunk.embedding)).encode()).hexdigest()
        for chunk in _rows(session)
    }

    for chunk in _rows(session):
        chunk.embedding = None
        chunk.embed_model_version = None
        chunk.embed_status = None
    session.commit()

    run_embed_job(session, config, StubEmbeddingGateway(dim=TEST_DIM), sleep=FakeClock())
    session.expire_all()
    after = {
        chunk.id: hashlib.sha256(repr(list(chunk.embedding)).encode()).hexdigest()
        for chunk in _rows(session)
    }
    assert before == after
"""AC3: a recompute that is interrupted resumes at the breakpoint and never
processes a slice twice.
"""
from __future__ import annotations

import pytest
from sqlalchemy import select

from app.kb.embed.config import EmbedConfig
from app.kb.embed.gateway_stub import StubEmbeddingGateway
from app.kb.embed.models import PROGRESS_COMPLETED, PROGRESS_RUNNING, EmbedProgress, KbChunk
from app.kb.embed.reembed_command import plan_batches, run_reembed

from conftest import TEST_DIM, TEST_VERSION, FakeClock, make_chunks

NEW_VERSION = "stub-embed-v2"


def new_config(batch_size=32):
    """Config for the version switch under test."""
    return EmbedConfig(
        dim=TEST_DIM,
        model_version=NEW_VERSION,
        batch_size=batch_size,
        backoff_base=1.0,
    )


def _chunks(session):
    return list(session.scalars(select(KbChunk).order_by(KbChunk.doc_id, KbChunk.ordinal)).all())


def _progress(session, run_id):
    # run_id is a unique business key; the surrogate id is the primary key.
    return session.scalars(
        select(EmbedProgress).where(EmbedProgress.run_id == run_id)
    ).first()


@pytest.fixture()
def corpus(session):
    """100 fictional slices: 10 documents of 10 slices, so 4 batches of 32."""
    make_chunks(session, 100, doc_size=10, prefix="doc")
    return session


def test_plan_is_document_aligned_and_stable(session, corpus):
    """The batch plan depends only on the table, not on which rows have vectors."""
    batches = plan_batches(session, 32)
    assert len(batches) == 4
    assert [len(batch.chunks) for batch in batches] == [30, 30, 30, 10]
    assert [batch.index for batch in batches] == [1, 2, 3, 4]
    # A document is never split: each doc that appears in a batch appears whole.
    sizes = {}
    for chunk in _chunks(session):
        sizes[chunk.doc_id] = sizes.get(chunk.doc_id, 0) + 1
    for batch in batches:
        counts = {}
        for chunk in batch.chunks:
            counts[chunk.doc_id] = counts.get(chunk.doc_id, 0) + 1
        for doc_id, count in counts.items():
            assert count == sizes[doc_id], "document %s split across batches" % doc_id


def test_interrupted_run_resumes_from_breakpoint(session, corpus):
    """AC3 core: crash after batch 2, the next run starts at batch 3."""
    config = new_config()
    gateway = StubEmbeddingGateway(dim=TEST_DIM)

    with pytest.raises(KeyboardInterrupt):
        run_reembed(
            session,
            config,
            gateway,
            sleep=FakeClock(),
            crash_after_batch=[2],
        )

    progress = _progress(session, "reembed:" + NEW_VERSION)
    assert progress is not None
    assert progress.last_completed_batch == 2
    assert progress.status == PROGRESS_RUNNING
    assert progress.total_batches == 4
    assert progress.processed_chunks == 60

    done_before = {chunk.id for chunk in _chunks(session) if chunk.embed_model_version == NEW_VERSION}
    assert len(done_before) == 60

    resumed_gateway = StubEmbeddingGateway(dim=TEST_DIM)
    result = run_reembed(session, config, resumed_gateway, sleep=FakeClock())

    assert result.started_at_batch == 3, "resumes at the first unfinished batch"
    assert result.batches_run == [3, 4]
    assert result.processed == 40, "only the remaining slices are embedded"
    assert result.status == PROGRESS_COMPLETED

    texts = [text for call in resumed_gateway.calls for text in call]
    assert len(texts) == 40, "no slice is sent to the gateway twice"
    assert len(set(texts)) == 40

    final = _progress(session, "reembed:" + NEW_VERSION)
    assert final.last_completed_batch == 4
    assert final.status == PROGRESS_COMPLETED
    assert final.processed_chunks == 100


def test_every_slice_ends_on_the_new_version(session, corpus):
    """After the resumed run, 100% of slices carry the new model version."""
    config = new_config()
    try:
        run_reembed(session, config, StubEmbeddingGateway(dim=TEST_DIM), sleep=FakeClock(), crash_after_batch=[1])
    except KeyboardInterrupt:
        pass
    run_reembed(session, config, StubEmbeddingGateway(dim=TEST_DIM), sleep=FakeClock())

    rows = _chunks(session)
    assert len(rows) == 100
    assert all(chunk.embed_model_version == NEW_VERSION for chunk in rows)
    assert all(chunk.embedding is not None for chunk in rows)
    assert all(len(chunk.embedding) == TEST_DIM for chunk in rows)


def test_two_interruptions_still_resume(session, corpus):
    """AC3: repeated crashes keep advancing the breakpoint, never restart."""
    config = new_config()
    with pytest.raises(KeyboardInterrupt):
        run_reembed(session, config, StubEmbeddingGateway(dim=TEST_DIM), sleep=FakeClock(), crash_after_batch=[1])
    with pytest.raises(KeyboardInterrupt):
        run_reembed(session, config, StubEmbeddingGateway(dim=TEST_DIM), sleep=FakeClock(), crash_after_batch=[2])

    progress = _progress(session, "reembed:" + NEW_VERSION)
    assert progress.last_completed_batch == 2

    third = StubEmbeddingGateway(dim=TEST_DIM)
    result = run_reembed(session, config, third, sleep=FakeClock())
    assert result.started_at_batch == 3
    assert result.batches_run == [3, 4]
    assert len([text for call in third.calls for text in call]) == 40


def test_rerun_after_completion_does_nothing(session, corpus):
    """AC3: a completed run is idempotent - zero slices, zero gateway calls."""
    config = new_config()
    run_reembed(session, config, StubEmbeddingGateway(dim=TEST_DIM), sleep=FakeClock())

    idle = StubEmbeddingGateway(dim=TEST_DIM)
    result = run_reembed(session, config, idle, sleep=FakeClock())

    assert result.status == PROGRESS_COMPLETED
    assert result.batches_run == []
    assert result.processed == 0
    assert idle.call_count == 0


def test_reset_restarts_from_the_first_batch(session, corpus):
    """AC3: --reset discards the breakpoint and reprocesses everything."""
    config = new_config()
    run_reembed(session, config, StubEmbeddingGateway(dim=TEST_DIM), sleep=FakeClock())
    assert _progress(session, "reembed:" + NEW_VERSION).status == PROGRESS_COMPLETED

    forced = StubEmbeddingGateway(dim=TEST_DIM)
    result = run_reembed(session, config, forced, sleep=FakeClock(), reset=True)

    assert result.started_at_batch == 1
    assert result.batches_run == [1, 2, 3, 4]
    assert result.processed == 100
    assert forced.call_count == 4
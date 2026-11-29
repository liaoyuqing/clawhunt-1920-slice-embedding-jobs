"""Incremental vectorisation job.

Selects slices whose embedding is empty or whose embed_model_version
disagrees with the configured model, embeds them in batches of
KB_EMBED_BATCH_SIZE (32 by default) through the model gateway, and writes the
vectors together with the version that produced them.

Guarantees the acceptance criteria rely on:

* the dimension guard runs on the whole batch *before* any row is touched, so a
  width mismatch raises and writes nothing (batch-level atomicity);
* a transient gateway failure is retried with exponential backoff
  (KB_EMBED_MAX_ATTEMPTS = 3 attempts, delays 1s then 2s);
* a slice that still fails is marked embed_failed and stays selectable on the
  next run, without blocking the rest of its batch;
* a fatal 4xx is not retried at all.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable, Sequence

from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from .config import (
    BACKOFF_BASE_ENV,
    EmbedConfig,
)
from .db import create_all, make_engine, make_session_factory
from .errors import (
    DimensionMismatchError,
    EmbedConfigError,
    GatewayError,
    GatewayFatalError,
)
from .gateway import EmbeddingGateway, HttpEmbeddingGateway
from .models import STATUS_FAILED, STATUS_OK, KbChunk

EXIT_OK = 0
EXIT_CONFIG = 2
EXIT_DIMENSION = 3

GATEWAY_MODE_ENV = "KB_EMBED_GATEWAY"
STUB_DIM_ENV = "KB_EMBED_STUB_DIM"


class _CountingGateway:
    """Transparent proxy that counts calls, whatever the adapter does."""

    def __init__(self, inner: EmbeddingGateway) -> None:
        self._inner = inner
        self.calls = 0
        self.texts_seen: list[str] = []

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls += 1
        self.texts_seen.extend(texts)
        return self._inner.embed_batch(texts)


@dataclass
class BatchOutcome:
    """What happened to one batch."""

    batch_index: int
    size: int
    embedded: int = 0
    failed: int = 0
    calls: int = 0
    delays: list[float] = field(default_factory=list)
    mode: str = "batch"


@dataclass
class EmbedJobResult:
    """Aggregate result of one job run, suitable for logging or assertions."""

    selected: int
    batch_size: int
    batches: list[BatchOutcome] = field(default_factory=list)
    embedded: int = 0
    failed: int = 0
    calls: int = 0
    delays: list[float] = field(default_factory=list)

    @property
    def batch_sequence(self) -> list[int]:
        return [batch.batch_index for batch in self.batches]


def pending_clause(config: EmbedConfig):
    """SQL predicate selecting every slice still needing a vector.

    A slice qualifies when it has no vector, no recorded version, a version
    that differs from the configured one, or a previous embed_failed mark.
    """
    return or_(
        KbChunk.embedding.is_(None),
        KbChunk.embed_model_version.is_(None),
        KbChunk.embed_model_version != config.model_version,
        KbChunk.embed_status == STATUS_FAILED,
    )


def select_pending(session: Session, config: EmbedConfig, limit: int | None = None) -> list[KbChunk]:
    """Return the slices this run must embed, in a stable order."""
    stmt = (
        select(KbChunk)
        .where(pending_clause(config))
        .order_by(KbChunk.doc_id, KbChunk.ordinal)
    )
    if limit is not None:
        stmt = stmt.limit(limit)
    return list(session.scalars(stmt))


def validate_dimensions(
    vectors: Sequence[Sequence[float]], expected: int, chunk_ids: Sequence[str] | None = None
) -> None:
    """Raise DimensionMismatchError on the first vector whose width is wrong.

    Called for the entire batch before anything is written, so a single bad
    vector means zero rows change.
    """
    for index, vector in enumerate(vectors):
        width = len(vector) if vector is not None else 0
        if width != expected:
            chunk_id = chunk_ids[index] if chunk_ids is not None and index < len(chunk_ids) else None
            raise DimensionMismatchError(expected, width, chunk_id)


def _call_with_retry(
    gateway: _CountingGateway,
    texts: Sequence[str],
    config: EmbedConfig,
    sleep: Callable[[float], None],
    delays: list[float],
) -> list[list[float]]:
    """Call the gateway up to max_attempts times with exponential backoff.

    Retryable failures are retried; GatewayFatalError propagates at once so
    the caller can mark the batch failed without spending more calls.
    """
    attempt = 0
    last_error: Exception | None = None
    while attempt < config.max_attempts:
        attempt += 1
        try:
            return gateway.embed_batch(texts)
        except GatewayFatalError:
            raise
        except GatewayError as exc:
            last_error = exc
            if attempt >= config.max_attempts:
                break
            delay = config.backoff_delay(attempt)
            delays.append(delay)
            sleep(delay)
    assert last_error is not None
    raise last_error


def _write_vectors(
    session: Session, chunks: Sequence[KbChunk], vectors: Sequence[Sequence[float]], config: EmbedConfig
) -> None:
    now = datetime.now(timezone.utc)
    for chunk, vector in zip(chunks, vectors):
        chunk.embedding = [float(component) for component in vector]
        chunk.embed_model_version = config.model_version
        chunk.embed_status = STATUS_OK
        chunk.embed_failed_at = None
        chunk.embed_attempts = 0
        chunk.updated_at = now
    session.flush()


def _mark_failed(session: Session, chunks: Sequence[KbChunk]) -> None:
    """Flag slices for the next run without touching their vector or version."""
    now = datetime.now(timezone.utc)
    for chunk in chunks:
        chunk.embed_status = STATUS_FAILED
        chunk.embed_failed_at = now
        chunk.embed_attempts = (chunk.embed_attempts or 0) + 1
        chunk.updated_at = now
    session.flush()


def _process_batch(
    session: Session,
    config: EmbedConfig,
    gateway: _CountingGateway,
    chunks: Sequence[KbChunk],
    sleep: Callable[[float], None],
    batch_index: int,
) -> BatchOutcome:
    """Embed one batch; write atomically or mark failures."""
    outcome = BatchOutcome(batch_index=batch_index, size=len(chunks))
    texts = [chunk.content for chunk in chunks]
    ids = [chunk.id for chunk in chunks]
    calls_before = gateway.calls

    try:
        vectors = _call_with_retry(gateway, texts, config, sleep, outcome.delays)
    except GatewayFatalError:
        # A rejected request will not become valid by retrying, and a per-slice
        # retry would multiply the same rejection across the batch.
        _mark_failed(session, chunks)
        session.commit()
        outcome.failed = len(chunks)
        outcome.calls = gateway.calls - calls_before
        outcome.mode = "fatal"
        return outcome
    except GatewayError:
        if len(chunks) == 1:
            # A single-slice batch has nothing healthy to protect; retrying it
            # again would only multiply the same failure.
            _mark_failed(session, chunks)
            session.commit()
            outcome.failed = 1
            outcome.calls = gateway.calls - calls_before
            outcome.mode = "single"
            return outcome
        # Transient failure survived every attempt: retry slice by slice so one
        # poisoned input cannot hold back the healthy rows in this batch.
        outcome.mode = "per-slice"
        for chunk in chunks:
            try:
                slice_vectors = _call_with_retry(gateway, [chunk.content], config, sleep, outcome.delays)
            except GatewayError:
                _mark_failed(session, [chunk])
                outcome.failed += 1
                continue
            validate_dimensions(slice_vectors, config.dim, [chunk.id])
            _write_vectors(session, [chunk], slice_vectors, config)
            outcome.embedded += 1
        outcome.calls = gateway.calls - calls_before
        session.commit()
        return outcome

    validate_dimensions(vectors, config.dim, ids)
    _write_vectors(session, chunks, vectors, config)
    session.commit()
    outcome.embedded = len(chunks)
    outcome.calls = gateway.calls - calls_before
    return outcome


def run_embed_job(
    session: Session,
    config: EmbedConfig,
    gateway: EmbeddingGateway,
    *,
    sleep: Callable[[float], None] = time.sleep,
    limit: int | None = None,
) -> EmbedJobResult:
    """Run one incremental pass over every slice that needs a vector."""
    pending = select_pending(session, config, limit=limit)
    counted = _CountingGateway(gateway)
    result = EmbedJobResult(selected=len(pending), batch_size=config.batch_size)

    for batch_index, start in enumerate(range(0, len(pending), config.batch_size), start=1):
        chunk_batch = pending[start: start + config.batch_size]
        outcome = _process_batch(session, config, counted, chunk_batch, sleep, batch_index)
        result.batches.append(outcome)
        result.embedded += outcome.embedded
        result.failed += outcome.failed
        result.delays.extend(outcome.delays)

    result.calls = counted.calls
    session.commit()
    return result


def build_gateway(config: EmbedConfig, env: dict[str, str]) -> EmbeddingGateway:
    """Pick the gateway adapter from KB_EMBED_GATEWAY (http by default)."""
    mode = (env.get(GATEWAY_MODE_ENV) or "http").strip().lower()
    if mode == "stub":
        from .gateway_stub import StubEmbeddingGateway  # noqa: PLC0415 - optional path

        raw_dim = (env.get(STUB_DIM_ENV) or "").strip()
        stub_dim = int(raw_dim) if raw_dim else config.dim
        return StubEmbeddingGateway(dim=stub_dim)
    if mode != "http":
        raise EmbedConfigError("%s must be 'http' or 'stub', got %r" % (GATEWAY_MODE_ENV, mode))
    if not config.gateway_url:
        raise EmbedConfigError("KB_EMBED_GATEWAY_URL is required when the gateway mode is http")
    return HttpEmbeddingGateway(config.gateway_url, config.model_version, config.gateway_token)


def seed_demo(session: Session, count: int) -> None:
    """Insert deterministic fictional slices so the CLI can be demoed offline."""
    for ordinal in range(count):
        session.add(
            KbChunk(
                doc_id="00000000-0000-4000-8000-000000000001",
                ordinal=ordinal,
                content="fictional policy slice %04d" % ordinal,
            )
        )
    session.commit()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m app.kb.embed.embed_job",
        description="Embed knowledge-base slices that have no vector or a stale model version.",
    )
    parser.add_argument("--dsn", default=None, help="SQLAlchemy DSN; defaults to KB_DATABASE_URL")
    parser.add_argument("--limit", type=int, default=None, help="stop after N slices")
    parser.add_argument("--backoff-base", type=float, default=None, help="override KB_EMBED_BACKOFF_BASE")
    parser.add_argument("--seed-demo", type=int, default=0, help="insert N fictional slices first")
    parser.add_argument("--create-tables", action="store_true", help="create tables before running")
    args = parser.parse_args(argv)

    env = dict(os.environ)
    if args.backoff_base is not None:
        env[BACKOFF_BASE_ENV] = str(args.backoff_base)

    try:
        config = EmbedConfig.from_env(env)
    except EmbedConfigError as exc:
        print("config error: %s" % exc, file=sys.stderr)
        return EXIT_CONFIG

    try:
        engine = make_engine(args.dsn)
    except RuntimeError as exc:
        print("config error: %s" % exc, file=sys.stderr)
        return EXIT_CONFIG

    if args.create_tables:
        create_all(engine)
    session_factory = make_session_factory(engine)

    try:
        gateway = build_gateway(config, env)
    except EmbedConfigError as exc:
        print("config error: %s" % exc, file=sys.stderr)
        return EXIT_CONFIG

    with session_factory() as session:
        if args.seed_demo:
            seed_demo(session, args.seed_demo)
        try:
            result = run_embed_job(session, config, gateway, limit=args.limit)
        except DimensionMismatchError as exc:
            session.rollback()
            print("aborted: %s" % exc, file=sys.stderr)
            return EXIT_DIMENSION

    print(
        "selected=%d batches=%d embedded=%d failed=%d gateway_calls=%d"
        % (result.selected, len(result.batches), result.embedded, result.failed, result.calls)
    )
    print("model_version=%s dim=%d batch_size=%d" % (config.model_version, config.dim, config.batch_size))
    return EXIT_OK


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(main())
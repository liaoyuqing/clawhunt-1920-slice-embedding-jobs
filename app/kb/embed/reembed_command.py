"""Resumable full recompute after an embedding model switch.

When KB_EMBED_MODEL_VERSION changes, every slice must be re-embedded so the
index holds one comparable model. The corpus is far too large for one pass, so
this command batches *by document* and records progress in
``kb_embed_progress`` after each committed batch.

Resume semantics: the batch plan is derived from the full chunk table ordered
by (doc_id, ordinal) and grouped by document, so it does not depend on which
slices already have vectors. ``last_completed_batch`` therefore identifies the
exact same documents on every run: a resumed run starts at
``last_completed_batch + 1`` and never re-sends a slice that already succeeded.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable, Sequence

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from .config import EmbedConfig
from .db import create_all, make_engine, make_session_factory
from .embed_job import _CountingGateway, _process_batch, build_gateway
from .errors import DimensionMismatchError, EmbedConfigError, GatewayError
from .gateway import EmbeddingGateway
from .models import PROGRESS_COMPLETED, PROGRESS_RUNNING, EmbedProgress, KbChunk

EXIT_OK = 0
EXIT_CONFIG = 2
EXIT_DIMENSION = 3


@dataclass
class ReembedBatch:
    """One document-aligned batch of the recompute plan."""

    index: int
    doc_ids: list[str]
    chunks: list[KbChunk]


@dataclass
class ReembedResult:
    """Outcome of one reembed invocation (or of the resumable series)."""

    run_id: str
    total_batches: int
    started_at_batch: int
    batches_run: list[int] = field(default_factory=list)
    processed: int = 0
    failed: int = 0
    status: str = PROGRESS_RUNNING
    interrupted_at: int | None = None
    gateway_calls: int = 0


def plan_batches(session: Session, batch_size: int) -> list[ReembedBatch]:
    """Group every slice into document-aligned batches of at most batch_size.

    Slices are ordered by (doc_id, ordinal) and a document is never split, so
    the batch boundaries are a pure function of the table content.
    """
    stmt = select(KbChunk).order_by(KbChunk.doc_id, KbChunk.ordinal)
    chunks = list(session.scalars(stmt))

    grouped: list[list[KbChunk]] = []
    for chunk in chunks:
        if grouped and grouped[-1][0].doc_id == chunk.doc_id:
            grouped[-1].append(chunk)
        else:
            grouped.append([chunk])

    batches: list[ReembedBatch] = []
    current: list[KbChunk] = []
    index = 0
    for doc_chunks in grouped:
        if current and len(current) + len(doc_chunks) > batch_size:
            index += 1
            batches.append(
                ReembedBatch(index=index, doc_ids=[current[0].doc_id], chunks=list(current))
            )
            current = []
        # A single document wider than batch_size stays whole in its own batch.
        current.extend(doc_chunks)
    if current:
        index += 1
        batches.append(ReembedBatch(index=index, doc_ids=[current[0].doc_id], chunks=list(current)))
    return batches


def get_or_create_progress(
    session: Session, run_id: str, config: EmbedConfig, total_batches: int, reset: bool = False
) -> EmbedProgress:
    """Load the progress row for this run, creating or resetting it as asked."""
    progress = session.scalars(
        select(EmbedProgress).where(EmbedProgress.run_id == run_id)
    ).first()
    if progress is not None and reset:
        session.delete(progress)
        session.commit()
        progress = None
    if progress is None:
        progress = EmbedProgress(
            run_id=run_id,
            model_version=config.model_version,
            previous_version=None,
            last_completed_batch=0,
            total_batches=total_batches,
            batch_size=config.batch_size,
            processed_chunks=0,
            failed_chunks=0,
            status=PROGRESS_RUNNING,
        )
        session.add(progress)
        session.commit()
    else:
        # The corpus may have grown since the last run; the plan is rebuilt
        # every time, so refresh the totals without touching the breakpoint.
        progress.total_batches = total_batches
        progress.batch_size = config.batch_size
        session.commit()
    return progress


def run_reembed(
    session: Session,
    config: EmbedConfig,
    gateway: EmbeddingGateway,
    *,
    run_id: str | None = None,
    reset: bool = False,
    sleep: Callable[[float], None] = time.sleep,
    crash_after_batch: Sequence[int] | None = None,
) -> ReembedResult:
    """Run or resume the full recompute.

    crash_after_batch is a test-only crash plan: after the batch with that
    index is committed, a KeyboardInterrupt is raised to simulate a process
    killed mid-run. Each planned index fires once.
    """
    run_id = run_id or ("reembed:%s" % config.model_version)
    batches = plan_batches(session, config.batch_size)
    total_batches = len(batches)
    progress = get_or_create_progress(session, run_id, config, total_batches, reset=reset)

    crash_plan = list(crash_after_batch or [])
    result = ReembedResult(
        run_id=run_id,
        total_batches=total_batches,
        started_at_batch=progress.next_batch(),
    )

    if progress.status == PROGRESS_COMPLETED and not reset:
        result.status = PROGRESS_COMPLETED
        result.started_at_batch = total_batches + 1
        return result

    counted = _CountingGateway(gateway)
    calls_before = 0

    for batch in batches:
        if batch.index < progress.next_batch():
            continue  # already committed by an earlier, interrupted run
        outcome = _process_batch(
            session, config, counted, batch.chunks, sleep, batch.index
        )
        result.batches_run.append(batch.index)
        result.processed += outcome.embedded
        result.failed += outcome.failed

        progress.last_completed_batch = batch.index
        progress.processed_chunks += outcome.embedded
        progress.failed_chunks += outcome.failed
        progress.status = PROGRESS_RUNNING
        progress.updated_at = datetime.now(timezone.utc)
        session.commit()

        if crash_plan and batch.index in crash_plan:
            crash_plan.remove(batch.index)
            result.interrupted_at = batch.index
            result.status = PROGRESS_RUNNING
            result.gateway_calls = counted.calls - calls_before
            raise KeyboardInterrupt(
                "simulated crash after batch %d; progress persisted" % batch.index
            )

    progress.status = PROGRESS_COMPLETED
    progress.updated_at = datetime.now(timezone.utc)
    session.commit()
    result.status = PROGRESS_COMPLETED
    result.gateway_calls = counted.calls - calls_before
    return result


def clear_progress(session: Session, run_id: str) -> None:
    """Drop the breakpoint for a run (used by --reset internals and tests)."""
    session.execute(delete(EmbedProgress).where(EmbedProgress.run_id == run_id))
    session.commit()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m app.kb.embed.reembed_command",
        description=(
            "Re-embed every slice for the configured model version. Safe to interrupt: "
            "the next invocation resumes at the first unfinished batch."
        ),
    )
    parser.add_argument("--dsn", default=None, help="SQLAlchemy DSN; defaults to KB_DATABASE_URL")
    parser.add_argument("--run-id", default=None, help="progress key; default reembed:<model_version>")
    parser.add_argument("--reset", action="store_true", help="discard the breakpoint and start again")
    parser.add_argument("--backoff-base", type=float, default=None, help="override KB_EMBED_BACKOFF_BASE")
    parser.add_argument("--create-tables", action="store_true", help="create tables before running")
    parser.add_argument("--report", action="store_true", help="print the progress row and exit")
    args = parser.parse_args(argv)

    env = dict(os.environ)
    if args.backoff_base is not None:
        env["KB_EMBED_BACKOFF_BASE"] = str(args.backoff_base)

    try:
        config = EmbedConfig.from_env(env)
        engine = make_engine(args.dsn)
        gateway = build_gateway(config, env)
    except (EmbedConfigError, RuntimeError) as exc:
        print("config error: %s" % exc, file=sys.stderr)
        return EXIT_CONFIG

    if args.create_tables:
        create_all(engine)
    session_factory = make_session_factory(engine)
    run_id = args.run_id or ("reembed:%s" % config.model_version)

    with session_factory() as session:
        if args.report:
            row = session.scalars(
                select(EmbedProgress).where(EmbedProgress.run_id == run_id)
            ).first()
            if row is None:
                print("no progress row for %s" % run_id)
            else:
                print(
                    "run=%s version=%s batch=%d/%d processed=%d failed=%d status=%s"
                    % (
                        row.run_id,
                        row.model_version,
                        row.last_completed_batch,
                        row.total_batches,
                        row.processed_chunks,
                        row.failed_chunks,
                        row.status,
                    )
                )
            return EXIT_OK

        try:
            result = run_reembed(session, config, gateway, run_id=run_id, reset=args.reset)
        except DimensionMismatchError as exc:
            session.rollback()
            print("aborted: %s" % exc, file=sys.stderr)
            return EXIT_DIMENSION
        except KeyboardInterrupt:
            print("interrupted; progress saved, re-run to resume")
            return 130
        except GatewayError as exc:
            print("gateway error: %s" % exc, file=sys.stderr)
            return 1

    print(
        "run=%s batches=%d..%d total=%d processed=%d failed=%d status=%s"
        % (
            result.run_id,
            result.started_at_batch,
            result.batches_run[-1] if result.batches_run else result.started_at_batch,
            result.total_batches,
            result.processed,
            result.failed,
            result.status,
        )
    )
    return EXIT_OK


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(main())
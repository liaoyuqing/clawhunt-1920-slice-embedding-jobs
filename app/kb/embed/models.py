"""ORM models for slices and the recompute progress table.

`EmbeddingVector` is a portable column type: on PostgreSQL it maps to a real
``vector`` column (pgvector) so the ANN index is usable and the database itself
enforces the width; everywhere else it falls back to JSON. The dimension guard
in the job runs on both paths, so a wrong width is rejected either way, but on
production PostgreSQL the column rejects it too.

Both business tables carry the platform unified audit fields: ``id`` (UUID),
``org_id``, ``site_id``, ``created_at``, ``created_by``, ``updated_at`` and
``deleted_at`` (soft delete).
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone

from sqlalchemy import (
    DateTime,
    Index,
    Integer,
    JSON,
    String,
    Text,
    UniqueConstraint,
    Uuid,
    func,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from sqlalchemy.types import TypeDecorator


class Base(DeclarativeBase):
    """Declarative base for every table in this feature."""


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class EmbeddingVector(TypeDecorator):
    """Vector column: pgvector on PostgreSQL, JSON list of floats elsewhere."""

    impl = JSON
    cache_ok = True

    def load_dialect_impl(self, dialect):
        if dialect.name == "postgresql":
            try:
                from pgvector.sqlalchemy import Vector  # noqa: PLC0415
            except ImportError:  # pragma: no cover - optional dependency
                return dialect.type_descriptor(JSON())
            return dialect.type_descriptor(Vector())
        return dialect.type_descriptor(JSON())

    def process_bind_param(self, value, dialect):
        if value is None:
            return None
        return [float(component) for component in value]

    def process_result_value(self, value, dialect):
        if value is None:
            return None
        return [float(component) for component in value]


class AuditMixin:
    """Unified business fields every platform table carries.

    ``id`` is a UUID primary key; ``org_id`` / ``site_id`` scope the row;
    ``created_at``, ``created_by`` and ``updated_at`` record provenance;
    ``deleted_at`` is the soft-delete marker (NULL means live).
    """

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    org_id: Mapped[str] = mapped_column(String(36), nullable=False, default="00000000-0000-4000-8000-000000000000")
    site_id: Mapped[str] = mapped_column(String(36), nullable=False, default="00000000-0000-4000-8000-000000000000")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow, server_default=func.now()
    )
    created_by: Mapped[str] = mapped_column(String(64), nullable=False, default="system")
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow, onupdate=_utcnow, server_default=func.now()
    )
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


# Slice lifecycle markers. `pending` is implicit (embedding IS NULL), the other
# two are materialised so operators can query them without scanning vectors.
STATUS_OK = "embedded"
STATUS_FAILED = "embed_failed"


class KbChunk(AuditMixin, Base):
    """One document slice plus its vector and the version that produced it."""

    __tablename__ = "kb_chunk"

    doc_id: Mapped[str] = mapped_column(String(36), nullable=False)
    ordinal: Mapped[int] = mapped_column(Integer, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    embedding: Mapped[list[float] | None] = mapped_column(EmbeddingVector, nullable=True)
    embed_model_version: Mapped[str | None] = mapped_column(String(64), nullable=True)
    embed_status: Mapped[str | None] = mapped_column(String(16), nullable=True)
    embed_failed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    embed_attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=0)

    __table_args__ = (
        UniqueConstraint("doc_id", "ordinal", name="uq_kb_chunk_doc_ordinal"),
        Index("ix_kb_chunk_pending", "embed_status", "embed_model_version"),
    )

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        width = len(self.embedding) if self.embedding else 0
        return f"<KbChunk {self.id} ordinal={self.ordinal} vec={width} v={self.embed_model_version}>"


PROGRESS_RUNNING = "running"
PROGRESS_COMPLETED = "completed"


class EmbedProgress(AuditMixin, Base):
    """Breakpoint record for one resumable full recompute run.

    ``last_completed_batch`` is the highest 1-based batch ordinal whose slices
    are all committed. A resumed run starts at ``last_completed_batch + 1``, so
    no slice is embedded twice and none is skipped. ``run_id`` stays the stable
    business key ("reembed:<version>"); the surrogate ``id`` comes from the
    shared audit mixin.
    """

    __tablename__ = "kb_embed_progress"

    run_id: Mapped[str] = mapped_column(String(64), nullable=False)
    model_version: Mapped[str] = mapped_column(String(64), nullable=False)
    previous_version: Mapped[str | None] = mapped_column(String(64), nullable=True)
    last_completed_batch: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    total_batches: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    batch_size: Mapped[int] = mapped_column(Integer, nullable=False, default=32)
    processed_chunks: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    failed_chunks: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    status: Mapped[str] = mapped_column(String(16), nullable=False, default=PROGRESS_RUNNING)
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow, server_default=func.now()
    )

    __table_args__ = (UniqueConstraint("run_id", name="uq_embed_progress_run"),)

    def next_batch(self) -> int:
        """First batch ordinal still to be processed (1-based)."""
        return self.last_completed_batch + 1

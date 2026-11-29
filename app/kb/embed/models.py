"""ORM models for slices and the recompute progress table.

`EmbeddingVector` is a portable column type: on PostgreSQL it maps to a real
``vector`` column (pgvector) so the ANN index is usable, everywhere else it
falls back to JSON. The ORM code and the tests are identical on both paths, so
the dimension guard exercised by the suite is the same code that runs against
pgvector in staging.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone

from sqlalchemy import DateTime, ForeignKey, Index, Integer, JSON, String, Text, UniqueConstraint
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


# Slice lifecycle markers. `pending` is implicit (embedding IS NULL), the other
# two are materialised so operators can query them without scanning vectors.
STATUS_OK = "embedded"
STATUS_FAILED = "embed_failed"


class KbChunk(Base):
    """One document slice plus its vector and the version that produced it."""

    __tablename__ = "kb_chunk"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    doc_id: Mapped[str] = mapped_column(String(36), nullable=False)
    ordinal: Mapped[int] = mapped_column(Integer, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    embedding: Mapped[list[float] | None] = mapped_column(EmbeddingVector, nullable=True)
    embed_model_version: Mapped[str | None] = mapped_column(String(64), nullable=True)
    embed_status: Mapped[str | None] = mapped_column(String(16), nullable=True)
    embed_failed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    embed_attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow, onupdate=_utcnow
    )

    __table_args__ = (
        UniqueConstraint("doc_id", "ordinal", name="uq_kb_chunk_doc_ordinal"),
        Index("ix_kb_chunk_pending", "embed_status", "embed_model_version"),
    )

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        width = len(self.embedding) if self.embedding else 0
        return f"<KbChunk {self.id} ordinal={self.ordinal} vec={width} v={self.embed_model_version}>"


PROGRESS_RUNNING = "running"
PROGRESS_COMPLETED = "completed"


class EmbedProgress(Base):
    """Breakpoint record for one resumable full recompute run.

    `last_completed_batch` is the highest 1-based batch ordinal whose slices are
all committed. A resumed run starts at `last_completed_batch + 1`, so no slice
is embedded twice and none is skipped.
"""

    __tablename__ = "kb_embed_progress"

    run_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    model_version: Mapped[str] = mapped_column(String(64), nullable=False)
    previous_version: Mapped[str | None] = mapped_column(String(64), nullable=True)
    last_completed_batch: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    total_batches: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    batch_size: Mapped[int] = mapped_column(Integer, nullable=False, default=32)
    processed_chunks: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    failed_chunks: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    status: Mapped[str] = mapped_column(String(16), nullable=False, default=PROGRESS_RUNNING)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow, onupdate=_utcnow
    )

    __table_args__ = (UniqueConstraint("run_id", "model_version", name="uq_embed_progress_run"),)

    def next_batch(self) -> int:
        """First batch ordinal still to be processed (1-based)."""
        return self.last_completed_batch + 1
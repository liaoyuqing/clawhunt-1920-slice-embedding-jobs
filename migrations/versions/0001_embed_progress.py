"""Create kb_chunk and kb_embed_progress with the unified business fields.

Revision ID: 0001_embed_progress
Revises:
Create Date: 2026-11-20

Both tables carry the platform unified business fields: id (UUID), org_id,
site_id, created_at, created_by, updated_at and deleted_at (soft delete).
The chunk vector column is a real pgvector ``vector(1024)`` column, so the
database itself rejects a vector of any other width.
"""
from __future__ import annotations

import os

import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import Vector

revision = "0001_embed_progress"
down_revision = None
branch_labels = None
depends_on = None

# The vector width is deployment configuration, not a hard-coded constant:
# production runs the default 1024, the PostgreSQL test schema mirrors KB_EMBED_DIM.
EMBED_DIM = int(os.environ.get("KB_EMBED_DIM", "1024"))


def _audit_columns() -> list[sa.Column]:
    """The unified business fields shared by every table."""
    return [
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("org_id", sa.String(36), nullable=False, server_default="00000000-0000-4000-8000-000000000000"),
        sa.Column("site_id", sa.String(36), nullable=False, server_default="00000000-0000-4000-8000-000000000000"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")),
        sa.Column("created_by", sa.String(64), nullable=False, server_default="system"),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")),
        sa.Column("deleted_at", sa.DateTime(timezone=True), nullable=True),
    ]


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    op.create_table(
        "kb_chunk",
        *_audit_columns(),
        sa.Column("doc_id", sa.String(36), nullable=False),
        sa.Column("ordinal", sa.Integer(), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("embedding", Vector(EMBED_DIM), nullable=True),
        sa.Column("embed_model_version", sa.String(64), nullable=True),
        sa.Column("embed_status", sa.String(16), nullable=True),
        sa.Column("embed_failed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("embed_attempts", sa.Integer(), nullable=False, server_default="0"),
        sa.UniqueConstraint("doc_id", "ordinal", name="uq_kb_chunk_doc_ordinal"),
    )
    op.create_index("ix_kb_chunk_pending", "kb_chunk", ["embed_status", "embed_model_version"])

    op.create_table(
        "kb_embed_progress",
        *_audit_columns(),
        sa.Column("run_id", sa.String(64), nullable=False),
        sa.Column("model_version", sa.String(64), nullable=False),
        sa.Column("previous_version", sa.String(64), nullable=True),
        sa.Column("last_completed_batch", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("total_batches", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("batch_size", sa.Integer(), nullable=False, server_default="32"),
        sa.Column("processed_chunks", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("failed_chunks", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("status", sa.String(16), nullable=False, server_default="running"),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")),
        sa.UniqueConstraint("run_id", name="uq_embed_progress_run"),
    )


def downgrade() -> None:
    op.drop_table("kb_embed_progress")
    op.drop_index("ix_kb_chunk_pending", table_name="kb_chunk")
    op.drop_table("kb_chunk")

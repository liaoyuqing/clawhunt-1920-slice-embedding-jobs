"""Add the embedding progress table and chunk embedding columns.

Revision ID: 0001_embed_progress
Revises:
Create Date: 2026-11-20
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import Vector

revision = "0001_embed_progress"
down_revision = None
branch_labels = None
depends_on = None

EMBED_DIM = 1024


def upgrade() -> None:
    op.create_table(
        "kb_chunk",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("doc_id", sa.String(36), nullable=False),
        sa.Column("ordinal", sa.Integer(), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("embedding", Vector(EMBED_DIM), nullable=True),
        sa.Column("embed_model_version", sa.String(64), nullable=True),
        sa.Column("embed_status", sa.String(16), nullable=True),
        sa.Column("embed_failed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("embed_attempts", sa.Integer(), nullable=False, server_default="0"),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.UniqueConstraint("doc_id", "ordinal", name="uq_kb_chunk_doc_ordinal"),
    )
    op.create_index("ix_kb_chunk_pending", "kb_chunk", ["embed_status", "embed_model_version"])

    op.create_table(
        "kb_embed_progress",
        sa.Column("run_id", sa.String(64), primary_key=True),
        sa.Column("model_version", sa.String(64), nullable=False),
        sa.Column("previous_version", sa.String(64), nullable=True),
        sa.Column("last_completed_batch", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("total_batches", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("batch_size", sa.Integer(), nullable=False, server_default="32"),
        sa.Column("processed_chunks", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("failed_chunks", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("status", sa.String(16), nullable=False, server_default="running"),
        sa.Column(
            "started_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.UniqueConstraint("run_id", "model_version", name="uq_embed_progress_run"),
    )


def downgrade() -> None:
    op.drop_table("kb_embed_progress")
    op.drop_index("ix_kb_chunk_pending", table_name="kb_chunk")
    op.drop_table("kb_chunk")
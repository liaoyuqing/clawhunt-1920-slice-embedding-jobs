"""Runtime configuration for the slice embedding pipeline.

Every value comes from an environment variable; nothing is hard-coded and no
secret is written to disk. `EmbedConfig.from_env` fails loudly, naming the
missing variable, before a single slice is read.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Mapping

from .errors import EmbedConfigError

DIM_ENV = "KB_EMBED_DIM"
MODEL_VERSION_ENV = "KB_EMBED_MODEL_VERSION"
BATCH_SIZE_ENV = "KB_EMBED_BATCH_SIZE"
MAX_ATTEMPTS_ENV = "KB_EMBED_MAX_ATTEMPTS"
BACKOFF_BASE_ENV = "KB_EMBED_BACKOFF_BASE"
GATEWAY_URL_ENV = "KB_EMBED_GATEWAY_URL"
GATEWAY_TOKEN_ENV = "KB_EMBED_GATEWAY_TOKEN"

DEFAULT_BATCH_SIZE = 32
DEFAULT_MAX_ATTEMPTS = 3
DEFAULT_BACKOFF_BASE = 1.0


@dataclass(frozen=True)
class EmbedConfig:
    """Immutable snapshot of one run's settings."""

    dim: int
    model_version: str
    batch_size: int = DEFAULT_BATCH_SIZE
    max_attempts: int = DEFAULT_MAX_ATTEMPTS
    backoff_base: float = DEFAULT_BACKOFF_BASE
    gateway_url: str = ""
    gateway_token: str = ""

    def __post_init__(self) -> None:
        if self.dim <= 0:
            raise EmbedConfigError(f"{DIM_ENV} must be a positive integer, got {self.dim}")
        if not self.model_version:
            raise EmbedConfigError(f"{MODEL_VERSION_ENV} must not be empty")
        if self.batch_size <= 0:
            raise EmbedConfigError(f"{BATCH_SIZE_ENV} must be a positive integer, got {self.batch_size}")
        if self.max_attempts <= 0:
            raise EmbedConfigError(f"{MAX_ATTEMPTS_ENV} must be a positive integer, got {self.max_attempts}")
        if self.backoff_base < 0:
            raise EmbedConfigError(f"{BACKOFF_BASE_ENV} must be >= 0, got {self.backoff_base}")

    def backoff_delay(self, attempt: int) -> float:
        """Delay before retry number `attempt` (1-based): base * 2 ** (attempt - 1)."""
        if attempt < 1:
            raise ValueError("attempt is 1-based")
        return self.backoff_base * (2 ** (attempt - 1))

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "EmbedConfig":
        """Build a config from the process environment (or an explicit mapping)."""
        source = os.environ if env is None else env

        raw_dim = (source.get(DIM_ENV) or "").strip()
        if not raw_dim:
            raise EmbedConfigError(
                f"{DIM_ENV} is not set; export the embedding width (for example 1024) before running"
            )
        raw_version = (source.get(MODEL_VERSION_ENV) or "").strip()
        if not raw_version:
            raise EmbedConfigError(
                f"{MODEL_VERSION_ENV} is not set; export the active embedding model version"
            )

        try:
            dim = int(raw_dim)
        except ValueError as exc:
            raise EmbedConfigError(f"{DIM_ENV} must be an integer, got {raw_dim!r}") from exc

        def optional_int(name: str, default: int) -> int:
            raw = (source.get(name) or "").strip()
            if not raw:
                return default
            try:
                return int(raw)
            except ValueError as exc:
                raise EmbedConfigError(f"{name} must be an integer, got {raw!r}") from exc

        def optional_float(name: str, default: float) -> float:
            raw = (source.get(name) or "").strip()
            if not raw:
                return default
            try:
                return float(raw)
            except ValueError as exc:
                raise EmbedConfigError(f"{name} must be a number, got {raw!r}") from exc

        return cls(
            dim=dim,
            model_version=raw_version,
            batch_size=optional_int(BATCH_SIZE_ENV, DEFAULT_BATCH_SIZE),
            max_attempts=optional_int(MAX_ATTEMPTS_ENV, DEFAULT_MAX_ATTEMPTS),
            backoff_base=optional_float(BACKOFF_BASE_ENV, DEFAULT_BACKOFF_BASE),
            gateway_url=(source.get(GATEWAY_URL_ENV) or "").strip(),
            gateway_token=(source.get(GATEWAY_TOKEN_ENV) or "").strip(),
        )
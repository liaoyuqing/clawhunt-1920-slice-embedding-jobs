"""Domain errors for the embedding pipeline."""
from __future__ import annotations


class EmbedError(Exception):
    """Base class for every error raised by this package."""


class EmbedConfigError(EmbedError):
    """Configuration is missing or malformed. Raised before any slice is touched."""


class DimensionMismatchError(EmbedConfigError):
    """The gateway returned vectors whose width differs from KB_EMBED_DIM."""

    def __init__(self, expected: int, actual: int, chunk_id: str | None = None) -> None:
        self.expected = expected
        self.actual = actual
        self.chunk_id = chunk_id
        where = f" for slice {chunk_id}" if chunk_id else ""
        super().__init__(
            "embedding dimension mismatch%s: KB_EMBED_DIM expects %d, gateway returned %d; "
            "nothing was written" % (where, expected, actual)
        )


class GatewayError(EmbedError):
    """Base class for model gateway failures."""


class GatewayRetryableError(GatewayError):
    """Transient failure (timeout, 429, 5xx). The job retries with exponential backoff."""


class GatewayFatalError(GatewayError):
    """Permanent failure (4xx other than 429). The job does not retry."""
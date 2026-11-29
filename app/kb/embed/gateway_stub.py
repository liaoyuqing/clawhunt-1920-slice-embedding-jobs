"""Deterministic embedding gateway stub used by tests and offline demos.

The real S5-GW endpoint is not part of this ticket, so the adapter contract is
satisfied here instead: the same input text always produces the same vector, no
socket is opened, and failures can be scripted (transient timeouts, fatal 4xx,
wrong width) to exercise the retry and dimension guards.

The vector is derived from SHA-256 of the text, so it is stable across
processes and machines; two runs over the same corpus produce byte-identical
output, which is what the reproducibility check asserts.
"""
from __future__ import annotations

import hashlib
from typing import Sequence

from .errors import DimensionMismatchError, GatewayFatalError, GatewayRetryableError


def deterministic_vector(text: str, dim: int, salt: str = "") -> list[float]:
    """Expand SHA-256(text+salt) into dim floats in [-1, 1].

    Deterministic by construction: the digest feeds a counter-based expansion,
    so the caller gets dim reproducible components without a RNG.
    """
    if dim <= 0:
        raise ValueError("dim must be positive")
    seed = hashlib.sha256((salt + "\x1f" + text).encode("utf-8")).digest()
    out: list[float] = []
    counter = 0
    while len(out) < dim:
        block = hashlib.sha256(seed + counter.to_bytes(4, "big")).digest()
        for offset in range(0, len(block), 4):
            if len(out) >= dim:
                break
            window = block[offset: offset + 4]
            # Map the unsigned 32-bit window onto (-1, 1).
            out.append((int.from_bytes(window, "big") / 0xFFFFFFFF) * 2.0 - 1.0)
        counter += 1
    return out


class StubEmbeddingGateway:
    """In-process gateway stand-in with a scriptable failure plan.

    Parameters
    ----------
    dim:
        Width of the vectors returned. Set it to a value different from
        KB_EMBED_DIM to simulate a model that disagrees with the config.
    failures:
        Sequence of exception classes raised on successive calls, consumed one
        per call. Anything beyond the end of the list succeeds.
    raise_first:
        Convenience for "fail twice then succeed": pass 2 and a retryable
        error, and the first two calls raise while the third returns vectors.
    """

    def __init__(
        self,
        dim: int,
        salt: str = "stub-v1",
        failures: Sequence[type[Exception]] | None = None,
        raise_first: int = 0,
        failure_error: type[Exception] = GatewayRetryableError,
    ) -> None:
        self.dim = dim
        self.salt = salt
        self.calls: list[list[str]] = []
        self.failures: list[type[Exception]] = list(failures or [])
        if raise_first:
            self.failures.extend([failure_error] * raise_first)

    @property
    def call_count(self) -> int:
        return len(self.calls)

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        if self.failures:
            error = self.failures.pop(0)
            raise error("stub gateway injected failure")
        return [deterministic_vector(text, self.dim, self.salt) for text in texts]


class WrongWidthGateway:
    """Gateway that returns vectors of the wrong width (model/config drift)."""

    def __init__(self, dim: int) -> None:
        self.dim = dim
        self.calls: list[list[str]] = []

    @property
    def call_count(self) -> int:
        return len(self.calls)

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [[0.0] * self.dim for _ in texts]


class AlwaysFailingGateway:
    """Gateway that never succeeds; used to prove the failure marker is set."""

    def __init__(self, error: type[Exception] = GatewayRetryableError) -> None:
        self.error = error
        self.calls: list[list[str]] = []

    @property
    def call_count(self) -> int:
        return len(self.calls)

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        raise self.error("stub gateway always fails")


class FatalGateway:
    """Gateway that rejects the request outright (400-style)."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    @property
    def call_count(self) -> int:
        return len(self.calls)

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        raise GatewayFatalError("stub gateway rejected the request with 400")

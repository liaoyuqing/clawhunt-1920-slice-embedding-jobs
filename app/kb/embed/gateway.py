"""The only place in the codebase allowed to talk to an embedding model.

Every model call goes through the S5-GW gateway over plain HTTP (batch in,
vectors out). No vendor SDK is imported anywhere; see
``tools/check_no_vendor_sdk.py`` for the CI gate that enforces this.

`HttpEmbeddingGateway` is the real adapter: it speaks the gateway contract
described in README (``POST {base}/v1/embeddings`` with
``{"model": ..., "input": [...]}``) and classifies failures into retryable vs
fatal. `gateway_stub.StubEmbeddingGateway` replaces it in tests.
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Protocol, Sequence, runtime_checkable

from .errors import GatewayFatalError, GatewayRetryableError

RETRYABLE_STATUS = frozenset({408, 425, 429, 500, 502, 503, 504})


@runtime_checkable
class EmbeddingGateway(Protocol):
    """Contract every gateway adapter must satisfy."""

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        """Return one vector per input text, in input order.

        Raise ``GatewayRetryableError`` for transient failures and
        ``GatewayFatalError`` for permanent ones.
        """
        ...


class HttpEmbeddingGateway:
    """Adapter for the S5-GW embedding endpoint (standard library only)."""

    def __init__(self, base_url: str, model_version: str, token: str = "", timeout: float = 30.0) -> None:
        if not base_url:
            raise ValueError("base_url is required")
        self._url = base_url.rstrip("/") + "/v1/embeddings"
        self._model_version = model_version
        self._token = token
        self._timeout = timeout

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        payload = json.dumps({"model": self._model_version, "input": list(texts)}).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        request = urllib.request.Request(self._url, data=payload, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=self._timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code in RETRYABLE_STATUS:
                raise GatewayRetryableError(f"gateway returned {exc.code}") from exc
            raise GatewayFatalError(f"gateway rejected the request with {exc.code}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise GatewayRetryableError(f"gateway unreachable: {exc}") from exc
        except json.JSONDecodeError as exc:
            raise GatewayRetryableError("gateway returned a non-JSON body") from exc

        rows = body.get("data")
        if not isinstance(rows, list) or len(rows) != len(texts):
            raise GatewayFatalError(
                f"gateway returned {len(rows) if isinstance(rows, list) else 0} vectors "
                f"for {len(texts)} inputs"
            )
        vectors = []
        for row in sorted(rows, key=lambda item: item.get("index", 0)):
            embedding = row.get("embedding")
            if not isinstance(embedding, list):
                raise GatewayFatalError("gateway row has no embedding list")
            vectors.append([float(component) for component in embedding])
        return vectors
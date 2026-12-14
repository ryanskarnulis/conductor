"""Embeddings client for the shared workspace service (``../embeddings``, #147).

EmbeddingGemma 2 behind a llama.cpp server on 8600, speaking the OpenAI
``/v1/embeddings`` shape: one POST, a list of strings in, a list of vectors
out (768-dim, L2-normalised, so a dot product is the cosine). The server adds
no prompt prefix; the model wants an asymmetric pair, so the client builds
them: :func:`query_text` for what is searched for, :func:`document_text` for
a turn. Plain httpx, no SDK. Same as PCC's ``app/ai/embeddings.py``.

The service is optional: any failure (refused, off, a non-200, a body that
doesn't parse) is one :class:`EmbeddingsUnavailable`, which memory turns into
word overlap alone (:mod:`app.services.turn_vectors`). **Slow is not a failure**
(#295): the service shares the CPU with the model, so a call during a turn
waits as long as the service needs; only a short connect limit says
"unreachable".
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import httpx

# Every call, a turn's or the backfill's: no read limit (the fleet's no-time-limits
# rule, 2026-12-04; the CPU is shared with the model, so a call can be slow and
# still answer), and a short connect limit so "unreachable" is known at once.
EMBED_TIMEOUT = httpx.Timeout(None, connect=0.5)
# Texts per request in the backfill.
BATCH_SIZE = 16
# Statuses that say the service is not there (off, loading, behind a dead proxy).
UNREACHABLE_STATUSES = frozenset({502, 503, 504})


def query_text(query: str) -> str:
    """Words to search for, as EmbeddingGemma's retrieval query."""
    return f"task: search result | query: {' '.join(query.split())}"


def document_text(text: str) -> str:
    """A turn as EmbeddingGemma's retrieval document (it has no title)."""
    return f"title: none | text: {' '.join(text.split())}"


class EmbeddingsUnavailable(Exception):
    """No usable vectors: the service is down or answered nonsense.

    ``unreachable`` says it isn't there at all (refused, no route, dropped, off
    or loading), as opposed to an answer that was no use: only the first leaves
    the service alone for a while (:data:`app.services.turn_vectors.RETRY_S`).
    """

    def __init__(self, reason: str, *, unreachable: bool = False) -> None:
        super().__init__(reason)
        self.unreachable = unreachable


@dataclass(frozen=True)
class Embedded:
    """Vectors in input order, and the model the server says made them."""

    model: str
    vectors: list[list[float]]


class Embeds(Protocol):
    """What memory needs of an embedder (tests inject a fake)."""

    def embed(self, texts: Sequence[str], *, timeout: httpx.Timeout) -> Embedded: ...


class Embedder:
    """``POST {base_url}/embeddings`` for a batch of texts."""

    def __init__(self, base_url: str, client: httpx.Client | None = None) -> None:
        self._url = base_url.rstrip("/") + "/embeddings"
        self._client = client if client is not None else httpx.Client()

    def embed(self, texts: Sequence[str], *, timeout: httpx.Timeout) -> Embedded:
        if not texts:
            raise EmbeddingsUnavailable("nothing to embed")
        try:
            response = self._client.post(self._url, json={"input": list(texts)}, timeout=timeout)
            if response.status_code in UNREACHABLE_STATUSES:
                raise EmbeddingsUnavailable(f"HTTP {response.status_code}", unreachable=True)
            response.raise_for_status()
            body = response.json()
            data = sorted(body["data"], key=lambda item: item["index"])
            vectors = [[float(x) for x in item["embedding"]] for item in data]
            model = str(body["model"])
        except EmbeddingsUnavailable:
            raise
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
            # A connection that won't open or drops mid-call is the service
            # being gone; a read timeout can't happen (none is set).
            gone = isinstance(exc, httpx.TransportError)
            raise EmbeddingsUnavailable(f"{type(exc).__name__}: {exc}", unreachable=gone) from exc
        if len(vectors) != len(texts) or any(not vector for vector in vectors):
            raise EmbeddingsUnavailable(f"asked for {len(texts)} vectors, got {len(vectors)}")
        return Embedded(model=model, vectors=vectors)

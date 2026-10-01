"""Embedding providers behind one tiny protocol.

`HashingEmbedder` is deterministic and needs no network or model weights: it feature-hashes
word unigrams and bigrams into a fixed-size L2-normalised vector. It is not state of the art,
but it is honest about what it is, runs in tests and CI, and makes the *rest* of the pipeline
(chunking, stores, hybrid fusion, evals) exercisable offline. Swap in `HTTPEmbedder` for a
real model in production.
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol

_TOKEN = re.compile(r"[\wÀ-ÿ]+", re.UNICODE)


class Embedder(Protocol):
    dim: int

    def embed(self, texts: list[str]) -> list[list[float]]: ...


def _tokens(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN.findall(text)]


class HashingEmbedder:
    """Feature-hashing bag-of-words + bigrams, L2-normalised. Deterministic, offline."""

    def __init__(self, dim: int = 512) -> None:
        if dim < 16:
            raise ValueError("dim too small")
        self.dim = dim

    def _bucket(self, feature: str) -> tuple[int, float]:
        h = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(h[:4], "big") % self.dim
        sign = 1.0 if h[4] & 1 else -1.0  # signed hashing reduces collision bias
        return idx, sign

    def embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        toks = _tokens(text)
        feats = toks + [f"{a} {b}" for a, b in zip(toks, toks[1:], strict=False)]
        for f in feats:
            i, s = self._bucket(f)
            vec[i] += s
        norm = math.sqrt(sum(v * v for v in vec))
        return [v / norm for v in vec] if norm else vec

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_one(t) for t in texts]


class HTTPEmbedder:
    """Client for any OpenAI-compatible `/v1/embeddings` endpoint (OpenAI, Voyage proxy, etc.).

    The API key is passed in, never read from a global, so tests can construct this class
    without touching the environment. Requires `httpx` (installed with the `dev` extra).
    """

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        dim: int,
        timeout_s: float = 30.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._api_key = api_key
        self.model = model
        self.dim = dim
        self.timeout_s = timeout_s

    def embed(self, texts: list[str]) -> list[list[float]]:
        import httpx  # local import keeps the core package dependency-light

        resp = httpx.post(
            f"{self.base_url}/embeddings",
            headers={"Authorization": f"Bearer {self._api_key}"},
            json={"model": self.model, "input": texts},
            timeout=self.timeout_s,
        )
        resp.raise_for_status()
        data = sorted(resp.json()["data"], key=lambda d: d["index"])
        vectors = [d["embedding"] for d in data]
        if any(len(v) != self.dim for v in vectors):
            raise ValueError("embedding dimension mismatch with configured dim")
        return vectors


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0

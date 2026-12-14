"""Embedding providers behind one tiny protocol.

`HashingEmbedder` is deterministic and needs no network or model weights: it feature-hashes
word unigrams and bigrams into a fixed-size L2-normalised vector. It is not state of the art,
but it is honest about what it is, runs in tests and CI, and makes the *rest* of the pipeline
(chunking, stores, hybrid fusion, evals) exercisable offline. Swap in `HTTPEmbedder` for a
real model in production, or `BedrockEmbedder` for Amazon Titan Text Embeddings V2 on AWS.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Any, Protocol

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


class BedrockEmbedder:
    """Amazon Titan Text Embeddings V2 on Bedrock (`bedrock-runtime` InvokeModel).

    Credentials are never read here: boto3 resolves them from the standard AWS chain (env,
    profile, Lambda execution role). Titan V2 returns L2-normalised vectors of 256, 512 or
    1024 dimensions, so the configured `dim` must be one of those. The client is injectable,
    which keeps the test suite offline.
    """

    MODEL_ID = "amazon.titan-embed-text-v2:0"
    SUPPORTED_DIMS = (256, 512, 1024)

    def __init__(
        self,
        *,
        dim: int = 512,
        model_id: str = MODEL_ID,
        region: str | None = None,
        profile: str | None = None,
        client: Any = None,
        max_chars: int = 8000,
    ) -> None:
        if dim not in self.SUPPORTED_DIMS:
            raise ValueError(f"Titan V2 supports dim in {self.SUPPORTED_DIMS}, got {dim}")
        self.dim = dim
        self.model_id = model_id
        # Bound the request size: chunks are short, but a pathological input must not turn
        # into an oversized (and billed) request.
        self.max_chars = max_chars
        self._client = (
            client if client is not None else bedrock_client("bedrock-runtime", region, profile)
        )

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:  # Titan V2 embeds one input per request
            body = json.dumps(
                {"inputText": text[: self.max_chars], "dimensions": self.dim, "normalize": True}
            )
            resp = self._client.invoke_model(
                modelId=self.model_id,
                body=body,
                contentType="application/json",
                accept="application/json",
            )
            vector = json.loads(resp["body"].read())["embedding"]
            if len(vector) != self.dim:
                raise ValueError("embedding dimension mismatch with configured dim")
            vectors.append([float(v) for v in vector])
        return vectors


def bedrock_client(service: str, region: str | None, profile: str | None) -> Any:
    """boto3 client for `service`; boto3 ships with the `bedrock` extra."""
    try:
        import boto3
    except ImportError as exc:
        raise RuntimeError('AWS features need boto3: pip install -e ".[bedrock]"') from exc
    session = boto3.Session(profile_name=profile, region_name=region)
    return session.client(service)


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0

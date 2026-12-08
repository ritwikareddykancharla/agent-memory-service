"""Embedding interface and the credential-free default.

`HashingEmbedder` is a feature-hashing bag-of-words vectoriser. It is NOT a learned
embedding model: two texts are similar only when they share words (or character
trigrams). It exists so the service runs with no credentials and no model download.
`TitanEmbedder` implements the same interface against Amazon Bedrock.
"""

from __future__ import annotations

import json
import os
import zlib
from typing import Protocol

import numpy as np

from .textnorm import tokens

_STOP = frozenset(
    "a an the is are was were be been am do does did what which who whom where when how to of in on at "
    "for and or it its this that these those with as by from me remind tell please can could would you "
    "your about currently now again s so just".split()
)


class Embedder(Protocol):
    name: str
    dim: int

    def embed(self, text: str) -> np.ndarray:
        """Return an L2-normalised float32 vector of length `dim`."""
        ...


class HashingEmbedder:
    """Signed feature hashing over unigrams, bigrams and character trigrams."""

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim
        self.name = f"hashing-bow-{dim}"

    def _features(self, text: str) -> list[tuple[str, float]]:
        toks = [t for t in tokens(text) if t not in _STOP]
        feats: list[tuple[str, float]] = [(t, 1.0) for t in toks]
        feats += [(a + "_" + b, 0.5) for a, b in zip(toks, toks[1:], strict=False)]
        for t in toks:
            if len(t) >= 5:
                padded = f"^{t}$"
                feats += [("#" + padded[i : i + 3], 0.15) for i in range(len(padded) - 2)]
        return feats

    def embed(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for feat, weight in self._features(text):
            h = zlib.crc32(feat.encode())
            sign = 1.0 if (h >> 31) & 1 else -1.0
            vec[h % self.dim] += sign * weight
        n = float(np.linalg.norm(vec))
        if n > 0:
            vec /= n
        return vec


class TitanEmbedder:
    """Amazon Titan Text Embeddings V2 through Bedrock. Needs AWS credentials."""

    def __init__(self, dim: int = 256, model_id: str | None = None, region: str | None = None) -> None:
        import boto3

        self.dim = dim
        self.model_id = model_id or os.getenv("BEDROCK_EMBED_MODEL_ID", "amazon.titan-embed-text-v2:0")
        self.name = self.model_id
        self._client = boto3.client("bedrock-runtime", region_name=region or os.getenv("AWS_REGION", "us-west-2"))

    def embed(self, text: str) -> np.ndarray:
        body = json.dumps({"inputText": text or " ", "dimensions": self.dim, "normalize": True})
        resp = self._client.invoke_model(modelId=self.model_id, body=body)
        return np.asarray(json.loads(resp["body"].read())["embedding"], dtype=np.float32)


def make_embedder(kind: str, dim: int) -> Embedder:
    if kind == "titan":
        return TitanEmbedder(dim)
    return HashingEmbedder(dim)


def to_blob(vec: np.ndarray) -> bytes:
    return np.asarray(vec, dtype=np.float32).tobytes()


def from_blob(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32)

"""Baseline 2: naive vector search over every turn.

Each turn is embedded with the same embedder the service uses and kept forever. Retrieval is
cosine top-k. There is no temporal handling (an old statement and the statement that replaced
it are equally valid hits), no entity resolution and no fact extraction.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..embedding import Embedder


class NaiveVectorMemory:
    name = "naive_vector"

    def __init__(self, embedder: Embedder) -> None:
        self.embedder = embedder
        self._rows: dict[tuple[str, str], list[dict[str, Any]]] = {}
        self._vecs: dict[tuple[str, str], list[np.ndarray]] = {}
        self._matrix: dict[tuple[str, str], np.ndarray] = {}

    def write(self, tenant_id: str, user_id: str, role: str, text: str, ts: float) -> None:
        key = (tenant_id, user_id)
        self._rows.setdefault(key, []).append({"role": role, "text": text, "ts": ts})
        self._vecs.setdefault(key, []).append(self.embedder.embed(text))
        self._matrix.pop(key, None)

    def search(self, tenant_id: str, user_id: str, query: str, k: int = 5) -> list[dict[str, Any]]:
        key = (tenant_id, user_id)
        rows = self._rows.get(key)
        if not rows:
            return []
        m = self._matrix.get(key)
        if m is None:
            m = self._matrix[key] = np.stack(self._vecs[key])
        scores = m @ self.embedder.embed(query)
        top = np.argsort(-scores, kind="stable")[:k]
        return [{"text": rows[i]["text"], "ts": rows[i]["ts"], "role": rows[i]["role"], "score": float(scores[i])} for i in top]

    def storage_bytes(self, tenant_id: str | None = None, user_id: str | None = None) -> int:
        total = 0
        for (tid, uid), rows in self._rows.items():
            if (tenant_id is None or tid == tenant_id) and (user_id is None or uid == user_id):
                total += sum(len(r["text"].encode()) for r in rows) + sum(v.nbytes for v in self._vecs[(tid, uid)])
        return total

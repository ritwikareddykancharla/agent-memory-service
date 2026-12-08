"""Retrieval: blend of relevance, recency and importance over the semantic and episodic stores.

score = w_rel * relevance + w_rec * recency + w_imp * importance
  relevance  = (1 - b) * max(0, cosine(query, item)) + b * entity_match        (b = entity_match_share)
  recency    = 0.5 ** (age / recency_half_life)        age measured to `now`, or to `as_of`
  importance = stored value in [0, 1]
Contested items (a claim that conflicts with the current value, and its source turn) have their
score multiplied by `contested_penalty`.

Default view is "what is true now": superseded and retracted fact versions and episodes whose
facts were all superseded are left out. `include_history` adds them back; `as_of` returns the
version that was valid at that time.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .config import DAY, Settings
from .db import Conn
from .embedding import Embedder, from_blob
from .entities import EntityResolver


@dataclass
class SearchRequest:
    user_id: str
    query: str
    k: int = 5
    now: float = 0.0
    session_id: str | None = None
    as_of: float | None = None
    include_history: bool = False
    stores: tuple[str, ...] = ("semantic", "episodic")
    weights: dict[str, float] = field(default_factory=dict)


def search(conn: Conn, settings: Settings, embedder: Embedder, tenant_id: str, q: SearchRequest) -> dict[str, Any]:
    ref = q.as_of if q.as_of is not None else q.now
    w_rel = q.weights.get("relevance", settings.weight_relevance)
    w_rec = q.weights.get("recency", settings.weight_recency)
    w_imp = q.weights.get("importance", settings.weight_importance)
    share = settings.entity_match_share
    half = settings.recency_half_life_days * DAY
    qvec = embedder.embed(q.query)
    resolver = EntityResolver(conn, tenant_id, q.user_id)
    links = resolver.link_query(q.query)
    linked = {link["entity_id"] for link in links}

    cands: list[dict[str, Any]] = []
    vecs: list[np.ndarray] = []

    if "semantic" in q.stores:
        if q.as_of is not None:
            where, params = (
                "status IN ('current','superseded') AND valid_from <= ? AND (valid_to IS NULL OR valid_to > ?)",
                [q.as_of, q.as_of],
            )
        elif q.include_history:
            where, params = "status IN ('current','contested','superseded','retracted')", []
        else:
            where, params = "status IN ('current','contested')", []
        open_c: dict[str, list[str]] = {}
        for c in conn.all(
            "SELECT id, existing_fact_id, incoming_fact_id FROM contradictions WHERE tenant_id=? AND user_id=? AND status='open'",
            (tenant_id, q.user_id),
        ):
            open_c.setdefault(c["existing_fact_id"], []).append(c["id"])
            if c["incoming_fact_id"]:
                open_c.setdefault(c["incoming_fact_id"], []).append(c["id"])
        for r in conn.all(
            "SELECT id, entity_id, attribute, value, status, valid_from, valid_to, superseded_by, source_episode_id, "
            "confirmations, last_confirmed_ts, importance, embedding, origin FROM facts "
            f"WHERE tenant_id=? AND user_id=? AND {where}",
            [tenant_id, q.user_id, *params],
        ):
            name = resolver.canonical(r["entity_id"])
            cands.append(
                {
                    "store": "semantic", "id": r["id"], "text": f"{name}'s {r['attribute']}: {r['value']}",
                    "entity_id": r["entity_id"], "entity": name, "attribute": r["attribute"], "value": r["value"],
                    "status": r["status"], "valid_from": r["valid_from"], "valid_to": r["valid_to"],
                    "superseded_by": r["superseded_by"], "source_episode_id": r["source_episode_id"],
                    "confirmations": r["confirmations"], "origin": r["origin"],
                    "open_contradictions": open_c.get(r["id"], []),
                    "ts": r["valid_from"] if q.as_of is not None else r["last_confirmed_ts"],
                    "_imp": r["importance"], "_hit": 1.0 if r["entity_id"] in linked else 0.0,
                }  # fmt: skip
            )
            vecs.append(from_blob(r["embedding"]))

    def finish(c: dict[str, Any], cs: float) -> dict[str, Any]:
        hit, imp = c.pop("_hit"), c.pop("_imp")
        rel = (1.0 - share) * cs + share * hit
        age = max(0.0, ref - c["ts"])
        rec = 0.5 ** (age / half)
        # a claim that conflicts with the current value, and the turn it came from, are demoted
        penalty = settings.contested_penalty if c["status"] == "contested" else 1.0
        c["score"] = round(penalty * (w_rel * rel + w_rec * rec + w_imp * imp), 6)
        c["breakdown"] = {
            "relevance": round(rel, 4), "cosine": round(cs, 4), "entity_match": hit,
            "recency": round(rec, 4), "importance": round(imp, 4), "age_days": round(age / DAY, 2),
            "weighted": {"relevance": round(w_rel * rel, 4), "recency": round(w_rec * rec, 4), "importance": round(w_imp * imp, 4)},
            "contested_penalty": penalty,
        }  # fmt: skip
        return c

    if cands:
        cos = np.clip(np.stack(vecs) @ qvec, 0.0, 1.0)
        cands = [finish(c, float(cs)) for c, cs in zip(cands, cos, strict=True)]
    n_scored = len(cands)

    if "episodic" in q.stores:
        states = ["active", "contested"] + (["stale"] if q.include_history or q.as_of is not None else [])
        marks = ",".join("?" * len(states))
        sql = f"SELECT id, ts, importance, state, entity_ids, embedding FROM episodes WHERE tenant_id=? AND user_id=? AND state IN ({marks})"
        params2: list[Any] = [tenant_id, q.user_id, *states]
        if q.as_of is not None:
            sql += " AND ts <= ?"
            params2.append(q.as_of)
        light = conn.all(sql, params2)
        if light:
            n_scored += len(light)
            # score every episode with array operations; build result objects only for the best few
            m = np.frombuffer(b"".join(bytes(r["embedding"]) for r in light), dtype=np.float32).reshape(len(light), -1)
            cos_e = np.clip(m @ qvec, 0.0, 1.0)
            ts_e = np.fromiter((r["ts"] for r in light), dtype=np.float64, count=len(light))
            imp_e = np.fromiter((r["importance"] for r in light), dtype=np.float64, count=len(light))
            if linked:
                hit_e = np.fromiter((1.0 if r["entity_ids"] and not linked.isdisjoint(r["entity_ids"].split(",")) else 0.0 for r in light), dtype=np.float64, count=len(light))
            else:
                hit_e = np.zeros(len(light))
            pen_e = np.fromiter((settings.contested_penalty if r["state"] == "contested" else 1.0 for r in light), dtype=np.float64, count=len(light))
            rough = pen_e * (w_rel * ((1.0 - share) * cos_e + share * hit_e) + w_rec * 0.5 ** (np.maximum(0.0, ref - ts_e) / half) + w_imp * imp_e)
            keep = min(len(light), 2 * q.k)  # enough to survive de-duplication against at most k facts
            top = np.argpartition(-rough, keep - 1)[:keep] if keep < len(light) else np.arange(len(light))
            ids = [light[int(i)]["id"] for i in top]
            pos = {light[int(i)]["id"]: int(i) for i in top}
            marks = ",".join("?" * len(ids))
            for r in conn.all(
                f"SELECT id, session_id, turn_index, role, kind, text, ts, importance, state, entity_ids FROM episodes WHERE tenant_id=? AND id IN ({marks})",
                [tenant_id, *ids],
            ):
                i = pos[r["id"]]
                c = {
                    "store": "episodic", "id": r["id"], "text": r["text"], "session_id": r["session_id"],
                    "turn_index": r["turn_index"], "role": r["role"], "kind": r["kind"], "status": r["state"],
                    "ts": r["ts"], "_imp": r["importance"], "_hit": float(hit_e[i]),
                }  # fmt: skip
                cands.append(finish(c, float(cos_e[i])))

    results: list[dict[str, Any]] = []
    cands.sort(key=lambda c: (-c["score"], c["id"]))
    fact_sources: set[str] = set()
    for c in cands:
        if len(results) >= q.k:
            break
        # an episode adds nothing when the fact extracted from it is already in the result
        if c["store"] == "episodic" and c["id"] in fact_sources:
            continue
        if c["store"] == "semantic":
            fact_sources.add(c["source_episode_id"])
        results.append(c)

    if settings.track_access and q.as_of is None:
        ep_ids = [r["id"] for r in results if r["store"] == "episodic"]
        if ep_ids:
            marks = ",".join("?" * len(ep_ids))
            conn.execute(
                f"UPDATE episodes SET access_count = access_count + 1, last_access_ts = ? WHERE tenant_id=? AND id IN ({marks})",
                [q.now, tenant_id, *ep_ids],
            )

    out: dict[str, Any] = {
        "query": q.query, "linked_entities": links, "embedder": embedder.name,
        "weights": {"relevance": w_rel, "recency": w_rec, "importance": w_imp, "entity_match_share": share},
        "as_of": q.as_of, "candidates_scored": n_scored, "results": results,
    }  # fmt: skip
    if q.session_id:
        out["working_window"] = window(conn, tenant_id, q.user_id, q.session_id)
    return out


def window(conn: Conn, tenant_id: str, user_id: str, session_id: str) -> list[dict[str, Any]]:
    return [
        dict(r)
        for r in conn.all(
            "SELECT turn_index, role, text, ts, episode_id FROM working_memory "
            "WHERE tenant_id=? AND user_id=? AND session_id=? ORDER BY turn_index",
            (tenant_id, user_id, session_id),
        )
    ]

"""Write path for one conversation turn.

Model and embedding work happens before the transaction opens, so a slow model call never
holds the database write lock. Everything that changes stored state then happens in one
transaction together with the idempotency record: after a crash a turn is either fully
present (episode, window row, entities, facts, contradictions, usage counter, idempotency
record) or entirely absent, and a retry with the same key is answered from the record.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from typing import Any

from . import faults
from .config import Settings
from .db import Conn, hid, lock_scope
from .embedding import Embedder, to_blob
from .entities import EntityResolver
from .extraction import ExtractedFact, extract_facts
from .facts import PreparedFact, adjust_usage, apply_fact
from .forgetting import enforce_budget
from .llm import LLMClient
from .textnorm import display_entity


@dataclass
class TurnWrite:
    user_id: str
    session_id: str
    role: str
    text: str
    ts: float
    turn_index: int | None = None
    importance: float | None = None
    speaker_name: str | None = None


def prepare_fact(embedder: Embedder, f: ExtractedFact) -> PreparedFact:
    subject = "my" if f.entity.lower() == "self" else display_entity(f.entity)
    return PreparedFact(
        mention=f.entity, attribute=f.attribute, value=f.value, cue=f.cue, cardinality=f.cardinality,
        embedding=to_blob(embedder.embed(f"{subject} {f.attribute} {f.value}")),
    )  # fmt: skip


def apply_prepared(
    conn: Conn, settings: Settings, resolver: EntityResolver, tenant_id: str, user_id: str, pf: PreparedFact,
    ts: float, episode_id: str, origin: str,
) -> dict[str, Any] | None:  # fmt: skip
    res = resolver.resolve("self" if pf.mention.lower() == "self" else pf.mention, ts)
    if res is None:
        return None
    op = apply_fact(conn, settings, tenant_id, user_id, res.entity_id, pf, ts, episode_id, origin)
    op.update(entity=res.canonical, mention=pf.mention, resolution=res.method, entity_created=res.created)
    return op


def write_turn(
    conn: Conn, settings: Settings, embedder: Embedder, llm: LLMClient, tenant_id: str, w: TurnWrite, idem_key: str
) -> dict[str, Any]:
    def replay() -> dict[str, Any] | None:
        if conn.unsafe:
            return None
        row = conn.one("SELECT response FROM write_log WHERE tenant_id=? AND idem_key=?", (tenant_id, idem_key))
        if row is None:
            return None
        return {**json.loads(row["response"]), "deduplicated": True}

    if (prior := replay()) is not None:
        return prior

    # ---- outside the transaction: model call and embeddings
    extracted, status, resp = extract_facts(llm, w.text, w.role)
    prepared = [prepare_fact(embedder, f) for f in extracted]
    ep_vec = to_blob(embedder.embed(w.text))
    ep_bytes = len(w.text.encode()) + len(ep_vec)
    # unsafe comparison mode behaves like a store with no idempotency: a fresh id per attempt
    episode_id = "ep_" + uuid.uuid4().hex[:20] if conn.unsafe else hid("ep", tenant_id, idem_key)

    with conn.write_txn():
        lock_scope(conn, f"{tenant_id}|{w.user_id}")
        if (prior := replay()) is not None:  # a concurrent request with the same key won the race
            return prior
        turn_index = w.turn_index
        if turn_index is None:
            row = conn.one(
                "SELECT COALESCE(MAX(turn_index), -1) + 1 AS n FROM episodes WHERE tenant_id=? AND user_id=? AND session_id=?",
                (tenant_id, w.user_id, w.session_id),
            )
            turn_index = int(row["n"])
        importance = w.importance if w.importance is not None else (0.2 if w.role != "user" else 0.6 if prepared else 0.3)
        conn.execute(
            "INSERT INTO episodes (id, tenant_id, user_id, session_id, turn_index, role, kind, text, ts, importance, "
            "embedding, state, extraction, bytes) VALUES (?,?,?,?,?,?,'turn',?,?,?,?,'active',?,?)",
            (episode_id, tenant_id, w.user_id, w.session_id, turn_index, w.role, w.text, w.ts, importance, ep_vec, status, ep_bytes),
        )
        adjust_usage(conn, tenant_id, ep_bytes)
        faults.hit("after_episode_insert")

        # short-term store: bounded window per session
        conn.execute(
            "INSERT INTO working_memory (tenant_id, user_id, session_id, turn_index, role, text, ts, episode_id) "
            "VALUES (?,?,?,?,?,?,?,?) ON CONFLICT (tenant_id, user_id, session_id, turn_index) DO UPDATE SET "
            "role=excluded.role, text=excluded.text, ts=excluded.ts, episode_id=excluded.episode_id",
            (tenant_id, w.user_id, w.session_id, turn_index, w.role, w.text, w.ts, episode_id),
        )
        conn.execute(
            "DELETE FROM working_memory WHERE tenant_id=? AND user_id=? AND session_id=? AND turn_index NOT IN "
            "(SELECT turn_index FROM working_memory WHERE tenant_id=? AND user_id=? AND session_id=? "
            "ORDER BY turn_index DESC LIMIT ?)",
            (tenant_id, w.user_id, w.session_id, tenant_id, w.user_id, w.session_id, settings.window_turns),
        )
        faults.hit("after_window")

        resolver = EntityResolver(conn, tenant_id, w.user_id)
        if w.speaker_name:
            resolver.self_entity(w.ts, w.speaker_name)
        ops: list[dict[str, Any]] = []
        for pf in prepared:
            op = apply_prepared(conn, settings, resolver, tenant_id, w.user_id, pf, w.ts, episode_id, "extraction")
            if op:
                ops.append(op)
        faults.hit("after_facts")
        if ops:
            state = "contested" if any(o["op"].startswith("contradiction") for o in ops) else "active"
            conn.execute(
                "UPDATE episodes SET entity_ids=?, state=? WHERE tenant_id=? AND id=?",
                (",".join(sorted({o["entity_id"] for o in ops})), state, tenant_id, episode_id),
            )

        evicted = enforce_budget(conn, settings, tenant_id, w.ts)
        used = conn.one("SELECT used_bytes FROM tenants WHERE tenant_id=?", (tenant_id,))["used_bytes"]
        response = {
            "episode_id": episode_id, "session_id": w.session_id, "turn_index": turn_index,
            "extraction": status, "model": resp.model if resp else None,
            "model_simulated": resp.simulated if resp else None,
            "ops": ops, "evicted": evicted, "used_bytes": used, "deduplicated": False,
        }  # fmt: skip
        if not conn.unsafe:
            conn.execute(
                "INSERT INTO write_log (tenant_id, idem_key, user_id, response, created_ts) VALUES (?,?,?,?,?)",
                (tenant_id, idem_key, w.user_id, json.dumps(response), w.ts),
            )
        faults.hit("before_commit")
    faults.hit("after_commit")
    return response

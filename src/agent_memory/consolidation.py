"""Consolidation: turn old sessions into one summary episode plus semantic facts.

For each session of a user that ended more than `consolidate_after_days` ago (never the most
recent session): the model summarises the session and re-extracts its facts with the whole
session as context; those facts go through the same resolution and versioning logic as the
write path (facts already known are no-ops, so the pass is idempotent and also recovers
facts the turn-level extractor missed); then the raw turn episodes are reduced to tombstones
that point at the summary.
"""

from __future__ import annotations

import json
import uuid
from typing import Any

from .config import DAY, Settings
from .db import Conn, hid
from .embedding import Embedder, to_blob
from .entities import EntityResolver
from .extraction import summarise_session
from .facts import adjust_usage
from .llm import LLMClient
from .write_path import apply_prepared, prepare_fact


def consolidate(
    conn: Conn, settings: Settings, embedder: Embedder, llm: LLMClient, tenant_id: str, now: float,
    user_id: str | None = None,
) -> dict[str, Any]:  # fmt: skip
    cutoff = now - settings.consolidate_after_days * DAY
    sql = (
        "SELECT user_id, session_id, MAX(ts) AS last_ts FROM episodes WHERE tenant_id=? AND kind='turn' "
        "AND state IN ('active','stale','contested')"
    )
    params: list[Any] = [tenant_id]
    if user_id:
        sql += " AND user_id=?"
        params.append(user_id)
    sql += " GROUP BY user_id, session_id"
    sessions = conn.all(sql, params)
    latest: dict[str, float] = {}
    for r in conn.all("SELECT user_id, MAX(ts) AS t FROM episodes WHERE tenant_id=? AND kind='turn' GROUP BY user_id", (tenant_id,)):
        latest[r["user_id"]] = r["t"]

    stats = {"sessions": 0, "episodes_compacted": 0, "bytes_before": 0, "bytes_after": 0, "facts_recovered": 0, "summaries_failed": 0}
    for s in sorted(sessions, key=lambda r: (r["user_id"], r["last_ts"])):
        if s["last_ts"] >= cutoff or s["last_ts"] >= latest.get(s["user_id"], 0.0):
            continue
        uid, sid = s["user_id"], s["session_id"]
        eps = conn.all(
            "SELECT id, turn_index, role, text, ts, bytes FROM episodes WHERE tenant_id=? AND user_id=? AND session_id=? "
            "AND kind='turn' AND state IN ('active','stale','contested') ORDER BY turn_index",
            (tenant_id, uid, sid),
        )
        if not eps:
            continue
        # ---- outside the transaction: model call and embeddings
        summary, facts, _ = summarise_session(llm, sid, [(e["turn_index"], e["role"], e["text"]) for e in eps])
        if summary is None:
            stats["summaries_failed"] += 1
            continue
        text = f"Summary of session {sid}: {summary}"
        vec = to_blob(embedder.embed(text))
        by_turn = {e["turn_index"]: e for e in eps}
        prepared = [(prepare_fact(embedder, f), by_turn[f.turn]) for f in facts if f.turn in by_turn]
        sum_id = hid("sum", tenant_id, uid, sid)
        nbytes = len(text.encode()) + len(vec)

        with conn.write_txn():
            if conn.one("SELECT 1 AS x FROM episodes WHERE tenant_id=? AND id=?", (tenant_id, sum_id)):
                continue
            resolver = EntityResolver(conn, tenant_id, uid)
            entity_ids: set[str] = set()
            for pf, ep in prepared:
                op = apply_prepared(conn, settings, resolver, tenant_id, uid, pf, ep["ts"], ep["id"], "consolidation")
                if op:
                    entity_ids.add(op["entity_id"])
                    if op["op"] != "known":
                        stats["facts_recovered"] += 1
            conn.execute(
                "INSERT INTO episodes (id, tenant_id, user_id, session_id, turn_index, role, kind, text, ts, importance, "
                "embedding, state, entity_ids, bytes) VALUES (?,?,?,?,-1,'system','summary',?,?,0.5,?,'active',?,?)",
                (sum_id, tenant_id, uid, sid, text, eps[-1]["ts"], vec, ",".join(sorted(entity_ids)), nbytes),
            )
            before = sum(e["bytes"] for e in eps)
            conn.execute(
                "UPDATE episodes SET state='consolidated', text='', embedding=NULL, bytes=0, consolidated_into=? "
                "WHERE tenant_id=? AND user_id=? AND session_id=? AND kind='turn' AND state IN ('active','stale','contested')",
                (sum_id, tenant_id, uid, sid),
            )
            conn.execute("DELETE FROM working_memory WHERE tenant_id=? AND user_id=? AND session_id=?", (tenant_id, uid, sid))
            adjust_usage(conn, tenant_id, nbytes - before)
            stats["sessions"] += 1
            stats["episodes_compacted"] += len(eps)
            stats["bytes_before"] += before
            stats["bytes_after"] += nbytes
    if stats["sessions"]:
        with conn.write_txn():
            conn.execute(
                "INSERT INTO maintenance_log (id, tenant_id, kind, ts, detail) VALUES (?,?,?,?,?)",
                ("m_" + uuid.uuid4().hex[:20], tenant_id, "consolidate", now, json.dumps(stats)),
            )
    return stats

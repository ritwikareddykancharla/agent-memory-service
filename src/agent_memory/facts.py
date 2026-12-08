"""Semantic store write logic: temporal versioning and contradiction detection.

Decision table for one incoming statement (entity, attribute, value, cue, ts) against the
stored rows for the same (entity, attribute):

  many-valued attribute, new value            -> add_value (several current values allowed)
  no current value                            -> insert
  same value as current                       -> reinforce (confirmation count, no new version)
  ts earlier than current.valid_from          -> backfill_history (late-arriving old evidence)
  different value, cue=update                 -> supersede (old row kept: status superseded, valid_to=ts)
  different value, cue=correction             -> supersede (old row kept: status retracted)
  different value, cue=assert (no change cue) -> contradiction (incoming stored as contested,
                                                 current value unchanged, contradiction row opened)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .config import Settings
from .db import Conn, hid
from .textnorm import norm_attribute, norm_value


@dataclass
class PreparedFact:
    """An extracted fact plus the work done before the transaction opens."""

    mention: str
    attribute: str
    value: str
    cue: str
    cardinality: str
    embedding: bytes


def adjust_usage(conn: Conn, tenant_id: str, delta: int) -> None:
    if delta:
        conn.execute("UPDATE tenants SET used_bytes = used_bytes + ? WHERE tenant_id=?", (delta, tenant_id))


def _insert(
    conn: Conn, tenant_id: str, user_id: str, entity_id: str, attr: str, f: PreparedFact, status: str,
    valid_from: float, valid_to: float | None, superseded_by: str | None, episode_id: str, origin: str,
    importance: float,
) -> str:  # fmt: skip
    fid = hid("f", tenant_id, user_id, entity_id, attr, norm_value(f.value), valid_from, status == "contested")
    nbytes = len(attr.encode()) + len(f.value.encode()) + len(f.embedding)
    conn.execute(
        "INSERT INTO facts (id, tenant_id, user_id, entity_id, attribute, value, value_norm, cardinality, status, "
        "valid_from, valid_to, superseded_by, source_episode_id, origin, confirmations, last_confirmed_ts, "
        "importance, embedding, bytes, created_ts) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,1,?,?,?,?,?)",
        (fid, tenant_id, user_id, entity_id, attr, f.value, norm_value(f.value), f.cardinality, status,
         valid_from, valid_to, superseded_by, episode_id, origin, valid_from, importance, f.embedding,
         nbytes, valid_from),
    )  # fmt: skip
    adjust_usage(conn, tenant_id, nbytes)
    return fid


def delete_fact(conn: Conn, tenant_id: str, fact_id: str) -> int:
    row = conn.one("SELECT bytes FROM facts WHERE tenant_id=? AND id=?", (tenant_id, fact_id))
    if row is None:
        return 0
    conn.execute("DELETE FROM facts WHERE tenant_id=? AND id=?", (tenant_id, fact_id))
    adjust_usage(conn, tenant_id, -row["bytes"])
    return row["bytes"]


def _mark_source_stale(conn: Conn, tenant_id: str, episode_id: str) -> None:
    """An episode whose extracted facts are all no longer current is hidden from default retrieval."""
    live = conn.one(
        "SELECT COUNT(*) AS n FROM facts WHERE tenant_id=? AND source_episode_id=? AND status='current'",
        (tenant_id, episode_id),
    )
    if live["n"] == 0:
        conn.execute(
            "UPDATE episodes SET state='stale' WHERE tenant_id=? AND id=? AND state='active'", (tenant_id, episode_id)
        )


def apply_fact(
    conn: Conn, settings: Settings, tenant_id: str, user_id: str, entity_id: str, f: PreparedFact, ts: float,
    episode_id: str, origin: str = "extraction",
) -> dict[str, Any]:  # fmt: skip
    attr, vnorm = norm_attribute(f.attribute), norm_value(f.value)
    op: dict[str, Any] = {"entity_id": entity_id, "attribute": attr, "value": f.value, "cue": f.cue}
    rows = conn.all(
        "SELECT id, value, value_norm, cardinality, status, valid_from, valid_to, source_episode_id, confirmations "
        "FROM facts WHERE tenant_id=? AND user_id=? AND entity_id=? AND attribute=? ORDER BY valid_from",
        (tenant_id, user_id, entity_id, attr),
    )
    same = [r for r in rows if r["value_norm"] == vnorm]
    current = [r for r in rows if r["status"] == "current"]

    def ins(status: str, valid_from: float, valid_to: float | None = None, sup: str | None = None, imp: float = 0.7) -> str:
        return _insert(conn, tenant_id, user_id, entity_id, attr, f, status, valid_from, valid_to, sup, episode_id, origin, imp)

    def reinforce(row: Any) -> dict[str, Any]:
        if origin == "extraction":
            conn.execute(
                "UPDATE facts SET confirmations = confirmations + 1, last_confirmed_ts = ?, "
                "importance = CASE WHEN importance + 0.05 > 1.0 THEN 1.0 ELSE importance + 0.05 END "
                "WHERE tenant_id=? AND id=?",
                (max(ts, row["valid_from"]), tenant_id, row["id"]),
            )
        return {**op, "op": "reinforce", "fact_id": row["id"]}

    # consolidation replays evidence the write path may already have applied, including
    # conflicting claims that were already flagged (and possibly resolved or dropped since)
    if origin == "consolidation":
        if same:
            return {**op, "op": "known", "fact_id": same[0]["id"]}
        judged = conn.all(
            "SELECT incoming_value FROM contradictions WHERE tenant_id=? AND user_id=? AND entity_id=? AND attribute=?",
            (tenant_id, user_id, entity_id, attr),
        )
        if any(norm_value(r["incoming_value"]) == vnorm for r in judged):
            return {**op, "op": "known", "fact_id": None}

    if f.cardinality == "many" or (current and all(c["cardinality"] == "many" for c in current)):
        f.cardinality = "many"
        cur_same = [r for r in same if r["status"] == "current"]
        if cur_same:
            return reinforce(cur_same[0])
        return {**op, "op": "add_value", "fact_id": ins("current", ts)}

    if not current:
        return {**op, "op": "insert", "fact_id": ins("current", ts)}

    cur = current[0]
    if cur["value_norm"] == vnorm:
        return reinforce(cur)

    if ts < cur["valid_from"]:
        if any(r["valid_from"] == ts or r["status"] in ("superseded", "retracted") for r in same):
            return {**op, "op": "known", "fact_id": same[0]["id"]}
        later = next(r for r in rows if r["valid_from"] > ts and r["status"] != "contested")
        fid = ins("superseded", ts, later["valid_from"], later["id"])
        return {**op, "op": "backfill_history", "fact_id": fid, "valid_to": later["valid_from"]}

    if f.cue in ("update", "correction"):
        fid = ins("current", ts)
        old_status = "retracted" if f.cue == "correction" else "superseded"
        conn.execute(
            "UPDATE facts SET status=?, valid_to=?, superseded_by=? WHERE tenant_id=? AND id=?",
            (old_status, ts, fid, tenant_id, cur["id"]),
        )
        _mark_source_stale(conn, tenant_id, cur["source_episode_id"])
        # an earlier un-cued claim of this same value is now confirmed
        for r in same:
            if r["status"] == "contested":
                conn.execute(
                    "UPDATE contradictions SET status='resolved', resolution='confirmed_by_update', incoming_fact_id=? "
                    "WHERE tenant_id=? AND incoming_fact_id=?",
                    (fid, tenant_id, r["id"]),
                )
                delete_fact(conn, tenant_id, r["id"])
        # contradictions that were open against the replaced value no longer apply; the contested
        # claims are dropped so a repeat of one is judged against the new current value
        conn.execute(
            "UPDATE contradictions SET status='resolved', resolution='existing_superseded' "
            "WHERE tenant_id=? AND existing_fact_id=? AND status='open'",
            (tenant_id, cur["id"]),
        )
        for r in rows:
            if r["status"] == "contested" and r["value_norm"] != vnorm:
                conn.execute(
                    "UPDATE contradictions SET incoming_fact_id=NULL WHERE tenant_id=? AND incoming_fact_id=?",
                    (tenant_id, r["id"]),
                )
                delete_fact(conn, tenant_id, r["id"])
        stale = conn.all(
            "SELECT id FROM facts WHERE tenant_id=? AND user_id=? AND entity_id=? AND attribute=? "
            "AND status IN ('superseded','retracted') ORDER BY valid_from DESC",
            (tenant_id, user_id, entity_id, attr),
        )
        trimmed = 0
        for r in stale[settings.history_cap :]:
            delete_fact(conn, tenant_id, r["id"])
            trimmed += 1
        return {
            **op, "op": "supersede", "fact_id": fid, "previous_fact_id": cur["id"],
            "previous_value": cur["value"], "previous_status": old_status, "history_trimmed": trimmed,
        }  # fmt: skip

    contested_same = [r for r in same if r["status"] == "contested"]
    if contested_same:
        row = contested_same[0]
        conn.execute("UPDATE facts SET confirmations = confirmations + 1, last_confirmed_ts=? WHERE tenant_id=? AND id=?", (ts, tenant_id, row["id"]))
        conn.execute(
            "UPDATE contradictions SET occurrences = occurrences + 1 WHERE tenant_id=? AND incoming_fact_id=? AND status='open'",
            (tenant_id, row["id"]),
        )
        c = conn.one("SELECT id FROM contradictions WHERE tenant_id=? AND incoming_fact_id=?", (tenant_id, row["id"]))
        return {**op, "op": "contradiction_repeat", "fact_id": row["id"], "contradiction_id": c["id"] if c else None, "existing_value": cur["value"]}

    fid = ins("contested", ts, imp=0.4)
    cid = hid("c", tenant_id, cur["id"], fid, ts)
    conn.execute(
        "INSERT INTO contradictions (id, tenant_id, user_id, entity_id, attribute, existing_fact_id, incoming_fact_id, "
        "existing_value, incoming_value, detected_ts, source_episode_id, occurrences, status) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?,1,'open')",
        (cid, tenant_id, user_id, entity_id, attr, cur["id"], fid, cur["value"], f.value, ts, episode_id),
    )
    return {
        **op, "op": "contradiction", "fact_id": fid, "contradiction_id": cid, "existing_fact_id": cur["id"],
        "existing_value": cur["value"], "restates_old_version": any(r["status"] in ("superseded", "retracted") for r in same),
    }  # fmt: skip

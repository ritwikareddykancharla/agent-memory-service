"""Forgetting policy: time decay plus a per-tenant byte budget.

retention(episode) = importance * 0.5 ** (age / half_life) * (1 + 0.25 * ln(1 + access_count))

Decay pass   - episodes older than `forget_min_age_days` whose retention is below
               `forget_threshold` are removed.
Budget pass  - when used_bytes exceeds the tenant budget, evict in this order until usage is
               at or below the budget: (1) episodes, lowest retention first (down to the low
               watermark), (2) superseded and retracted fact versions, oldest first,
               (3) contested facts. Current facts are never evicted; if they alone exceed the
               budget the write is rejected with BudgetExhausted.
An evicted episode that a fact still cites as its source is kept as an empty tombstone row so
provenance ids stay valid.
"""

from __future__ import annotations

import json
import math
import uuid
from typing import Any

from .config import DAY, Settings
from .db import Conn
from .facts import adjust_usage, delete_fact


class BudgetExhausted(Exception):
    def __init__(self, used: int, budget: int) -> None:
        super().__init__(f"memory budget exhausted: {used} bytes of protected data, budget {budget} bytes")
        self.used, self.budget = used, budget


def retention(importance: float, age_s: float, access_count: int, half_life_days: float) -> float:
    return importance * 0.5 ** (max(0.0, age_s) / (half_life_days * DAY)) * (1.0 + 0.25 * math.log1p(access_count))


def drop_episode(conn: Conn, tenant_id: str, ep: Any) -> int:
    """Remove an episode's payload. Returns bytes freed."""
    cited = conn.one(
        "SELECT (SELECT COUNT(*) FROM facts WHERE tenant_id=? AND source_episode_id=?) + "
        "(SELECT COUNT(*) FROM episodes WHERE tenant_id=? AND consolidated_into=?) AS n",
        (tenant_id, ep["id"], tenant_id, ep["id"]),
    )["n"]
    if cited:
        conn.execute(
            "UPDATE episodes SET state='forgotten', text='', embedding=NULL, bytes=0 WHERE tenant_id=? AND id=?",
            (tenant_id, ep["id"]),
        )
    else:
        conn.execute("DELETE FROM episodes WHERE tenant_id=? AND id=?", (tenant_id, ep["id"]))
    adjust_usage(conn, tenant_id, -ep["bytes"])
    return ep["bytes"]


def _ranked_episodes(conn: Conn, settings: Settings, tenant_id: str, now: float) -> list[tuple[float, Any]]:
    rows = conn.all(
        "SELECT id, importance, ts, access_count, bytes FROM episodes "
        "WHERE tenant_id=? AND state IN ('active','stale','contested')",
        (tenant_id,),
    )
    ranked = [(retention(r["importance"], now - r["ts"], r["access_count"], settings.retention_half_life_days), r) for r in rows]
    ranked.sort(key=lambda x: (x[0], x[1]["ts"], x[1]["id"]))
    return ranked


def enforce_budget(conn: Conn, settings: Settings, tenant_id: str, now: float) -> dict[str, int]:
    """Called inside the write transaction. Raises BudgetExhausted (rolling the write back)
    when protected data alone does not fit."""
    stats = {"episodes_evicted": 0, "history_evicted": 0, "contested_evicted": 0, "bytes_freed": 0}
    t = conn.one("SELECT budget_bytes, used_bytes FROM tenants WHERE tenant_id=?", (tenant_id,))
    budget, used = t["budget_bytes"], t["used_bytes"]
    if budget <= 0 or used <= budget:
        return stats
    target = int(budget * settings.budget_low_watermark)
    for _, ep in _ranked_episodes(conn, settings, tenant_id, now):
        if used <= target:
            break
        freed = drop_episode(conn, tenant_id, ep)
        used -= freed
        stats["episodes_evicted"] += 1
        stats["bytes_freed"] += freed
    if used > budget:
        for r in conn.all(
            "SELECT id FROM facts WHERE tenant_id=? AND status IN ('superseded','retracted') ORDER BY valid_to, id",
            (tenant_id,),
        ):
            if used <= budget:
                break
            freed = delete_fact(conn, tenant_id, r["id"])
            used -= freed
            stats["history_evicted"] += 1
            stats["bytes_freed"] += freed
    if used > budget:
        for r in conn.all("SELECT id FROM facts WHERE tenant_id=? AND status='contested' ORDER BY valid_from, id", (tenant_id,)):
            if used <= budget:
                break
            conn.execute(
                "UPDATE contradictions SET status='resolved', resolution='incoming_evicted', incoming_fact_id=NULL "
                "WHERE tenant_id=? AND incoming_fact_id=?",
                (tenant_id, r["id"]),
            )
            freed = delete_fact(conn, tenant_id, r["id"])
            used -= freed
            stats["contested_evicted"] += 1
            stats["bytes_freed"] += freed
    if used > budget:
        raise BudgetExhausted(used, budget)
    return stats


def forget(conn: Conn, settings: Settings, tenant_id: str, now: float) -> dict[str, Any]:
    """Scheduled pass: decay, then budget."""
    with conn.write_txn():
        decayed = 0
        freed = 0
        min_age = settings.forget_min_age_days * DAY
        for score, ep in _ranked_episodes(conn, settings, tenant_id, now):
            if score >= settings.forget_threshold:
                break
            if now - ep["ts"] >= min_age:
                freed += drop_episode(conn, tenant_id, ep)
                decayed += 1
        conn.execute("DELETE FROM working_memory WHERE tenant_id=? AND ts < ?", (tenant_id, now - min_age))
        # idempotency records are only useful while a client may still retry
        conn.execute("DELETE FROM write_log WHERE tenant_id=? AND created_ts < ?", (tenant_id, now - min_age))
        # tombstones nothing refers to any more
        conn.execute(
            "DELETE FROM episodes WHERE tenant_id=? AND state='forgotten' AND id NOT IN "
            "(SELECT source_episode_id FROM facts WHERE tenant_id=?) AND id NOT IN "
            "(SELECT consolidated_into FROM episodes WHERE tenant_id=? AND consolidated_into IS NOT NULL)",
            (tenant_id, tenant_id, tenant_id),
        )
        stats = enforce_budget(conn, settings, tenant_id, now)
        out = {"decayed_episodes": decayed, "decay_bytes_freed": freed, **stats}
        if decayed or stats["bytes_freed"]:
            conn.execute(
                "INSERT INTO maintenance_log (id, tenant_id, kind, ts, detail) VALUES (?,?,?,?,?)",
                ("m_" + uuid.uuid4().hex[:20], tenant_id, "forget", now, json.dumps(out)),
            )
    return out

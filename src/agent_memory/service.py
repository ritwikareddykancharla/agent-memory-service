"""MemoryService: the facade the HTTP layer, the tests and the benchmark all call.

Every public method takes tenant_id first. The HTTP layer derives tenant_id from the API key
only; no request field can select a tenant.
"""

from __future__ import annotations

import hashlib
import json
import secrets
import time
from typing import Any

from .config import Settings
from .consolidation import consolidate
from .db import TABLES, Database
from .embedding import Embedder, make_embedder
from .entities import EntityResolver
from .facts import adjust_usage, delete_fact
from .forgetting import forget
from .llm import LLMClient, make_llm
from .retrieval import SearchRequest, search, window
from .write_path import TurnWrite, write_turn


class NotFound(Exception):
    pass


def _key_hash(api_key: str) -> str:
    return hashlib.sha256(api_key.encode()).hexdigest()


class MemoryService:
    def __init__(
        self, settings: Settings | None = None, db: Database | None = None, embedder: Embedder | None = None,
        llm: LLMClient | None = None,
    ) -> None:  # fmt: skip
        self.settings = settings or Settings.from_env()
        self.db = db or Database(self.settings.database_url, self.settings.unsafe_nonatomic)
        self.embedder = embedder or make_embedder(self.settings.embedder, self.settings.embed_dim)
        self.llm = llm or make_llm(
            self.settings.llm, self.settings.scripted_seed, self.settings.scripted_miss_rate, self.settings.scripted_wrong_rate
        )

    # ---- tenants -----------------------------------------------------------
    def create_tenant(self, name: str, budget_bytes: int | None = None, tenant_id: str | None = None, api_key: str | None = None) -> dict[str, Any]:
        tenant_id = tenant_id or "t_" + secrets.token_hex(6)
        api_key = api_key or "ams_" + secrets.token_urlsafe(24)
        budget = self.settings.default_budget_bytes if budget_bytes is None else budget_bytes
        c = self.db.conn()
        with c.write_txn():
            c.execute(
                "INSERT INTO tenants (tenant_id, name, api_key_hash, budget_bytes, used_bytes, created_ts) VALUES (?,?,?,?,0,?)",
                (tenant_id, name, _key_hash(api_key), budget, time.time()),
            )
        return {"tenant_id": tenant_id, "name": name, "api_key": api_key, "budget_bytes": budget}

    def authenticate(self, api_key: str) -> str | None:
        row = self.db.conn().one("SELECT tenant_id FROM tenants WHERE api_key_hash=?", (_key_hash(api_key),))
        return row["tenant_id"] if row else None

    def set_budget(self, tenant_id: str, budget_bytes: int) -> None:
        c = self.db.conn()
        with c.write_txn():
            c.execute("UPDATE tenants SET budget_bytes=? WHERE tenant_id=?", (budget_bytes, tenant_id))

    def tenant_ids(self) -> list[str]:
        return [r["tenant_id"] for r in self.db.conn().all("SELECT tenant_id FROM tenants ORDER BY tenant_id")]

    # ---- write / read --------------------------------------------------------
    def write_turn(self, tenant_id: str, w: TurnWrite, idempotency_key: str | None = None) -> dict[str, Any]:
        key = idempotency_key or f"{w.user_id}|{w.session_id}|{w.turn_index}|{hashlib.sha256(w.text.encode()).hexdigest()[:16]}"
        return write_turn(self.db.conn(), self.settings, self.embedder, self.llm, tenant_id, w, key)

    def search(self, tenant_id: str, q: SearchRequest) -> dict[str, Any]:
        if not q.now:
            q.now = time.time()
        return search(self.db.conn(), self.settings, self.embedder, tenant_id, q)

    def window(self, tenant_id: str, user_id: str, session_id: str) -> list[dict[str, Any]]:
        return window(self.db.conn(), tenant_id, user_id, session_id)

    # ---- inspection ------------------------------------------------------------
    @staticmethod
    def _fact(r: Any) -> dict[str, Any]:
        d = dict(r)
        d.pop("embedding", None)
        return d

    def get_fact(self, tenant_id: str, fact_id: str) -> dict[str, Any]:
        r = self.db.conn().one("SELECT * FROM facts WHERE tenant_id=? AND id=?", (tenant_id, fact_id))
        if r is None:
            raise NotFound(fact_id)
        return self._fact(r)

    def fact_history(self, tenant_id: str, fact_id: str) -> dict[str, Any]:
        f = self.get_fact(tenant_id, fact_id)
        c = self.db.conn()
        rows = c.all(
            "SELECT * FROM facts WHERE tenant_id=? AND user_id=? AND entity_id=? AND attribute=? ORDER BY valid_from, created_ts",
            (tenant_id, f["user_id"], f["entity_id"], f["attribute"]),
        )
        contra = c.all(
            "SELECT * FROM contradictions WHERE tenant_id=? AND user_id=? AND entity_id=? AND attribute=? ORDER BY detected_ts",
            (tenant_id, f["user_id"], f["entity_id"], f["attribute"]),
        )
        return {
            "entity_id": f["entity_id"], "attribute": f["attribute"],
            "versions": [self._fact(r) for r in rows], "contradictions": [dict(r) for r in contra],
        }  # fmt: skip

    def list_facts(self, tenant_id: str, user_id: str, status: str | None = None) -> list[dict[str, Any]]:
        sql, params = "SELECT * FROM facts WHERE tenant_id=? AND user_id=?", [tenant_id, user_id]
        if status:
            sql += " AND status=?"
            params.append(status)
        return [self._fact(r) for r in self.db.conn().all(sql + " ORDER BY entity_id, attribute, valid_from", params)]

    def get_episode(self, tenant_id: str, episode_id: str) -> dict[str, Any]:
        r = self.db.conn().one("SELECT * FROM episodes WHERE tenant_id=? AND id=?", (tenant_id, episode_id))
        if r is None:
            raise NotFound(episode_id)
        d = dict(r)
        d.pop("embedding", None)
        return d

    def list_entities(self, tenant_id: str, user_id: str) -> list[dict[str, Any]]:
        c = self.db.conn()
        aliases: dict[str, list[dict[str, str]]] = {}
        for a in c.all(
            "SELECT entity_id, alias_display, alias_norm, method FROM entity_aliases WHERE tenant_id=? AND user_id=? ORDER BY alias_norm",
            (tenant_id, user_id),
        ):
            aliases.setdefault(a["entity_id"], []).append({"alias": a["alias_display"], "normalised": a["alias_norm"], "method": a["method"]})
        return [
            {**dict(e), "aliases": aliases.get(e["id"], [])}
            for e in c.all("SELECT * FROM entities WHERE tenant_id=? AND user_id=? ORDER BY created_ts, id", (tenant_id, user_id))
        ]

    def list_contradictions(self, tenant_id: str, user_id: str, status: str | None = None) -> list[dict[str, Any]]:
        sql, params = "SELECT * FROM contradictions WHERE tenant_id=? AND user_id=?", [tenant_id, user_id]
        if status:
            sql += " AND status=?"
            params.append(status)
        return [dict(r) for r in self.db.conn().all(sql + " ORDER BY detected_ts, id", params)]

    def resolve_contradiction(self, tenant_id: str, contradiction_id: str, keep: str, now: float | None = None) -> dict[str, Any]:
        """keep='existing' discards the contested claim; keep='incoming' makes it the current
        value and keeps the previous current value as a retracted version."""
        now = now or time.time()
        c = self.db.conn()
        with c.write_txn():
            row = c.one("SELECT * FROM contradictions WHERE tenant_id=? AND id=?", (tenant_id, contradiction_id))
            if row is None:
                raise NotFound(contradiction_id)
            if row["status"] != "open":
                return dict(row)
            if keep == "incoming" and row["incoming_fact_id"]:
                c.execute(
                    "UPDATE facts SET status='retracted', valid_to=?, superseded_by=? WHERE tenant_id=? AND id=? AND status='current'",
                    (now, row["incoming_fact_id"], tenant_id, row["existing_fact_id"]),
                )
                c.execute(
                    "UPDATE facts SET status='current', importance=0.7 WHERE tenant_id=? AND id=?",
                    (tenant_id, row["incoming_fact_id"]),
                )
                resolution = "kept_incoming"
            else:
                if row["incoming_fact_id"]:
                    delete_fact(c, tenant_id, row["incoming_fact_id"])
                resolution = "kept_existing"
            c.execute(
                "UPDATE contradictions SET status='resolved', resolution=? WHERE tenant_id=? AND id=?",
                (resolution, tenant_id, contradiction_id),
            )
            c.execute(
                "UPDATE episodes SET state='active' WHERE tenant_id=? AND id=? AND state='contested'",
                (tenant_id, row["source_episode_id"]),
            )
            return dict(c.one("SELECT * FROM contradictions WHERE tenant_id=? AND id=?", (tenant_id, contradiction_id)))

    # ---- maintenance ---------------------------------------------------------
    def consolidate(self, tenant_id: str, now: float | None = None, user_id: str | None = None) -> dict[str, Any]:
        return consolidate(self.db.conn(), self.settings, self.embedder, self.llm, tenant_id, now or time.time(), user_id)

    def forget(self, tenant_id: str, now: float | None = None) -> dict[str, Any]:
        return forget(self.db.conn(), self.settings, tenant_id, now or time.time())

    def run_maintenance(self, now: float | None = None) -> dict[str, Any]:
        """One scheduler tick over every tenant: consolidate, then forget."""
        out: dict[str, Any] = {}
        for tid in self.tenant_ids():
            out[tid] = {"consolidate": self.consolidate(tid, now), "forget": self.forget(tid, now)}
        return out

    def usage(self, tenant_id: str) -> dict[str, Any]:
        c = self.db.conn()
        t = c.one("SELECT budget_bytes, used_bytes FROM tenants WHERE tenant_id=?", (tenant_id,))
        ep = c.one(
            "SELECT COALESCE(SUM(bytes),0) AS b, COUNT(*) AS n, COALESCE(SUM(CASE WHEN state IN ('consolidated','forgotten') THEN 1 ELSE 0 END),0) AS tomb, "
            "COALESCE(SUM(CASE WHEN kind='summary' THEN 1 ELSE 0 END),0) AS summaries FROM episodes WHERE tenant_id=?",
            (tenant_id,),
        )
        fa = c.one(
            "SELECT COALESCE(SUM(bytes),0) AS b, COUNT(*) AS n, COALESCE(SUM(CASE WHEN status='current' THEN 1 ELSE 0 END),0) AS cur "
            "FROM facts WHERE tenant_id=?",
            (tenant_id,),
        )
        wm = c.one("SELECT COALESCE(SUM(LENGTH(text)),0) AS b, COUNT(*) AS n FROM working_memory WHERE tenant_id=?", (tenant_id,))
        return {
            "budget_bytes": t["budget_bytes"], "used_bytes": t["used_bytes"],
            "recomputed_bytes": ep["b"] + fa["b"],
            "episodic": {"bytes": ep["b"], "rows": ep["n"], "tombstones": ep["tomb"], "summaries": ep["summaries"]},
            "semantic": {"bytes": fa["b"], "rows": fa["n"], "current": fa["cur"]},
            "short_term": {"chars": wm["b"], "rows": wm["n"], "counted_in_budget": False},
        }  # fmt: skip

    def delete_user(self, tenant_id: str, user_id: str) -> dict[str, int]:
        c = self.db.conn()
        with c.write_txn():
            freed = c.one(
                "SELECT (SELECT COALESCE(SUM(bytes),0) FROM episodes WHERE tenant_id=? AND user_id=?) + "
                "(SELECT COALESCE(SUM(bytes),0) FROM facts WHERE tenant_id=? AND user_id=?) AS b",
                (tenant_id, user_id, tenant_id, user_id),
            )["b"]
            n = 0
            for table in ("episodes", "working_memory", "entities", "entity_aliases", "facts", "contradictions", "write_log"):
                n += c.execute(f"DELETE FROM {table} WHERE tenant_id=? AND user_id=?", (tenant_id, user_id)).rowcount
            adjust_usage(c, tenant_id, -freed)
        return {"rows_deleted": n, "bytes_freed": freed}

    # ---- helpers used by tests and the benchmark --------------------------------
    def dump(self, tenant_id: str) -> dict[str, list[tuple]]:
        """Canonical content of every tenant table, for state comparison between runs."""
        c = self.db.conn()
        out: dict[str, list[tuple]] = {}
        for table in TABLES:
            if table == "maintenance_log":
                continue
            rows = [tuple(json.dumps(v.hex() if isinstance(v, bytes | memoryview) else v) for v in tuple(r)) for r in c.all(f"SELECT * FROM {table} WHERE tenant_id=?", (tenant_id,))]
            out[table] = sorted(rows)
        return out

    def resolver(self, tenant_id: str, user_id: str) -> EntityResolver:
        return EntityResolver(self.db.conn(), tenant_id, user_id)

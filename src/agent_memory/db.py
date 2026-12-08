"""Storage layer: SQLite by default, PostgreSQL when the URL starts with postgresql://.

SQL is written once with `?` placeholders and portable column types. Every table carries
tenant_id and every statement in the code base filters on it (checked by a unit test).
"""

from __future__ import annotations

import hashlib
import os
import sqlite3
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS tenants (
  tenant_id TEXT PRIMARY KEY, name TEXT NOT NULL, api_key_hash TEXT NOT NULL UNIQUE,
  budget_bytes BIGINT NOT NULL DEFAULT 0, used_bytes BIGINT NOT NULL DEFAULT 0,
  created_ts DOUBLE PRECISION NOT NULL);
CREATE TABLE IF NOT EXISTS write_log (
  tenant_id TEXT NOT NULL, idem_key TEXT NOT NULL, user_id TEXT NOT NULL, response TEXT NOT NULL,
  created_ts DOUBLE PRECISION NOT NULL, PRIMARY KEY (tenant_id, idem_key));
CREATE TABLE IF NOT EXISTS episodes (
  id TEXT PRIMARY KEY, tenant_id TEXT NOT NULL, user_id TEXT NOT NULL, session_id TEXT NOT NULL,
  turn_index INTEGER NOT NULL, role TEXT NOT NULL, kind TEXT NOT NULL, text TEXT NOT NULL,
  ts DOUBLE PRECISION NOT NULL, importance DOUBLE PRECISION NOT NULL, embedding {BLOB},
  state TEXT NOT NULL, consolidated_into TEXT, entity_ids TEXT NOT NULL DEFAULT '',
  extraction TEXT NOT NULL DEFAULT 'ok', access_count INTEGER NOT NULL DEFAULT 0,
  last_access_ts DOUBLE PRECISION, bytes INTEGER NOT NULL);
CREATE INDEX IF NOT EXISTS ix_ep_scope ON episodes (tenant_id, user_id, state);
CREATE INDEX IF NOT EXISTS ix_ep_session ON episodes (tenant_id, user_id, session_id);
CREATE TABLE IF NOT EXISTS working_memory (
  tenant_id TEXT NOT NULL, user_id TEXT NOT NULL, session_id TEXT NOT NULL, turn_index INTEGER NOT NULL,
  role TEXT NOT NULL, text TEXT NOT NULL, ts DOUBLE PRECISION NOT NULL, episode_id TEXT NOT NULL,
  PRIMARY KEY (tenant_id, user_id, session_id, turn_index));
CREATE TABLE IF NOT EXISTS entities (
  id TEXT PRIMARY KEY, tenant_id TEXT NOT NULL, user_id TEXT NOT NULL, canonical_name TEXT NOT NULL,
  norm_name TEXT NOT NULL, kind TEXT NOT NULL, created_ts DOUBLE PRECISION NOT NULL,
  last_mentioned_ts DOUBLE PRECISION NOT NULL);
CREATE INDEX IF NOT EXISTS ix_ent_scope ON entities (tenant_id, user_id);
CREATE TABLE IF NOT EXISTS entity_aliases (
  tenant_id TEXT NOT NULL, user_id TEXT NOT NULL, alias_norm TEXT NOT NULL, entity_id TEXT NOT NULL,
  alias_display TEXT NOT NULL, method TEXT NOT NULL, PRIMARY KEY (tenant_id, user_id, alias_norm));
CREATE TABLE IF NOT EXISTS facts (
  id TEXT PRIMARY KEY, tenant_id TEXT NOT NULL, user_id TEXT NOT NULL, entity_id TEXT NOT NULL,
  attribute TEXT NOT NULL, value TEXT NOT NULL, value_norm TEXT NOT NULL, cardinality TEXT NOT NULL,
  status TEXT NOT NULL, valid_from DOUBLE PRECISION NOT NULL, valid_to DOUBLE PRECISION,
  superseded_by TEXT, source_episode_id TEXT NOT NULL, origin TEXT NOT NULL,
  confirmations INTEGER NOT NULL DEFAULT 1, last_confirmed_ts DOUBLE PRECISION NOT NULL,
  importance DOUBLE PRECISION NOT NULL, embedding {BLOB}, bytes INTEGER NOT NULL,
  created_ts DOUBLE PRECISION NOT NULL);
CREATE INDEX IF NOT EXISTS ix_fact_key ON facts (tenant_id, user_id, entity_id, attribute);
CREATE INDEX IF NOT EXISTS ix_fact_scope ON facts (tenant_id, user_id, status);
CREATE TABLE IF NOT EXISTS contradictions (
  id TEXT PRIMARY KEY, tenant_id TEXT NOT NULL, user_id TEXT NOT NULL, entity_id TEXT NOT NULL,
  attribute TEXT NOT NULL, existing_fact_id TEXT NOT NULL, incoming_fact_id TEXT,
  existing_value TEXT NOT NULL, incoming_value TEXT NOT NULL, detected_ts DOUBLE PRECISION NOT NULL,
  source_episode_id TEXT NOT NULL, occurrences INTEGER NOT NULL DEFAULT 1, status TEXT NOT NULL,
  resolution TEXT);
CREATE INDEX IF NOT EXISTS ix_contra_scope ON contradictions (tenant_id, user_id, status);
CREATE TABLE IF NOT EXISTS maintenance_log (
  id TEXT PRIMARY KEY, tenant_id TEXT NOT NULL, kind TEXT NOT NULL, ts DOUBLE PRECISION NOT NULL,
  detail TEXT NOT NULL);
"""

TABLES = (
    "write_log", "episodes", "working_memory", "entities", "entity_aliases", "facts",
    "contradictions", "maintenance_log",
)  # fmt: skip


def hid(prefix: str, *parts: Any) -> str:
    """Deterministic id: the same logical write always yields the same id."""
    return prefix + "_" + hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()[:20]


class Conn:
    def __init__(self, raw: Any, dialect: str, unsafe: bool) -> None:
        self.raw, self.dialect, self.unsafe = raw, dialect, unsafe
        self.in_txn = False

    def _sql(self, sql: str) -> str:
        return sql.replace("?", "%s") if self.dialect == "postgres" else sql

    def execute(self, sql: str, params: Sequence[Any] = ()) -> Any:
        return self.raw.execute(self._sql(sql), tuple(params))

    def all(self, sql: str, params: Sequence[Any] = ()) -> list[Any]:
        return self.execute(sql, params).fetchall()

    def one(self, sql: str, params: Sequence[Any] = ()) -> Any:
        return self.execute(sql, params).fetchone()

    @contextmanager
    def write_txn(self) -> Iterator[Conn]:
        """One atomic unit. SQLite: BEGIN IMMEDIATE takes the write lock up front, so two
        writers never interleave. In unsafe comparison mode no transaction is opened and
        every statement commits on its own."""
        if self.unsafe or self.in_txn:
            yield self
            return
        self.raw.execute("BEGIN IMMEDIATE" if self.dialect == "sqlite" else "BEGIN")
        self.in_txn = True
        try:
            yield self
        except BaseException:
            self.raw.execute("ROLLBACK")
            raise
        else:
            self.raw.execute("COMMIT")
        finally:
            self.in_txn = False


class Database:
    def __init__(self, url: str, unsafe_nonatomic: bool = False) -> None:
        self.url = url
        self.unsafe = unsafe_nonatomic
        self.dialect = "postgres" if url.startswith(("postgresql://", "postgres://")) else "sqlite"
        self._local = threading.local()
        self.path = ""
        if self.dialect == "sqlite":
            self.path = url.removeprefix("sqlite:///") if url.startswith("sqlite:///") else url
            if self.path != ":memory:":
                os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        self.init_schema()

    def _connect(self) -> Conn:
        if self.dialect == "sqlite":
            raw = sqlite3.connect(self.path, isolation_level=None, timeout=30.0, check_same_thread=False)
            raw.row_factory = sqlite3.Row
            raw.execute("PRAGMA journal_mode=WAL")
            raw.execute("PRAGMA synchronous=NORMAL")
            raw.execute("PRAGMA busy_timeout=30000")
        else:  # pragma: no cover - needs a PostgreSQL server; not exercised in this repository's tests
            import psycopg
            from psycopg.rows import dict_row

            raw = psycopg.connect(self.url, autocommit=True, row_factory=dict_row)
        return Conn(raw, self.dialect, self.unsafe)

    def conn(self) -> Conn:
        c = getattr(self._local, "conn", None)
        if c is None:
            c = self._local.conn = self._connect()
        return c

    def init_schema(self) -> None:
        c = self.conn()
        ddl = SCHEMA.replace("{BLOB}", "BLOB" if self.dialect == "sqlite" else "BYTEA")
        for stmt in ddl.split(";"):
            if stmt.strip():
                c.execute(stmt)

    def close(self) -> None:
        c = getattr(self._local, "conn", None)
        if c is not None:
            c.raw.close()
            self._local.conn = None

    def file_bytes(self) -> int:
        if self.dialect != "sqlite" or self.path == ":memory:":
            return 0
        self.conn().execute("PRAGMA wal_checkpoint(TRUNCATE)")
        return os.path.getsize(self.path)


def lock_scope(conn: Conn, key: str) -> None:
    """Serialise writers for one (tenant, user) on PostgreSQL. SQLite already holds the
    database write lock inside write_txn."""
    if conn.dialect == "postgres" and not conn.unsafe:  # pragma: no cover
        conn.execute("SELECT pg_advisory_xact_lock(hashtext(?))", (key,))

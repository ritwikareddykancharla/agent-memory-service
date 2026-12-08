from __future__ import annotations

from pathlib import Path

import pytest

from agent_memory.config import Settings
from agent_memory.llm import ScriptedClient
from agent_memory.retrieval import SearchRequest
from agent_memory.service import MemoryService
from agent_memory.write_path import TurnWrite

DAY = 86400.0
T0 = 1_760_000_000.0


class Harness:
    """A service on a temporary SQLite file with one tenant and terse helpers."""

    def __init__(self, tmp: Path, llm: ScriptedClient | None = None, **overrides) -> None:
        self.svc = MemoryService(Settings(database_url=f"sqlite:///{tmp / 'm.db'}", **overrides), llm=llm)
        self.tenant = self.svc.create_tenant("t", tenant_id="tenant-a", api_key="key-a")["tenant_id"]
        self.n = 0

    def say(self, text: str, day: float = 0.0, user: str = "u1", session: str | None = None, role: str = "user", tenant: str | None = None, key: str | None = None) -> dict:
        self.n += 1
        w = TurnWrite(user, session or f"s{int(day)}", role, text, T0 + day * DAY + self.n, turn_index=self.n)
        return self.svc.write_turn(tenant or self.tenant, w, key or f"k{self.n}")

    def ask(self, query: str, day: float = 100.0, user: str = "u1", **kw) -> dict:
        return self.svc.search(self.tenant, SearchRequest(user_id=user, query=query, now=T0 + day * DAY, **kw))

    def facts(self, user: str = "u1", status: str | None = None) -> list[dict]:
        return self.svc.list_facts(self.tenant, user, status)

    def current(self, attribute: str, user: str = "u1") -> list[str]:
        return [f["value"] for f in self.facts(user, "current") if f["attribute"] == attribute]


@pytest.fixture
def h(tmp_path: Path) -> Harness:
    return Harness(tmp_path)


@pytest.fixture
def make_harness(tmp_path: Path):
    count = 0

    def _make(**overrides) -> Harness:
        nonlocal count
        count += 1
        d = tmp_path / f"h{count}"
        d.mkdir()
        return Harness(d, **overrides)

    return _make

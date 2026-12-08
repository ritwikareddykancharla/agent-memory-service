"""Kills a real server process inside the write transaction and checks the stored state."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from agent_memory.config import Settings
from agent_memory.faults import POINTS
from agent_memory.service import MemoryService
from agent_memory.write_path import TurnWrite
from bench.server import Server

TURNS = [
    ("user", "My home city is Lisbon."),
    ("assistant", "Noted."),
    ("user", "Dana Whitfield's office location is Porto."),
    ("user", "Update: my home city is now Madrid."),
    ("user", "My home city is Graz."),
    ("user", "One of my hobbies is chess."),
]
T0 = 1_760_000_000.0


def body(i: int) -> dict:
    role, text = TURNS[i]
    return {"user_id": "u1", "session_id": "s0", "role": role, "text": text, "turn_index": i, "ts": T0 + i}


def control(tmp_path: Path) -> dict:
    svc = MemoryService(Settings(database_url=f"sqlite:///{tmp_path / 'control.db'}"))
    svc.create_tenant("t", tenant_id="t", api_key="k")
    for i, (role, text) in enumerate(TURNS):
        svc.write_turn("t", TurnWrite("u1", "s0", role, text, T0 + i, turn_index=i), f"key-{i}")
    return svc.dump("t")


@pytest.mark.parametrize("point", POINTS)
def test_kill_inside_write_leaves_no_partial_or_duplicate_memory(tmp_path: Path, point: str):
    db = tmp_path / "crash.db"
    MemoryService(Settings(database_url=f"sqlite:///{db}")).create_tenant("t", tenant_id="t", api_key="k")
    server = Server(db)
    crash_on = 4  # the 4th write of the process: the cued update
    server.start(fault=f"{point}:{crash_on}")
    crashed = False
    try:
        for i in range(len(TURNS)):
            headers = {"X-API-Key": "k", "Idempotency-Key": f"key-{i}"}
            try:
                r = httpx.post(server.url + "/v1/memory/turns", json=body(i), headers=headers, timeout=10)
            except httpx.HTTPError:
                crashed = True
                assert server.wait_dead() == 137
                # state right after the crash: the interrupted turn is all there or not there at all
                mid = MemoryService(Settings(database_url=f"sqlite:///{db}"))
                eps = mid.usage("t")["episodic"]["rows"]
                assert eps == (i + 1 if point == "after_commit" else i)
                u = mid.usage("t")
                assert u["used_bytes"] == u["recomputed_bytes"]
                mid.db.close()
                server.start()
                r = httpx.post(server.url + "/v1/memory/turns", json=body(i), headers=headers, timeout=10)
                assert r.json()["deduplicated"] is (point == "after_commit")
            assert r.status_code == 200
    finally:
        server.stop()
    assert crashed
    final = MemoryService(Settings(database_url=f"sqlite:///{db}"))
    assert final.dump("t") == control(tmp_path)

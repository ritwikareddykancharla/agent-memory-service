from __future__ import annotations

import re
from pathlib import Path

from agent_memory.baseline import NaiveVectorMemory, SlidingWindowMemory
from agent_memory.embedding import HashingEmbedder
from agent_memory.llm import ScriptedClient
from tests.conftest import Harness

SRC = Path(__file__).resolve().parents[2] / "src" / "agent_memory"
TENANT_TABLES = ("write_log", "episodes", "working_memory", "entities", "entity_aliases", "facts", "contradictions", "maintenance_log")


def test_every_statement_on_a_tenant_table_filters_or_sets_tenant_id():
    """Static guard: a query that forgets tenant_id fails the build. bench/ and dump helpers
    that deliberately read across tenants are not part of the service package."""
    offenders = []
    for path in SRC.rglob("*.py"):
        if path.name == "db.py":
            continue
        text = path.read_text()
        for m in re.finditer(r'"((?:SELECT|UPDATE|DELETE|INSERT)[^"]*(?:"\s*\n\s*f?"[^"]*)*)"', text):
            sql = re.sub(r'"\s*\n\s*f?"', "", m.group(1))
            if any(re.search(rf"\b(FROM|INTO|UPDATE)\s+{t}\b", sql) for t in TENANT_TABLES) and "tenant_id" not in sql:
                offenders.append(f"{path.name}: {sql[:90]}")
    assert offenders == []


def test_same_idempotency_key_writes_once(h):
    r1 = h.say("My home city is Lisbon.", key="same")
    r2 = h.say("My home city is Lisbon.", key="same")
    assert r1["deduplicated"] is False and r2["deduplicated"] is True
    assert r2["episode_id"] == r1["episode_id"] and r2["ops"] == r1["ops"]
    u = h.svc.usage(h.tenant)
    assert u["episodic"]["rows"] == 1 and u["semantic"]["rows"] == 1
    assert h.facts()[0]["confirmations"] == 1  # the retry did not count as a second confirmation


def test_idempotency_keys_are_per_tenant(h):
    other = h.svc.create_tenant("b", tenant_id="tenant-b")["tenant_id"]
    h.say("My home city is Lisbon.", key="k")
    r = h.say("My home city is Porto.", key="k", tenant=other)
    assert r["deduplicated"] is False


def test_tenants_with_identical_user_ids_do_not_see_each_other(h):
    other = h.svc.create_tenant("b", tenant_id="tenant-b")["tenant_id"]
    h.say("My badge code is BDG-AAAAAA.")
    h.say("My badge code is BDG-BBBBBB.", tenant=other, key="b1")
    res = h.ask("What is my badge code?", k=20)
    assert "BDG-AAAAAA" in str(res) and "BDG-BBBBBB" not in str(res)
    assert [f["value"] for f in h.svc.list_facts(other, "u1")] == ["BDG-BBBBBB"]
    assert h.svc.list_contradictions(h.tenant, "u1") == []  # no cross-tenant "conflict"


def test_delete_user_removes_everything_for_that_user_only(h):
    h.say("My home city is Lisbon.", user="u1")
    h.say("My home city is Porto.", user="u2")
    h.svc.delete_user(h.tenant, "u1")
    d = h.svc.dump(h.tenant)
    assert not any('"u1"' in cell for rows in d.values() for row in rows for cell in row)
    assert h.current("home city", user="u2") == ["Porto"]
    u = h.svc.usage(h.tenant)
    assert u["used_bytes"] == u["recomputed_bytes"]


def test_unsafe_mode_duplicates_on_retry(tmp_path):
    """The comparison mode used in the crash benchmark really is unsafe."""
    h = Harness(tmp_path, llm=ScriptedClient(), unsafe_nonatomic=True)
    h.say("My home city is Lisbon.", key="same")
    h.n -= 1
    h.say("My home city is Lisbon.", key="same")
    assert h.svc.usage(h.tenant)["episodic"]["rows"] == 2


def test_sliding_window_baseline_keeps_last_n_turns():
    w = SlidingWindowMemory(n=3)
    for i in range(5):
        w.write("t", "u", "user", f"m{i}", float(i))
    assert [r["text"] for r in w.search("t", "u", "anything")] == ["m4", "m3", "m2"]
    assert w.search("other", "u", "x") == []


def test_naive_vector_baseline_has_no_temporal_handling():
    v = NaiveVectorMemory(HashingEmbedder(256))
    v.write("t", "u", "user", "My home city is Lisbon.", 1.0)
    v.write("t", "u", "user", "Update: my home city is now Porto.", 2.0)
    v.write("t", "u", "user", "Remind me how exponential backoff works.", 3.0)
    top = [r["text"] for r in v.search("t", "u", "What is my home city?", 2)]
    assert top[0] == "My home city is Lisbon."  # the stale statement wins on similarity
    assert v.storage_bytes() > 3 * 1024

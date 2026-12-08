from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from agent_memory.api import create_app
from agent_memory.config import Settings
from agent_memory.service import MemoryService

T0 = 1_760_000_000.0
ADMIN = {"X-Admin-Key": "admin-secret"}


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    svc = MemoryService(Settings(database_url=f"sqlite:///{tmp_path / 'api.db'}", admin_key="admin-secret"))
    return TestClient(create_app(svc))


def new_tenant(client: TestClient, name: str, budget: int | None = None) -> tuple[str, dict[str, str]]:
    r = client.post("/v1/admin/tenants", headers=ADMIN, json={"name": name, "budget_bytes": budget})
    assert r.status_code == 201
    return r.json()["tenant_id"], {"X-API-Key": r.json()["api_key"]}


def turn(client: TestClient, h: dict[str, str], text: str, i: int, day: float = 0, user: str = "u1", role: str = "user"):
    body = {"user_id": user, "session_id": f"s{int(day)}", "role": role, "text": text, "turn_index": i, "ts": T0 + day * 86400 + i}
    return client.post("/v1/memory/turns", headers=h, json=body)


def test_health_reports_scripted_model_and_hashing_embedder(client):
    body = client.get("/healthz").json()
    assert body["llm_simulated"] is True and "scripted" in body["llm_label"] and body["embedder"].startswith("hashing")


def test_admin_and_tenant_auth(client):
    assert client.post("/v1/admin/tenants", json={"name": "x"}).status_code == 401
    assert client.post("/v1/admin/tenants", headers={"X-Admin-Key": "nope"}, json={"name": "x"}).status_code == 401
    assert client.post("/v1/memory/search", json={"user_id": "u", "query": "q"}).status_code == 401
    assert client.get("/v1/usage", headers={"X-API-Key": "unknown"}).status_code == 401


def test_write_then_search_with_score_breakdown(client):
    _, h = new_tenant(client, "a")
    r = turn(client, h, "My home city is Lisbon.", 0)
    assert r.status_code == 200 and r.json()["ops"][0]["op"] == "insert" and r.json()["model_simulated"] is True
    assert turn(client, h, "Update: my home city is now Porto.", 1, day=3).json()["ops"][0]["op"] == "supersede"
    res = client.post("/v1/memory/search", headers=h, json={"user_id": "u1", "query": "What is my home city?", "now": T0 + 5 * 86400, "session_id": "s3"}).json()
    top = res["results"][0]
    assert top["value"] == "Porto" and set(top["breakdown"]["weighted"]) == {"relevance", "recency", "importance"}
    assert len(res["working_window"]) == 1
    hist = client.get(f"/v1/facts/{top['id']}/history", headers=h).json()
    assert [v["value"] for v in hist["versions"]] == ["Lisbon", "Porto"]
    old = client.post("/v1/memory/search", headers=h, json={"user_id": "u1", "query": "What is my home city?", "as_of": T0 + 86400}).json()
    assert old["results"][0]["value"] == "Lisbon"


def test_idempotency_key_header_and_requirement(client):
    _, h = new_tenant(client, "a")
    body = {"user_id": "u1", "session_id": "s", "role": "user", "text": "My diet is vegan."}
    assert client.post("/v1/memory/turns", headers=h, json=body).status_code == 400
    r1 = client.post("/v1/memory/turns", headers={**h, "Idempotency-Key": "abc"}, json=body).json()
    r2 = client.post("/v1/memory/turns", headers={**h, "Idempotency-Key": "abc"}, json=body).json()
    assert (r1["deduplicated"], r2["deduplicated"], r1["episode_id"] == r2["episode_id"]) == (False, True, True)
    assert client.get("/v1/usage", headers=h).json()["episodic"]["rows"] == 1


def test_validation_errors(client):
    _, h = new_tenant(client, "a")
    assert turn(client, h, "", 0).status_code == 422
    bad = {"user_id": "u1", "session_id": "s", "role": "wizard", "text": "x", "turn_index": 0}
    assert client.post("/v1/memory/turns", headers=h, json=bad).status_code == 422
    assert client.post("/v1/memory/search", headers=h, json={"user_id": "u1", "query": "q", "k": 0}).status_code == 422


def test_cross_tenant_reads_return_404_or_nothing(client):
    _, ha = new_tenant(client, "a")
    _, hb = new_tenant(client, "b")
    ra = turn(client, ha, "My badge code is BDG-AAAAAA.", 0).json()
    turn(client, ha, "My badge code is BDG-CCCCCC.", 1)  # opens a contradiction in tenant a
    turn(client, hb, "My badge code is BDG-BBBBBB.", 0)
    fid, eid = ra["ops"][0]["fact_id"], ra["episode_id"]
    cid = client.get("/v1/contradictions?user_id=u1", headers=ha).json()["contradictions"][0]["id"]
    for path in (f"/v1/facts/{fid}", f"/v1/facts/{fid}/history", f"/v1/episodes/{eid}"):
        assert client.get(path, headers=ha).status_code == 200
        r = client.get(path, headers=hb)
        assert r.status_code == 404 and "BDG-AAAAAA" not in r.text
    assert client.post(f"/v1/contradictions/{cid}/resolve", headers=hb, json={"keep": "incoming"}).status_code == 404
    assert client.get("/v1/contradictions?user_id=u1", headers=ha).json()["contradictions"][0]["status"] == "open"
    # same user id, other tenant's key, plus tenant fields the API does not have
    r = client.post("/v1/memory/search?tenant_id=x", headers={**hb, "X-Tenant-Id": "x"}, json={"user_id": "u1", "query": "badge code", "k": 20, "include_history": True, "tenant_id": "x"})
    assert "BDG-BBBBBB" in r.text and "BDG-AAAAAA" not in r.text and "BDG-CCCCCC" not in r.text
    for path in ("/v1/facts?user_id=u1", "/v1/entities?user_id=u1", "/v1/sessions/s0/window?user_id=u1", "/v1/contradictions?user_id=u1"):
        assert "AAAAAA" not in client.get(path, headers=hb).text
    # a missing id and another tenant's id are indistinguishable
    assert client.get("/v1/facts/f_doesnotexist", headers=hb).json() == client.get(f"/v1/facts/{fid}", headers=hb).json()


def test_budget_exhausted_returns_507_and_writes_nothing(client):
    tid, h = new_tenant(client, "a")
    assert turn(client, h, "My home city is Lisbon.", 0).status_code == 200
    assert turn(client, h, "My diet is vegan.", 1).status_code == 200
    assert client.put(f"/v1/admin/tenants/{tid}/budget", headers=ADMIN, json={"budget_bytes": 1500}).status_code == 200
    before = client.get("/v1/usage", headers=h).json()
    r = turn(client, h, "My pet name is Mochi.", 2)
    assert r.status_code == 507 and r.json()["detail"]["code"] == "budget_exhausted"
    after = client.get("/v1/usage", headers=h).json()
    assert after["semantic"] == before["semantic"] and after["used_bytes"] <= before["used_bytes"]
    assert "Mochi" not in client.get("/v1/facts?user_id=u1", headers=h).text


def test_contradiction_listing_resolution_and_maintenance_endpoints(client):
    _, h = new_tenant(client, "a")
    turn(client, h, "My employer is Onyx Biotech.", 0, day=0)
    turn(client, h, "My employer is Maple Systems.", 1, day=1)
    turn(client, h, "A recent note.", 2, day=40)
    (c,) = client.get("/v1/contradictions?user_id=u1&status=open", headers=h).json()["contradictions"]
    done = client.post(f"/v1/contradictions/{c['id']}/resolve", headers=h, json={"keep": "existing"}).json()
    assert done["resolution"] == "kept_existing"
    out = client.post("/v1/maintenance/consolidate", headers=h, json={"now": T0 + 41 * 86400}).json()
    assert out["sessions"] == 2
    assert "decayed_episodes" in client.post("/v1/maintenance/forget", headers=h, json={"now": T0 + 41 * 86400}).json()
    assert client.post("/v1/admin/maintenance", headers=ADMIN, json={"now": T0 + 41 * 86400}).status_code == 200
    assert client.delete("/v1/users/u1", headers=h).json()["rows_deleted"] > 0
    assert client.get("/v1/usage", headers=h).json()["used_bytes"] == 0


def test_ui_is_served_at_root(client):
    r = client.get("/")
    assert r.status_code == 200 and "<html" in r.text.lower()
    assert client.get("/data/results.json").status_code == 200

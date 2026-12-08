from __future__ import annotations

import pytest

from agent_memory.forgetting import BudgetExhausted, retention
from agent_memory.llm import ScriptedClient
from agent_memory.service import NotFound
from tests.conftest import DAY, T0, Harness


def test_retention_formula():
    assert retention(0.6, 0, 0, 45) == pytest.approx(0.6)
    assert retention(0.6, 45 * DAY, 0, 45) == pytest.approx(0.3)
    assert retention(0.6, 45 * DAY, 5, 45) > retention(0.6, 45 * DAY, 0, 45)


def test_decay_pass_removes_old_low_importance_episodes_only(h):
    old_chat = h.say("Just chatting about release checklists.", day=0)
    old_fact = h.say("My home city is Lisbon.", day=0)
    new_chat = h.say("Another note about retrospectives.", day=395)
    out = h.svc.forget(h.tenant, now=T0 + 400 * DAY)
    assert out["decayed_episodes"] == 2
    with pytest.raises(NotFound):
        h.svc.get_episode(h.tenant, old_chat["episode_id"])  # unreferenced: deleted
    tomb = h.svc.get_episode(h.tenant, old_fact["episode_id"])  # cited by a fact: tombstone
    assert tomb["state"] == "forgotten" and tomb["text"] == "" and tomb["bytes"] == 0
    assert h.svc.get_episode(h.tenant, new_chat["episode_id"])["state"] == "active"
    assert h.current("home city") == ["Lisbon"]
    u = h.svc.usage(h.tenant)
    assert u["used_bytes"] == u["recomputed_bytes"]


def test_budget_never_exceeded_and_low_retention_goes_first(make_harness):
    h = make_harness()
    h.svc.set_budget(h.tenant, 9000)
    h.say("My home city is Lisbon.", day=0)
    first = None
    for i in range(30):
        r = h.say(f"Filler message number {i} about meeting agendas.", day=1 + i)
        first = first or r
        assert r["used_bytes"] <= 9000
    assert h.current("home city") == ["Lisbon"]  # current facts are protected
    with pytest.raises(NotFound):
        h.svc.get_episode(h.tenant, first["episode_id"])
    u = h.svc.usage(h.tenant)
    assert u["used_bytes"] == u["recomputed_bytes"] <= 9000


def test_budget_evicts_history_before_rejecting(make_harness):
    h = make_harness()
    for i, v in enumerate(["Lisbon", "Porto", "Madrid", "Lyon"]):
        h.say(f"Update: my home city is now {v}." if i else f"My home city is {v}.", day=i)
    assert len(h.facts()) == 4
    h.svc.set_budget(h.tenant, 2400)
    r = h.say("Short note.", day=10)
    assert r["evicted"]["history_evicted"] >= 1
    assert h.current("home city") == ["Lyon"]


def test_exhausted_budget_rejects_write_and_leaves_nothing_behind(make_harness):
    h = make_harness()
    h.say("My home city is Lisbon.", day=0)
    h.say("My diet is vegan.", day=0)
    h.svc.set_budget(h.tenant, 1500)  # less than the two current facts need
    before = h.svc.dump(h.tenant)
    with pytest.raises(BudgetExhausted):
        h.say("My pet name is Mochi.", day=1)
    assert h.svc.dump(h.tenant) == before


def test_consolidation_compacts_old_sessions_and_keeps_facts(h):
    for i in range(6):
        h.say(f"Filler message {i} about meeting agendas.", day=0, session="old")
    h.say("My home city is Lisbon.", day=0, session="old")
    h.say("Recent note.", day=40, session="new")
    before = h.svc.usage(h.tenant)["used_bytes"]
    out = h.svc.consolidate(h.tenant, now=T0 + 41 * DAY)
    assert out["sessions"] == 1 and out["episodes_compacted"] == 7 and out["bytes_after"] < out["bytes_before"]
    u = h.svc.usage(h.tenant)
    assert u["used_bytes"] == u["recomputed_bytes"] < before
    assert u["episodic"]["summaries"] == 1 and u["episodic"]["tombstones"] == 7
    assert h.current("home city") == ["Lisbon"]
    res = h.ask("What is my home city?", day=41)
    assert res["results"][0]["value"] == "Lisbon"
    assert any(r.get("kind") == "summary" for r in h.ask("summary of session", day=41, k=10)["results"])


def test_consolidation_is_idempotent_and_skips_recent_and_latest_sessions(h):
    h.say("My home city is Lisbon.", day=0, session="a")
    h.say("My diet is vegan.", day=30, session="b")
    h.say("Recent note.", day=40, session="c")
    assert h.svc.consolidate(h.tenant, now=T0 + 41 * DAY)["sessions"] == 1  # only "a" is older than 14 days
    dump = h.svc.dump(h.tenant)
    assert h.svc.consolidate(h.tenant, now=T0 + 41 * DAY)["sessions"] == 0
    assert h.svc.dump(h.tenant) == dump
    assert h.svc.consolidate(h.tenant, now=T0 + 400 * DAY)["sessions"] == 1  # "b"; "c" is the latest session


def test_consolidation_recovers_fact_missed_at_write_time(tmp_path):
    class MissOnTurn(ScriptedClient):
        """Drops everything in turn-level extraction, nothing in session summarisation."""

        def _noisy(self, facts, salt, text, scale=1.0):
            return [] if salt == "extract" else super()._noisy(facts, salt, text, scale)

    h = Harness(tmp_path, llm=MissOnTurn())
    h.say("My home city is Lisbon.", day=0, session="a")
    h.say("Recent note.", day=40, session="b")
    assert h.facts() == []
    out = h.svc.consolidate(h.tenant, now=T0 + 41 * DAY)
    assert out["facts_recovered"] == 1
    (f,) = h.facts()
    assert (f["value"], f["origin"], f["valid_from"] < T0 + DAY) == ("Lisbon", "consolidation", True)


def test_consolidation_does_not_resurrect_superseded_value(h):
    h.say("My home city is Lisbon.", day=0, session="a")
    h.say("Update: my home city is now Porto.", day=20, session="b")
    h.say("Recent note.", day=40, session="c")
    h.svc.consolidate(h.tenant, now=T0 + 41 * DAY)
    assert h.current("home city") == ["Porto"]
    assert sorted(f["status"] for f in h.facts()) == ["current", "superseded"]
    assert h.svc.list_contradictions(h.tenant, "u1") == []


def test_failed_summary_leaves_session_untouched(tmp_path):
    h = Harness(tmp_path, llm=ScriptedClient(error_rate=1.0))
    h.say("My home city is Lisbon.", day=0, session="a")
    h.say("Recent note.", day=40, session="b")
    dump = h.svc.dump(h.tenant)
    assert h.svc.consolidate(h.tenant, now=T0 + 41 * DAY)["summaries_failed"] == 1
    assert h.svc.dump(h.tenant) == dump


def test_consolidation_does_not_reraise_a_resolved_contradiction(h):
    h.say("My employer is Onyx Biotech.", day=0, session="a")
    r = h.say("My employer is Maple Systems.", day=1, session="b")
    h.say("Recent note.", day=40, session="c")
    h.svc.resolve_contradiction(h.tenant, r["ops"][0]["contradiction_id"], "existing")
    h.svc.consolidate(h.tenant, now=T0 + 41 * DAY)
    assert [f["value"] for f in h.facts()] == ["Onyx Biotech"]
    assert [c["status"] for c in h.svc.list_contradictions(h.tenant, "u1")] == ["resolved"]


def test_consolidation_does_not_turn_a_dropped_conflicting_claim_into_history(h):
    h.say("My employer is Onyx Biotech.", day=0, session="a")
    h.say("My employer is Maple Systems.", day=1, session="b")  # flagged
    h.say("Update: my employer is now Ember Foods.", day=2, session="c")  # real change; claim dropped
    h.say("Recent note.", day=40, session="d")
    h.svc.consolidate(h.tenant, now=T0 + 41 * DAY)
    assert {f["value"]: f["status"] for f in h.facts()} == {"Onyx Biotech": "superseded", "Ember Foods": "current"}


def test_claim_repeated_after_rejection_is_flagged_again(h):
    h.say("My employer is Onyx Biotech.", day=0)
    r = h.say("My employer is Maple Systems.", day=1)
    h.svc.resolve_contradiction(h.tenant, r["ops"][0]["contradiction_id"], "existing")
    r2 = h.say("My employer is Maple Systems.", day=2)
    assert r2["ops"][0]["op"] == "contradiction"
    assert sorted(c["status"] for c in h.svc.list_contradictions(h.tenant, "u1")) == ["open", "resolved"]

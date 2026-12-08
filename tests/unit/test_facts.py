from __future__ import annotations

from tests.conftest import DAY, T0


def op(r):
    return r["ops"][0]["op"]


def test_newer_fact_supersedes_and_old_one_is_kept_as_history(h):
    h.say("My home city is Lisbon.", day=0)
    r = h.say("I've changed my home city to Porto.", day=5)
    assert op(r) == "supersede" and r["ops"][0]["previous_value"] == "Lisbon"
    assert h.current("home city") == ["Porto"]
    hist = h.svc.fact_history(h.tenant, r["ops"][0]["fact_id"])["versions"]
    assert [(v["value"], v["status"]) for v in hist] == [("Lisbon", "superseded"), ("Porto", "current")]
    assert hist[0]["valid_to"] == hist[1]["valid_from"] and hist[0]["superseded_by"] == hist[1]["id"]


def test_three_versions_form_a_chain(h):
    h.say("My diet is keto.", day=0)
    h.say("Update: my diet is now vegan.", day=3)
    r = h.say("My diet is now paleo, it used to be vegan.", day=9)
    hist = h.svc.fact_history(h.tenant, r["ops"][0]["fact_id"])["versions"]
    assert [v["value"] for v in hist] == ["keto", "vegan", "paleo"]
    assert [v["status"] for v in hist] == ["superseded", "superseded", "current"]


def test_correction_marks_old_value_retracted(h):
    h.say("My manager is Farid Haddad.", day=0)
    r = h.say("Correction: my manager is Aiko Tanabe, not Farid Haddad.", day=1)
    assert r["ops"][0]["previous_status"] == "retracted"
    assert {f["value"]: f["status"] for f in h.facts()} == {"Farid Haddad": "retracted", "Aiko Tanabe": "current"}


def test_same_value_reinforces_without_new_version(h):
    h.say("My pet name is Mochi.", day=0)
    r = h.say("Reminder that my pet name is MOCHI.", day=4)
    assert op(r) == "reinforce"
    (f,) = h.facts()
    assert f["confirmations"] == 2 and f["importance"] > 0.7


def test_uncued_conflict_is_flagged_and_does_not_overwrite(h):
    h.say("My employer is Onyx Biotech.", day=0)
    r = h.say("My employer is Maple Systems.", day=6)
    assert op(r) == "contradiction" and r["ops"][0]["existing_value"] == "Onyx Biotech"
    assert h.current("employer") == ["Onyx Biotech"]
    (c,) = h.svc.list_contradictions(h.tenant, "u1", "open")
    assert (c["existing_value"], c["incoming_value"], c["occurrences"]) == ("Onyx Biotech", "Maple Systems", 1)
    assert {f["value"]: f["status"] for f in h.facts()}["Maple Systems"] == "contested"


def test_repeated_conflicting_claim_does_not_add_rows(h):
    h.say("My employer is Onyx Biotech.", day=0)
    h.say("My employer is Maple Systems.", day=1)
    r = h.say("As I said, my employer is Maple Systems.", day=2)
    assert op(r) == "contradiction_repeat"
    assert len(h.facts()) == 2
    (c,) = h.svc.list_contradictions(h.tenant, "u1")
    assert c["occurrences"] == 2


def test_cued_update_to_contested_value_resolves_the_contradiction(h):
    h.say("My employer is Onyx Biotech.", day=0)
    h.say("My employer is Maple Systems.", day=1)
    h.say("I've changed my employer to Maple Systems.", day=2)
    assert h.current("employer") == ["Maple Systems"]
    (c,) = h.svc.list_contradictions(h.tenant, "u1")
    assert (c["status"], c["resolution"]) == ("resolved", "confirmed_by_update")
    assert sorted(f["status"] for f in h.facts()) == ["current", "superseded"]


def test_manual_resolution_keep_incoming_and_keep_existing(h):
    h.say("My diet is keto.", day=0)
    r = h.say("My diet is vegan.", day=1)
    h.svc.resolve_contradiction(h.tenant, r["ops"][0]["contradiction_id"], "incoming", now=T0 + 2 * DAY)
    assert h.current("diet") == ["vegan"]
    assert {f["value"]: f["status"] for f in h.facts()}["keto"] == "retracted"
    r = h.say("My diet is paleo.", day=3)
    h.svc.resolve_contradiction(h.tenant, r["ops"][0]["contradiction_id"], "existing")
    assert h.current("diet") == ["vegan"] and "paleo" not in [f["value"] for f in h.facts()]


def test_many_valued_attribute_accumulates_without_contradiction(h):
    h.say("One of my hobbies is chess.", day=0)
    r = h.say("Add rowing to my hobbies.", day=1)
    assert op(r) == "add_value"
    assert sorted(h.current("hobby")) == ["chess", "rowing"]
    assert h.svc.list_contradictions(h.tenant, "u1") == []


def test_same_attribute_on_different_entities_does_not_conflict(h):
    h.say("My home city is Lisbon.")
    r = h.say("Dana Whitfield's home city is Lyon.")
    assert op(r) == "insert"
    assert h.svc.list_contradictions(h.tenant, "u1") == []


def test_late_arriving_older_statement_is_backfilled_as_history(h):
    h.say("I've changed my home city to Porto.", day=10)
    r = h.say("My home city is Lisbon.", day=2)  # written later, but about an earlier time
    assert op(r) == "backfill_history"
    assert h.current("home city") == ["Porto"]
    old = [f for f in h.facts() if f["value"] == "Lisbon"][0]
    assert old["status"] == "superseded" and old["valid_to"] > old["valid_from"]
    assert h.svc.list_contradictions(h.tenant, "u1") == []


def test_history_cap_bounds_stored_versions(make_harness):
    h = make_harness(history_cap=3)
    vals = ["Lisbon", "Porto", "Madrid", "Lyon", "Turin", "Graz", "Leeds", "Cork"]
    h.say(f"My home city is {vals[0]}.", day=0)
    for i, v in enumerate(vals[1:], 1):
        h.say(f"Update: my home city is now {v}.", day=i)
    statuses = [f["status"] for f in h.facts()]
    assert statuses.count("current") == 1 and statuses.count("superseded") == 3
    assert h.current("home city") == ["Cork"]


def test_superseded_source_episode_is_marked_stale(h):
    r1 = h.say("My home city is Lisbon.", day=0)
    h.say("Update: my home city is now Porto.", day=1)
    assert h.svc.get_episode(h.tenant, r1["episode_id"])["state"] == "stale"


def test_usage_counter_matches_recomputed_bytes_after_mixed_writes(h):
    for i, t in enumerate([
        "My home city is Lisbon.", "Update: my home city is now Porto.", "My home city is Graz.",
        "I've changed my home city to Graz.", "One of my hobbies is chess.", "Just chatting about nothing.",
    ]):
        h.say(t, day=i)
    u = h.svc.usage(h.tenant)
    assert u["used_bytes"] == u["recomputed_bytes"] > 0

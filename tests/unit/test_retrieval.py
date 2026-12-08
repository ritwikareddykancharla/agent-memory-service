from __future__ import annotations

import pytest

from tests.conftest import DAY, T0


def texts(res):
    return [r["text"] for r in res["results"]]


def test_current_fact_ranks_first_and_old_version_is_hidden(h):
    h.say("My home city is Lisbon.", day=0)
    h.say("Update: my home city is now Porto.", day=5)
    res = h.ask("What is my home city?", day=10)
    assert res["results"][0]["value"] == "Porto" and res["results"][0]["status"] == "current"
    assert not any("Lisbon" in t for t in texts(res))


def test_include_history_returns_old_version(h):
    h.say("My home city is Lisbon.", day=0)
    h.say("Update: my home city is now Porto.", day=5)
    res = h.ask("What is my home city?", day=10, include_history=True, k=10)
    statuses = {r["value"]: r["status"] for r in res["results"] if r["store"] == "semantic"}
    assert statuses == {"Porto": "current", "Lisbon": "superseded"}


def test_as_of_returns_version_valid_at_that_time(h):
    h.say("My home city is Lisbon.", day=0)
    h.say("Update: my home city is now Porto.", day=5)
    res = h.ask("What is my home city?", as_of=T0 + 2 * DAY)
    assert res["results"][0]["value"] == "Lisbon"
    assert not any("Porto" in t for t in texts(res))
    res = h.ask("What is my home city?", as_of=T0 + 7 * DAY)
    assert res["results"][0]["value"] == "Porto"


def test_score_is_the_weighted_sum_shown_in_the_breakdown(h):
    h.say("My home city is Lisbon.", day=0)
    h.say("Let's talk about release checklists.", day=1)
    for r in h.ask("What is my home city?", day=3)["results"]:
        b = r["breakdown"]
        assert r["score"] == pytest.approx(b["contested_penalty"] * sum(b["weighted"].values()), abs=2e-4)
        assert b["relevance"] == pytest.approx(0.7 * b["cosine"] + 0.3 * b["entity_match"], abs=2e-4)


def test_recency_decays_with_half_life(h):
    h.say("My home city is Lisbon.", day=0)
    near = h.ask("What is my home city?", day=0.5)["results"][0]["breakdown"]["recency"]
    far = h.ask("What is my home city?", day=30)["results"][0]["breakdown"]["recency"]
    assert near > 0.98 and far == pytest.approx(0.5, abs=0.01)


def test_weights_override_changes_ranking(h):
    h.say("My home city is Lisbon.", day=0)
    h.say("Remind me how exponential backoff works.", day=29)
    by_rel = h.ask("What is my home city?", day=30, weights={"relevance": 1.0, "recency": 0.0, "importance": 0.0})
    by_rec = h.ask("What is my home city?", day=30, weights={"relevance": 0.0, "recency": 1.0, "importance": 0.0})
    assert "Lisbon" in by_rel["results"][0]["text"]
    assert "backoff" in by_rec["results"][0]["text"]


def test_entity_link_separates_same_attribute_on_two_entities(h):
    h.say("My home city is Lisbon.", day=0)
    h.say("Dana Whitfield's home city is Lyon.", day=0)
    assert h.ask("What is my home city?")["results"][0]["value"] == "Lisbon"
    assert h.ask("What is Whitfield's home city?")["results"][0]["value"] == "Lyon"


def test_contested_claim_is_flagged_and_ranked_below_current_value(h):
    h.say("My employer is Onyx Biotech.", day=0)
    h.say("My employer is Maple Systems.", day=20)
    res = h.ask("What is my employer?", day=21, k=5)
    top = res["results"][0]
    assert top["value"] == "Onyx Biotech" and top["open_contradictions"]
    contested = [r for r in res["results"] if r["status"] == "contested"]
    assert contested and all(r["breakdown"]["contested_penalty"] == 0.6 for r in contested)


def test_source_episode_is_not_repeated_next_to_its_fact(h):
    r = h.say("My home city is Lisbon.", day=0)
    ids = [x["id"] for x in h.ask("What is my home city?", k=10)["results"]]
    assert r["episode_id"] not in ids


def test_store_filter(h):
    h.say("My home city is Lisbon.", day=0)
    h.say("Just chatting about release checklists.", day=0)
    assert {r["store"] for r in h.ask("home city", stores=("episodic",), k=10)["results"]} == {"episodic"}
    assert {r["store"] for r in h.ask("home city", stores=("semantic",), k=10)["results"]} == {"semantic"}


def test_short_term_window_is_bounded_and_per_session(make_harness):
    h = make_harness(window_turns=4)
    for i in range(10):
        h.say(f"message {i}", session="a")
    h.say("other session", session="b")
    win = h.svc.window(h.tenant, "u1", "a")
    assert [w["text"] for w in win] == [f"message {i}" for i in range(6, 10)]
    assert len(h.svc.window(h.tenant, "u1", "b")) == 1
    assert "working_window" in h.ask("message", session_id="a")


def test_search_for_unknown_user_is_empty(h):
    h.say("My home city is Lisbon.")
    assert h.ask("What is my home city?", user="nobody")["results"] == []

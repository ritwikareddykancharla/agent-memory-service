from __future__ import annotations


def ops(r):
    return [(o["op"], o["resolution"], o["entity"]) for o in r["ops"]]


def entity_count(h):
    return len([e for e in h.svc.list_entities(h.tenant, "u1") if e["kind"] == "other"])


def test_same_entity_written_four_ways_is_one_record(h):
    h.say("Dr. Elena Okafor's office location is Porto.")
    r2 = h.say("Okafor's role is staff engineer.")
    r3 = h.say("Elena Okafor's birthday month is March.")
    r4 = h.say("My colleague Elena's phone model is Pixel 9.")
    assert [o["resolution"] for r in (r2, r3, r4) for o in r["ops"]] == ["token_subset", "exact_alias", "token_subset"]  # title is stripped, so the third is exact
    assert entity_count(h) == 1
    assert len({f["entity_id"] for f in h.facts()}) == 1


def test_acronym_and_corporate_suffix(h):
    h.say("Northwind Logistics Group Inc.'s headquarters is Leeds.")
    r = h.say("NLG's account tier is Gold.")
    assert r["ops"][0]["resolution"] == "acronym"
    r = h.say("Northwind Logistics Group's renewal month is June.")
    assert r["ops"][0]["resolution"] == "exact_alias"  # suffix stripped by normalisation
    assert entity_count(h) == 1


def test_typo_resolves_by_fuzzy_match(h):
    h.say("Brightwater Dynamics Alliance's support plan is basic support.")
    r = h.say("Brightwter Dynamics Alliance's account tier is Silver.")
    assert r["ops"][0]["resolution"] == "fuzzy"
    assert entity_count(h) == 1


def test_people_sharing_a_first_name_stay_separate(h):
    h.say("Dana Whitfield's office location is Porto.")
    r = h.say("Dana Okoye's office location is Lyon.")
    assert r["ops"][0]["resolution"] == "new" and r["ops"][0]["op"] == "insert"
    assert entity_count(h) == 2
    r = h.say("Okoye's role is data analyst.")
    assert r["ops"][0]["entity"] == "Dana Okoye"


def test_ambiguous_mention_goes_to_most_recently_mentioned_and_says_so(h):
    h.say("Dana Whitfield's office location is Porto.", day=0)
    h.say("Dana Okoye's office location is Lyon.", day=1)
    r = h.say("Dana's role is data analyst.", day=2)
    assert r["ops"][0]["resolution"] == "token_subset_ambiguous"
    assert r["ops"][0]["entity"] == "Dana Okoye"


def test_longer_mention_becomes_canonical_name(h):
    h.say("Okafor's office location is Porto.")
    h.say("Elena Okafor's role is staff engineer.")
    names = [e["canonical_name"] for e in h.svc.list_entities(h.tenant, "u1") if e["kind"] == "other"]
    assert names == ["Elena Okafor"]


def test_first_person_maps_to_one_self_entity(h):
    h.say("My home city is Lisbon.")
    h.say("My diet is vegan.")
    selfs = [e for e in h.svc.list_entities(h.tenant, "u1") if e["kind"] == "self"]
    assert len(selfs) == 1 and len({f["entity_id"] for f in h.facts()}) == 1


def test_entities_are_scoped_per_user(h):
    h.say("Elena Okafor's office location is Porto.", user="u1")
    r = h.say("Okafor's office location is Lyon.", user="u2")
    assert r["ops"][0]["resolution"] == "new" and r["ops"][0]["op"] == "insert"


def test_query_linking_prefers_named_entity_over_first_person(h):
    h.say("My home city is Lisbon.")
    h.say("Dana Whitfield's home city is Lyon.")
    links = h.ask("What is my colleague Whitfield's home city?")["linked_entities"]
    assert [link["canonical"] for link in links] == ["Dana Whitfield"]
    links = h.ask("What is my home city?")["linked_entities"]
    assert [link["method"] for link in links] == ["self"]


def test_query_linking_does_not_create_entities(h):
    h.say("My home city is Lisbon.")
    before = len(h.svc.list_entities(h.tenant, "u1"))
    h.ask("What is Zebulon Quux's home city?")
    assert len(h.svc.list_entities(h.tenant, "u1")) == before


def test_full_name_merges_separate_first_name_and_surname_records(h):
    h.say("Elena's office location is Porto.", day=0)
    h.say("Okafor's role is staff engineer.", day=1)
    assert entity_count(h) == 2
    r = h.say("Elena Okafor's birthday month is March.", day=2)
    assert r["ops"][0]["resolution"] == "token_subset_merged"
    assert entity_count(h) == 1
    assert len({f["entity_id"] for f in h.facts()}) == 1


def test_full_name_merges_acronym_and_short_name_records(h):
    h.say("RHW's account tier is Gold.", day=0)
    h.say("Ravenscar's headquarters is Leeds.", day=1)
    r = h.say("Ravenscar Holdings Works Inc.'s renewal month is June.", day=2)
    assert r["ops"][0]["resolution"] == "acronym_merged"
    assert entity_count(h) == 1


def test_merge_keeps_later_value_current_when_both_records_had_one(h):
    h.say("Elena's office location is Porto.", day=0)
    h.say("Okafor's office location is Lyon.", day=1)
    h.say("Elena Okafor's role is staff engineer.", day=2)
    assert h.current("office location") == ["Lyon"]
    old = [f for f in h.facts() if f["value"] == "Porto"][0]
    assert old["status"] == "superseded" and old["valid_to"] is not None

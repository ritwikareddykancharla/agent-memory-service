from __future__ import annotations

import json

import numpy as np

from agent_memory.embedding import HashingEmbedder, from_blob, to_blob
from agent_memory.extraction import extract_facts, summarise_session
from agent_memory.llm import ScriptedClient, rule_extract


def test_hashing_embedder_is_deterministic_and_normalised():
    e = HashingEmbedder(256)
    a, b = e.embed("My home city is Lisbon"), e.embed("My home city is Lisbon")
    assert np.array_equal(a, b)
    assert abs(float(np.linalg.norm(a)) - 1.0) < 1e-5
    assert a.shape == (256,) and a.dtype == np.float32
    assert np.array_equal(from_blob(to_blob(a)), a)


def test_hashing_embedder_scores_shared_words_higher():
    e = HashingEmbedder(256)
    q = e.embed("What is my home city?")
    assert float(q @ e.embed("my home city Porto")) > float(q @ e.embed("retry with exponential backoff"))


def test_hashing_embedder_empty_text_is_zero_vector():
    assert float(np.linalg.norm(HashingEmbedder(64).embed("the of and"))) == 0.0


def test_rule_extract_statement_forms():
    cases = {
        "My home city is Lisbon.": ("self", "home city", "Lisbon", "assert"),
        "For the record, Dr. Elena Okafor's office location is Porto.": ("Dr Elena Okafor", "office location", "Porto", "assert"),
        "I've changed my employer to Onyx Biotech.": ("self", "employer", "Onyx Biotech", "update"),
        "Update: my diet is now vegan.": ("self", "diet", "vegan", "update"),
        "My laptop model is now XPS 15, it used to be Gram 16.": ("self", "laptop model", "XPS 15", "update"),
        "NLG's account tier has changed to Gold.": ("NLG", "account tier", "Gold", "update"),
        "Correction: my manager is Aiko Tanabe, not Farid Haddad.": ("self", "manager", "Aiko Tanabe", "correction"),
        "My colleague Dana Whitfield's home city is Lyon.": ("My colleague Dana Whitfield", "home city", "Lyon", "assert"),
    }
    for text, (ent, attr, val, cue) in cases.items():
        (f,) = rule_extract(text)
        assert (f["entity"], f["attribute"], f["value"], f["cue"]) == (ent, attr, val, cue), text


def test_rule_extract_ignores_non_assertions():
    for text in [
        "If my home city were Paris, things would be different.",
        "Is my home city Lisbon?",
        "A podcast guest said their home city was Turin for years.",
        "Years ago my home city was Graz, long before any of this.",
        "Someone asked me whether Lyon would make a good home city.",
        "Can you help me draft an agenda?",
    ]:
        assert rule_extract(text) == [], text


def test_rule_extract_many_valued():
    (f,) = rule_extract("Add rowing to my hobbies.")
    assert f["cardinality"] == "many" and f["value"] == "rowing"


def test_extraction_skips_assistant_turns_without_calling_model():
    llm = ScriptedClient()
    facts, status, resp = extract_facts(llm, "Got it, your home city is Lisbon.", "assistant")
    assert (facts, status, resp, llm.calls) == ([], "skipped", None, 0)


def test_scripted_noise_is_seeded_and_order_independent():
    texts = [f"My pet name is Pet{i}." for i in range(300)]
    a = ScriptedClient(seed=3, miss_rate=0.2, wrong_rate=0.1)
    b = ScriptedClient(seed=3, miss_rate=0.2, wrong_rate=0.1)
    out_a = [len(extract_facts(a, t, "user")[0]) for t in texts]
    out_b = [len(extract_facts(b, t, "user")[0]) for t in reversed(texts)][::-1]
    assert out_a == out_b
    missed = out_a.count(0) / len(texts)
    assert 0.15 < missed < 0.45  # single-word values: a "wrong" draw is also a drop


def test_scripted_wrong_value_swaps_old_and_new():
    llm = ScriptedClient(seed=1, miss_rate=0.0, wrong_rate=1.0)
    facts, _, _ = extract_facts(llm, "My diet is now vegan, it used to be keto.", "user")
    assert facts[0].value == "keto"


def test_malformed_model_output_degrades_to_failed_status():
    llm = ScriptedClient(error_rate=1.0)
    facts, status, _ = extract_facts(llm, "My home city is Lisbon.", "user")
    assert facts == [] and status == "failed"
    summary, facts, _ = summarise_session(llm, "s0", [(0, "user", "My home city is Lisbon.")])
    assert summary is None


def test_scripted_response_is_marked_simulated():
    resp = ScriptedClient().complete("sys", "TASK: extract_facts\n<turn>\nMy diet is vegan.\n</turn>")
    assert resp.simulated and json.loads(resp.text)["facts"][0]["value"] == "vegan"

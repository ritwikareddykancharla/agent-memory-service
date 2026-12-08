from __future__ import annotations

import hashlib
import json

from agent_memory.llm import rule_extract
from agent_memory.textnorm import mentions_value
from bench.generate_dataset import OUT_DIR, SEED, generate, load


def test_checked_in_dataset_matches_generator_and_manifest():
    manifest = json.loads((OUT_DIR / "manifest.json").read_text())
    convs = generate(SEED, n_tenants=2, users_per_tenant=10)
    checked_in = load()
    assert manifest["seed"] == SEED and manifest["conversations"] == len(checked_in) >= 500
    assert convs == checked_in[: len(convs)]  # same seed -> same conversations
    raw = "".join(json.dumps(c, separators=(",", ":"), sort_keys=True) + "\n" for c in checked_in).encode()
    assert hashlib.sha256(raw).hexdigest() == manifest["sha256_uncompressed"]


def test_dataset_ground_truth_is_consistent():
    for conv in load()[:60]:
        turns = conv["turns"]
        assert len({t["session"] for t in turns}) >= 5
        for q in conv["questions"]:
            ev = turns[q["evidence_turn"]]
            assert mentions_value(ev["text"], q["expected"])
            assert q["distance_turns"] == len(turns) - q["evidence_turn"] >= 1
            assert q["expected"] not in q["stale"]
        for c in conv["contradictions"]:
            assert turns[c["turn"]]["kind"] == "contradiction"
        for t in turns:
            got = rule_extract(t["text"]) if t["role"] == "user" else []
            if t["kind"] in ("distractor", "chitchat"):
                assert got == [], t["text"]
            elif t["role"] == "user":
                assert got and got[0]["value"].lower() == t["value"].lower(), t["text"]

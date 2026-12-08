"""Small slice of the benchmark as a regression test for the headline behaviours."""

from __future__ import annotations

from pathlib import Path

from agent_memory.baseline import NaiveVectorMemory, SlidingWindowMemory
from agent_memory.embedding import HashingEmbedder
from bench.common import (
    aggregate,
    ask_baseline,
    ask_service,
    bucket,
    idem_key,
    make_service,
    score_question,
    turn_write,
)
from bench.generate_dataset import load


def test_service_beats_both_baselines_on_twenty_conversations(tmp_path: Path):
    convs = load()[:20]
    svc = make_service(tmp_path / "e2e.db")
    win, vec = SlidingWindowMemory(20), NaiveVectorMemory(HashingEmbedder(256))
    rows = {"svc": [], "win": [], "vec": []}
    flagged, truth = set(), set()
    for conv in convs:
        if conv["tenant"] not in svc.tenant_ids():
            svc.create_tenant(conv["tenant"], tenant_id=conv["tenant"])
        truth |= {(conv["conv_id"], c["turn"]) for c in conv["contradictions"]}
        for t in conv["turns"]:
            r = svc.write_turn(conv["tenant"], turn_write(conv, t), idem_key(conv, t))
            if any(o["op"].startswith("contradiction") for o in r["ops"]):
                flagged.add((conv["conv_id"], t["i"]))
            win.write(conv["tenant"], conv["user_id"], t["role"], t["text"], t["ts"])
            vec.write(conv["tenant"], conv["user_id"], t["role"], t["text"], t["ts"])
    for conv in convs:
        for q in conv["questions"]:
            base = {**q, "bucket": bucket(q["distance_turns"])}
            rows["svc"].append({**base, **score_question(q, ask_service(svc, conv, q)[0], 5)})
            rows["vec"].append({**base, **score_question(q, ask_baseline(vec, conv, q)[0], 5)})
            wt = ask_baseline(win, conv, q)[0]
            rows["win"].append({**base, **score_question(q, wt, len(wt))})
    a = {k: aggregate(v) for k, v in rows.items()}
    assert a["svc"]["current_version"]["accuracy"] > 0.9 > a["vec"]["current_version"]["accuracy"]
    assert a["svc"]["current_version"]["accuracy"] > a["win"]["current_version"]["accuracy"]
    assert a["svc"]["as_of_version"]["accuracy"] > 0.95
    assert a["svc"]["recall_at_k"]["@5"] > a["vec"]["recall_at_k"]["@5"] > a["win"]["recall_at_k"]["@5"]
    assert a["win"]["recall_at_5_by_distance"]["41-80"]["recall"] == 0.0  # beyond a 20-turn window
    assert len(flagged & truth) / len(truth) > 0.9 and len(flagged & truth) / len(flagged) > 0.9
    u = svc.usage(convs[0]["tenant"])
    assert u["used_bytes"] == u["recomputed_bytes"]

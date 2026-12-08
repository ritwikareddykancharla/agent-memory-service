"""Record one conversation end to end for the UI inspector: what each turn wrote to each store,
how facts were superseded, and what each system retrieved for each question.

    uv run python -m bench.record_trace            # writes ui/data/trace.json
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from typing import Any

from agent_memory.baseline import NaiveVectorMemory, SlidingWindowMemory
from agent_memory.llm import SCRIPTED_LABEL, LLMClient

from .common import (
    NOISY,
    WINDOW_N,
    ask_baseline,
    ask_service,
    idem_key,
    make_service,
    score_question,
    turn_write,
)
from .generate_dataset import load

ROOT = Path(__file__).resolve().parent.parent


def pick(convs: list[dict[str, Any]]) -> dict[str, Any]:
    """Shortest conversation that shows every mechanism at least once."""

    def ok(c: dict[str, Any]) -> bool:
        kinds = {t["kind"] for t in c["turns"]}
        return (
            any(len(f["versions"]) >= 3 for f in c["facts"])
            and {"contradiction", "correction", "reaffirm", "distractor", "multi"} <= kinds
            and any(q["type"] == "as_of" for q in c["questions"])
            and len(c["entities"]) >= 3
        )

    return min((c for c in convs if ok(c)), key=lambda c: len(c["turns"]))


def record(conv: dict[str, Any], llm: LLMClient | None = None, label: str = SCRIPTED_LABEL, consolidate: bool = True, **overrides: Any) -> dict[str, Any]:
    work = Path(tempfile.mkdtemp(prefix="ams-trace-"))
    svc = make_service(work / "trace.db", llm=llm, **overrides)
    tid = svc.create_tenant("trace", tenant_id=conv["tenant"])["tenant_id"]
    vec, win = NaiveVectorMemory(svc.embedder), SlidingWindowMemory(WINDOW_N)
    ep_turn: dict[str, int] = {}
    turns = []
    for t in conv["turns"]:
        r = svc.write_turn(tid, turn_write(conv, t), idem_key(conv, t))
        vec.write(tid, conv["user_id"], t["role"], t["text"], t["ts"])
        win.write(tid, conv["user_id"], t["role"], t["text"], t["ts"])
        ep_turn[r["episode_id"]] = t["i"]
        u = svc.usage(tid)
        turns.append({
            "i": t["i"], "session": t["session"], "role": t["role"], "text": t["text"], "ts": t["ts"], "label": t["kind"],
            "episode_id": r["episode_id"], "extraction": r["extraction"],
            "ops": [{k: o.get(k) for k in ("op", "entity", "mention", "resolution", "entity_created", "attribute", "value", "cue", "previous_value", "previous_status", "existing_value", "fact_id", "contradiction_id") if o.get(k) is not None} for o in r["ops"]],
            "stores": {
                "short_term_rows": len(svc.window(tid, conv["user_id"], t["session"])), "episodic_rows": u["episodic"]["rows"],
                "semantic_rows": u["semantic"]["rows"], "semantic_current": u["semantic"]["current"], "bytes": u["used_bytes"],
            },
        })  # fmt: skip

    # fact timelines
    by_key: dict[tuple[str, str], list[dict[str, Any]]] = {}
    names = {e["id"]: e["canonical_name"] for e in svc.list_entities(tid, conv["user_id"])}
    for f in svc.list_facts(tid, conv["user_id"]):
        by_key.setdefault((f["entity_id"], f["attribute"]), []).append(f)
    contra = svc.list_contradictions(tid, conv["user_id"])
    facts = []
    for (eid, attr), rows in by_key.items():
        rows.sort(key=lambda f: (f["valid_from"], f["created_ts"]))
        facts.append({
            "entity": names.get(eid, eid), "attribute": attr,
            "versions": [{
                "fact_id": f["id"], "value": f["value"], "status": f["status"], "valid_from": f["valid_from"], "valid_to": f["valid_to"],
                "source_turn": ep_turn.get(f["source_episode_id"]), "confirmations": f["confirmations"], "origin": f["origin"],
            } for f in rows],
            "contradictions": [{
                "existing_value": c["existing_value"], "incoming_value": c["incoming_value"], "status": c["status"],
                "resolution": c["resolution"], "occurrences": c["occurrences"], "turn": ep_turn.get(c["source_episode_id"]),
            } for c in contra if c["entity_id"] == eid and c["attribute"] == attr],
        })  # fmt: skip
    facts.sort(key=lambda f: (-len(f["versions"]) - len(f["contradictions"]), f["entity"], f["attribute"]))

    questions = []
    for q in conv["questions"]:
        texts, _, res = ask_service(svc, conv, q, k=5)
        vt, _, vres = ask_baseline(vec, conv, q, k=5)
        wt, _, _ = ask_baseline(win, conv, q)
        questions.append({
            "qid": q["qid"], "type": q["type"], "query": q["query"], "expected": q["expected"], "stale": q["stale"],
            "as_of": q["as_of"], "now": q["now"], "distance_turns": q["distance_turns"], "phrasing": q["phrasing"],
            "memory_service": {
                **score_question(q, texts, 5), "linked_entities": res["linked_entities"], "weights": res["weights"],
                "candidates_scored": res["candidates_scored"],
                "results": [{
                    "store": r["store"], "text": r["text"], "status": r["status"], "score": r["score"], "breakdown": r["breakdown"],
                    "turn": ep_turn.get(r["id"]) if r["store"] == "episodic" else ep_turn.get(r.get("source_episode_id", "")),
                    "open_contradictions": len(r.get("open_contradictions", [])),
                } for r in res["results"]],
            },
            "naive_vector": {**score_question(q, vt, 5), "results": [{"text": r["text"], "score": round(r["score"], 4)} for r in vres]},
            "sliding_window": {**score_question(q, wt, len(wt)), "window_turns": len(wt), "results": [{"text": t} for t in wt[:6]]},
        })  # fmt: skip

    out: dict[str, Any] = {
        "meta": {
            "conv_id": conv["conv_id"], "model": label, "embedder": svc.embedder.name,
            "scripted_extractor": overrides if llm is None else None, "sliding_window_n": WINDOW_N,
            "window_turns": svc.settings.window_turns, "note": "Recorded by bench/record_trace.py from one dataset conversation.",
        },
        "conversation": {
            "user_name": conv["user_name"], "truth_entities": conv["entities"],
            "sessions": sorted({t["session"] for t in conv["turns"]}), "turns": len(conv["turns"]),
        },
        "turns": turns,
        "entities": [{"canonical": e["canonical_name"], "kind": e["kind"], "aliases": e["aliases"]} for e in svc.list_entities(tid, conv["user_id"])],
        "facts": facts,
        "questions": questions,
    }  # fmt: skip
    if consolidate:
        before = svc.usage(tid)
        stats = svc.consolidate(tid, now=conv["questions"][0]["now"])
        out["consolidation"] = {"stats": stats, "before": before, "after": svc.usage(tid)}
    svc.db.close()
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "ui" / "data" / "trace.json")
    args = ap.parse_args()
    conv = pick(load())
    trace = record(conv, **NOISY)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(trace, indent=1) + "\n")
    print(f"recorded {conv['conv_id']} ({len(conv['turns'])} turns, {len(trace['questions'])} questions) -> {args.out}")

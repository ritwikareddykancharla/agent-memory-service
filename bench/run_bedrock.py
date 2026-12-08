"""Real-model run on a small subset: one dataset conversation written and queried through the
service with fact extraction and session summarisation done by Amazon Bedrock.

    AWS_PROFILE=<profile> AWS_REGION=us-west-2 uv run python -m bench.run_bedrock

Writes bench/results/bedrock_<model>.json and ui/data/bedrock.json. Kept separate from the
scripted results so the two are never mixed.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path
from typing import Any

from agent_memory.llm import BedrockClient, LLMResponse
from agent_memory.textnorm import norm_value

from .common import lat_summary
from .generate_dataset import load
from .record_trace import record

ROOT = Path(__file__).resolve().parent.parent
PRICE_PER_MTOK = {  # USD, on-demand, used only for the cost estimate printed with the run
    "us.anthropic.claude-sonnet-4-6": (3.00, 15.00),
    "us.anthropic.claude-haiku-4-5-20251001-v1:0": (1.00, 5.00),
}


class Timed(BedrockClient):
    def __init__(self, *a: Any, **kw: Any) -> None:
        super().__init__(*a, **kw)
        self.latencies: list[float] = []

    def complete(self, system: str, prompt: str, max_tokens: int = 700) -> LLMResponse:
        resp = super().complete(system, prompt, max_tokens)
        self.latencies.append(resp.latency_ms)
        return resp


def pick(convs: list[dict[str, Any]], max_user_turns: int) -> dict[str, Any]:
    def ok(c: dict[str, Any]) -> bool:
        kinds = {t["kind"] for t in c["turns"]}
        return {"update", "contradiction", "distractor"} <= kinds and sum(t["role"] == "user" for t in c["turns"]) <= max_user_turns

    return min((c for c in convs if ok(c)), key=lambda c: -len({t["kind"] for t in c["turns"]}) * 1000 + len(c["turns"]))


def grade(conv: dict[str, Any], trace: dict[str, Any]) -> dict[str, Any]:
    """Compare what the model extracted per user turn with the generator's label."""
    rows = []
    for t, rec in zip(conv["turns"], trace["turns"], strict=True):
        if t["role"] != "user":
            continue
        ops = rec["ops"]
        if t["fact"]:
            value_ok = any(norm_value(o["value"]) == norm_value(t["value"]) for o in ops)
            want = {"update": {"update"}, "correction": {"correction", "update"}}.get(t["kind"], {"assert"})
            cue_ok = value_ok and any(o["cue"] in want for o in ops if norm_value(o["value"]) == norm_value(t["value"]))
            rows.append({"turn": t["i"], "label": t["kind"], "text": t["text"], "value_extracted": value_ok, "cue_correct": cue_ok, "extra_facts": max(0, len(ops) - 1), "ops": [o["op"] for o in ops]})
        else:
            rows.append({"turn": t["i"], "label": t["kind"], "text": t["text"], "spurious_facts": len(ops), "ops": [o["op"] for o in ops]})
    labelled = [r for r in rows if "value_extracted" in r]
    other = [r for r in rows if "spurious_facts" in r]
    truth = {c["turn"] for c in conv["contradictions"]}
    flagged = {rec["i"] for rec in trace["turns"] if any(o["op"].startswith("contradiction") for o in rec["ops"])}
    return {
        "user_turns": len(rows), "fact_turns": len(labelled),
        "value_extracted": sum(r["value_extracted"] for r in labelled), "cue_correct": sum(r["cue_correct"] for r in labelled),
        "non_fact_turns": len(other), "non_fact_turns_with_spurious_fact": sum(1 for r in other if r["spurious_facts"]),
        "contradictions_truth": len(truth), "contradictions_flagged": len(flagged), "contradictions_true_positive": len(truth & flagged),
        "per_turn": rows,
    }  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-user-turns", type=int, default=40)
    args = ap.parse_args()
    llm = Timed()
    conv = pick(load(), args.max_user_turns)
    t0 = time.time()
    trace = record(conv, llm=llm, label=f"Amazon Bedrock {llm.model_id}")
    scripted = record(conv)  # same conversation, scripted extractor with 0% error, for side-by-side
    qs = trace["questions"]

    def qsum(tr: dict[str, Any], system: str) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for qt in ("recall", "current", "as_of", "contested"):
            sel = [q for q in tr["questions"] if q["type"] == qt]
            out[qt] = {"n": len(sel), "hit_at_5": sum(q[system]["hit@5"] for q in sel), "first_mention_correct": sum(q[system]["first_mention"] == "correct" for q in sel)}
        return out

    pin, pout = PRICE_PER_MTOK.get(llm.model_id, (0.0, 0.0))
    out = {
        "meta": {
            "model": llm.model_id, "model_label": f"Amazon Bedrock {llm.model_id} (real model calls)", "region": os.getenv("AWS_REGION", "us-west-2"),
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "conv_id": conv["conv_id"], "turns": len(conv["turns"]),
            "subset_note": "One conversation. Too small for rates to be compared with the 520-conversation scripted run; read the counts.",
            "embedder": trace["meta"]["embedder"], "duration_s": round(time.time() - t0, 1),
        },
        "model_calls": {
            "calls": llm.calls, "input_tokens": llm.input_tokens, "output_tokens": llm.output_tokens,
            "latency": lat_summary(llm.latencies),
            "estimated_cost_usd": round(llm.input_tokens / 1e6 * pin + llm.output_tokens / 1e6 * pout, 4),
            "price_assumption_usd_per_mtok": {"input": pin, "output": pout},
        },
        "extraction_vs_labels": grade(conv, trace),
        "questions": {
            "memory_service_bedrock_extractor": qsum(trace, "memory_service"),
            "memory_service_scripted_extractor_0pct_error": qsum(scripted, "memory_service"),
            "naive_vector": qsum(trace, "naive_vector"), "sliding_window": qsum(trace, "sliding_window"),
            "total": len(qs),
        },
        "consolidation": trace.get("consolidation", {}).get("stats"),
        "trace": trace,
    }  # fmt: skip
    slug = re.sub(r"[^a-z0-9]+", "-", llm.model_id.lower()).strip("-")
    path = ROOT / "bench" / "results" / f"bedrock_{slug}.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    (ROOT / "ui" / "data" / "bedrock.json").write_text(json.dumps(out, indent=1) + "\n")
    brief = {k: v for k, v in out.items() if k != "trace"}
    brief["extraction_vs_labels"] = {k: v for k, v in brief["extraction_vs_labels"].items() if k != "per_turn"}
    print(json.dumps(brief, indent=1))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()

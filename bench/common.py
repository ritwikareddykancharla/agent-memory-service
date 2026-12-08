"""Shared benchmark helpers: service construction, ingestion, scoring, percentiles."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

from agent_memory.baseline import NaiveVectorMemory, SlidingWindowMemory
from agent_memory.config import Settings
from agent_memory.llm import LLMClient
from agent_memory.retrieval import SearchRequest
from agent_memory.service import MemoryService
from agent_memory.textnorm import mentions_value
from agent_memory.write_path import TurnWrite

KS = (1, 3, 5, 10)
WINDOW_N = 20
NOISY = {"scripted_miss_rate": 0.05, "scripted_wrong_rate": 0.02}
BUCKETS = [(1, 10), (11, 20), (21, 40), (41, 80), (81, 10_000)]


def bucket(distance: int) -> str:
    for lo, hi in BUCKETS:
        if lo <= distance <= hi:
            return f"{lo}-{hi}" if hi < 10_000 else f"{lo}+"
    return "?"


def pct(values: list[float], p: float) -> float:
    if not values:
        return float("nan")
    s = sorted(values)
    return s[min(len(s) - 1, max(0, math.ceil(p / 100.0 * len(s)) - 1))]


def lat_summary(ms: list[float]) -> dict[str, float]:
    return {"n": len(ms), "p50_ms": round(pct(ms, 50), 4), "p95_ms": round(pct(ms, 95), 4), "p99_ms": round(pct(ms, 99), 4), "mean_ms": round(sum(ms) / max(1, len(ms)), 4)}


def make_service(db_path: Path, llm: LLMClient | None = None, **overrides: Any) -> MemoryService:
    if db_path.exists():
        for suffix in ("", "-wal", "-shm"):
            Path(str(db_path) + suffix).unlink(missing_ok=True)
    settings = Settings(database_url=f"sqlite:///{db_path}", **overrides)
    return MemoryService(settings, llm=llm)


def idem_key(conv: dict[str, Any], turn: dict[str, Any]) -> str:
    return f"{conv['user_id']}|{turn['session']}|{turn['i']}"


def turn_write(conv: dict[str, Any], turn: dict[str, Any]) -> TurnWrite:
    return TurnWrite(
        user_id=conv["user_id"], session_id=turn["session"], role=turn["role"], text=turn["text"], ts=turn["ts"],
        turn_index=turn["i"], speaker_name=conv["user_name"],
    )  # fmt: skip


def user_bytes(svc: MemoryService, tenant: str, user: str) -> int:
    r = svc.db.conn().one(
        "SELECT (SELECT COALESCE(SUM(bytes),0) FROM episodes WHERE tenant_id=? AND user_id=?) + "
        "(SELECT COALESCE(SUM(bytes),0) FROM facts WHERE tenant_id=? AND user_id=?) AS b",
        (tenant, user, tenant, user),
    )
    return int(r["b"])


def score_question(q: dict[str, Any], texts: list[str], first_mention_depth: int) -> dict[str, Any]:
    """texts: retrieved items in rank order.

    hit@k           - some item in the first k mentions the expected value.
    first_mention   - looking down the first `first_mention_depth` items, the first one that
                      mentions any version of the fact decides the answer: 'correct' if it mentions
                      the expected version, 'stale' if it only mentions another version, 'none' if
                      no item mentions any version. No model is involved.
    """
    hits = [mentions_value(t, q["expected"]) for t in texts]
    out: dict[str, Any] = {f"hit@{k}": any(hits[:k]) for k in KS}
    verdict = "none"
    for t, h in zip(texts[:first_mention_depth], hits, strict=False):
        if h:
            verdict = "correct"
            break
        if any(mentions_value(t, s) for s in q["stale"]):
            verdict = "stale"
            break
    out["first_mention"] = verdict
    return out


def ask_service(svc: MemoryService, conv: dict[str, Any], q: dict[str, Any], k: int = 10) -> tuple[list[str], float, dict[str, Any]]:
    t0 = time.perf_counter()
    res = svc.search(conv["tenant"], SearchRequest(user_id=conv["user_id"], query=q["query"], k=k, now=q["now"], as_of=q["as_of"]))
    ms = (time.perf_counter() - t0) * 1000.0
    return [r["text"] for r in res["results"]], ms, res


def ask_baseline(mem: SlidingWindowMemory | NaiveVectorMemory, conv: dict[str, Any], q: dict[str, Any], k: int = 10) -> tuple[list[str], float, list[dict[str, Any]]]:
    t0 = time.perf_counter()
    res = mem.search(conv["tenant"], conv["user_id"], q["query"], k)
    ms = (time.perf_counter() - t0) * 1000.0
    return [r["text"] for r in res], ms, res


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """rows: per-question records with type, phrasing, distance bucket and scores."""

    def rate(sel: list[dict[str, Any]], key: str, val: Any = True) -> float | None:
        return round(sum(1 for r in sel if r[key] == val) / len(sel), 4) if sel else None

    out: dict[str, Any] = {"questions": len(rows)}
    planted = [r for r in rows if r["type"] in ("recall", "current")]
    out["recall_at_k"] = {f"@{k}": rate(planted, f"hit@{k}") for k in KS}
    out["recall_at_5_by_distance"] = {}
    for lo, hi in BUCKETS:
        name = f"{lo}-{hi}" if hi < 10_000 else f"{lo}+"
        sel = [r for r in planted if r["bucket"] == name]
        out["recall_at_5_by_distance"][name] = {"n": len(sel), "recall": rate(sel, "hit@5")}
    out["recall_at_5_by_phrasing"] = {
        p: {"n": len(sel), "recall": rate(sel, "hit@5")} for p in ("lexical", "paraphrase") if (sel := [r for r in planted if r["phrasing"] == p]) is not None
    }
    sel = [r for r in planted if r["alias_shift"]]
    out["recall_at_5_other_alias"] = {"n": len(sel), "recall": rate(sel, "hit@5")}
    for qtype, name in (("current", "current_version"), ("as_of", "as_of_version"), ("contested", "contested_fact")):
        sel = [r for r in rows if r["type"] == qtype]
        out[name] = {"n": len(sel), "accuracy": rate(sel, "first_mention", "correct"), "stale_answer_rate": rate(sel, "first_mention", "stale"), "no_answer_rate": rate(sel, "first_mention", "none")}
    return out

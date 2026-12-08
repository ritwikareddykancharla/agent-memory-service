"""Fault-injection scenarios. Each returns a JSON-serialisable result with measured outcomes.

1. crash_restart         - the service process is killed in the middle of writes; after restart
                           the client retries with the same idempotency key.
2. contradictory_stream  - a long stream of conflicting un-cued claims mixed with real updates.
3. budget_exhaustion     - the tenant byte budget is set below what the workload needs.
(The fourth scenario, cross-tenant reads, lives in run_benchmark.leakage_probes.)
"""

from __future__ import annotations

import random
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any

import httpx

from agent_memory.baseline import NaiveVectorMemory, SlidingWindowMemory
from agent_memory.faults import POINTS
from agent_memory.forgetting import BudgetExhausted
from agent_memory.llm import ScriptedClient
from agent_memory.retrieval import SearchRequest
from agent_memory.service import MemoryService
from agent_memory.textnorm import mentions_value
from agent_memory.write_path import TurnWrite

from .common import (
    WINDOW_N,
    aggregate,
    ask_service,
    bucket,
    idem_key,
    make_service,
    score_question,
    turn_write,
)
from .server import Server

TENANT, KEY = "crash-tenant", "crash-key"


# ----------------------------------------------------------------------------- 1. crash / restart


def signature(svc: MemoryService, tenant: str) -> dict[str, Counter]:
    """Content of the stores without ids, so safe and unsafe runs can both be compared to a control."""
    c = svc.db.conn()
    return {
        "episodes": Counter((r["user_id"], r["session_id"], r["turn_index"], r["role"], r["text"], r["state"]) for r in c.all("SELECT * FROM episodes WHERE tenant_id=?", (tenant,))),
        "facts": Counter((r["user_id"], r["attribute"], r["value_norm"], r["status"], r["confirmations"]) for r in c.all("SELECT * FROM facts WHERE tenant_id=?", (tenant,))),
        "window": Counter((r["user_id"], r["session_id"], r["turn_index"]) for r in c.all("SELECT * FROM working_memory WHERE tenant_id=?", (tenant,))),
        "contradictions": Counter((r["user_id"], r["attribute"], r["existing_value"], r["incoming_value"], r["occurrences"], r["status"]) for r in c.all("SELECT * FROM contradictions WHERE tenant_id=?", (tenant,))),
    }  # fmt: skip


def _payload(conv: dict[str, Any], t: dict[str, Any]) -> dict[str, Any]:
    return {"user_id": conv["user_id"], "session_id": t["session"], "role": t["role"], "text": t["text"], "ts": t["ts"], "turn_index": t["i"], "speaker_name": conv["user_name"]}


def _crash_run(workdir: Path, writes: list[tuple[dict, dict]], schedule: list[str], n_random_kills: int, unsafe: bool, seed: int) -> dict[str, Any]:
    db = workdir / ("crash_unsafe.db" if unsafe else "crash_safe.db")
    overrides = {"unsafe_nonatomic": True} if unsafe else {}
    make_service(db, **overrides).create_tenant("crash", tenant_id=TENANT, api_key=KEY)
    server = Server(db, {"AMS_UNSAFE_NONATOMIC": "1" if unsafe else "0"})
    rng = random.Random(seed)
    schedule = list(schedule)
    events: list[dict[str, Any]] = []
    recovery_ms: list[float] = []
    acked: set[int] = set()
    random_kills_left = n_random_kills
    pending: dict[str, Any] | None = None
    errors = 0
    current_fault = schedule.pop(0) if schedule else None
    server.start(current_fault)
    t_start = time.perf_counter()
    killer: threading.Timer | None = None
    i = 0
    while i < len(writes):
        conv, t = writes[i]
        if current_fault is None and random_kills_left and killer is None:
            killer = threading.Timer(rng.uniform(0.01, 0.08), server.kill)
            killer.start()
        try:
            r = httpx.post(server.url + "/v1/memory/turns", json=_payload(conv, t), headers={"X-API-Key": KEY, "Idempotency-Key": idem_key(conv, t)}, timeout=10.0)
        except httpx.HTTPError:
            t_down = time.perf_counter()
            server.wait_dead()
            kind = current_fault.split(":")[0] if current_fault else "external_sigkill"
            if current_fault is None:
                random_kills_left -= 1
                if killer:
                    killer.join()
                killer = None
            current_fault = schedule.pop(0) if schedule else None
            server.start(current_fault)
            rec = (time.perf_counter() - t_down) * 1000.0
            recovery_ms.append(rec)
            pending = {"t_ms": round((t_down - t_start) * 1000.0, 1), "write_index": i, "turn": t["i"], "user": conv["user_id"], "crash_point": kind, "recovery_ms": round(rec, 1)}
            continue
        if r.status_code != 200:
            errors += 1
            if pending:
                pending["retry_result"] = f"http_{r.status_code}"
                events.append(pending)
                pending = None
            i += 1
            continue
        if pending:
            body = r.json()
            pending["retry_result"] = "answered_from_idempotency_record" if body.get("deduplicated") else "executed"
            events.append(pending)
            pending = None
        acked.add(i)
        i += 1
    if killer:
        killer.cancel()
    server.stop()
    svc = MemoryService(make_settings(db, unsafe))
    c = svc.db.conn()
    dup = c.one(
        "SELECT COALESCE(SUM(n - 1), 0) AS d FROM (SELECT COUNT(*) AS n FROM episodes WHERE tenant_id=? "
        "GROUP BY user_id, session_id, turn_index HAVING COUNT(*) > 1) AS x",
        (TENANT,),
    )["d"]
    present = {(r["user_id"], r["session_id"], r["turn_index"]) for r in c.all("SELECT user_id, session_id, turn_index FROM episodes WHERE tenant_id=?", (TENANT,))}
    lost = sum(1 for j in acked if (writes[j][0]["user_id"], writes[j][1]["session"], writes[j][1]["i"]) not in present)
    usage = svc.usage(TENANT)
    out = {
        "mode": "unsafe (no transaction, no idempotency record)" if unsafe else "service default (one transaction per write + idempotency record)",
        "writes": len(writes), "crashes": len(events), "crashes_by_point": dict(Counter(e["crash_point"] for e in events)),
        "retries_answered_from_idempotency_record": sum(1 for e in events if e.get("retry_result") == "answered_from_idempotency_record"),
        "retries_executed": sum(1 for e in events if e.get("retry_result") == "executed"),
        "http_errors": errors, "duplicate_episodes": int(dup), "acknowledged_writes_lost": lost,
        "usage_counter_drift_bytes": usage["used_bytes"] - usage["recomputed_bytes"],
        "recovery_ms": {"p50": round(sorted(recovery_ms)[len(recovery_ms) // 2], 1), "max": round(max(recovery_ms), 1)} if recovery_ms else None,
        "events": events,
    }  # fmt: skip
    out["_signature"] = signature(svc, TENANT)
    out["_dump"] = svc.dump(TENANT)
    out["_used"] = usage["used_bytes"]
    svc.db.close()
    return out


def make_settings(db: Path, unsafe: bool = False):
    from agent_memory.config import Settings

    return Settings(database_url=f"sqlite:///{db}", unsafe_nonatomic=unsafe)


def _diff(a: Counter, b: Counter) -> dict[str, int]:
    return {"missing": sum((b - a).values()), "extra": sum((a - b).values())}


def crash_restart(convs: list[dict[str, Any]], workdir: Path, seed: int = 11, reps_per_point: int = 4, n_random_kills: int = 6) -> dict[str, Any]:
    writes = [(c, t) for c in convs for t in c["turns"]]
    rng = random.Random(seed)
    schedule = [f"{p}:{rng.randint(3, 10)}" for _ in range(reps_per_point) for p in POINTS]
    # control: same writes, in process, never interrupted
    control = make_service(workdir / "crash_control.db")
    control.create_tenant("crash", tenant_id=TENANT, api_key=KEY)
    for conv, t in writes:
        control.write_turn(TENANT, turn_write(conv, t), idem_key(conv, t))
    ctl_sig, ctl_dump, ctl_used = signature(control, TENANT), control.dump(TENANT), control.usage(TENANT)["used_bytes"]
    out: dict[str, Any] = {"control_rows": {k: sum(v.values()) for k, v in ctl_sig.items()}, "fault_points": list(POINTS)}
    for unsafe in (False, True):
        run = _crash_run(workdir, writes, schedule, n_random_kills, unsafe, seed)
        sig, dump, used = run.pop("_signature"), run.pop("_dump"), run.pop("_used")
        run["rows_vs_uninterrupted_control"] = {k: _diff(sig[k], ctl_sig[k]) for k in ctl_sig}
        run["partial_or_duplicate_rows"] = sum(d["missing"] + d["extra"] for d in run["rows_vs_uninterrupted_control"].values())
        run["used_bytes_vs_control"] = used - ctl_used
        if not unsafe:
            run["byte_identical_to_control"] = dump == ctl_dump
        out["unsafe_comparison" if unsafe else "service"] = run
    return out


# ----------------------------------------------------------------------------- 2. contradictory stream


def contradictory_stream(workdir: Path, seed: int = 5, n_statements: int = 600) -> dict[str, Any]:
    """Five single-valued attributes of one user. Most statements are un-cued claims of a wrong
    value; a few are real cued updates; some restate the current value."""
    rng = random.Random(seed)
    attrs = {
        "blood type": ["A positive", "O negative", "B positive", "AB negative", "O positive", "A negative"],
        "home city": ["Lisbon", "Porto", "Madrid", "Lyon", "Turin", "Graz"],
        "employer": ["Harbor Analytics", "Pinecrest Labs", "Quartz Robotics", "Lantern Health", "Maple Systems", "Onyx Biotech"],
        "manager": ["Ingrid Solberg", "Tomasz Wrona", "Aiko Tanabe", "Farid Haddad", "Bronwen Pryce", "Sunita Rao"],
        "laptop model": ["ThinkPad X1", "Framework 13", "XPS 15", "MacBook Air", "ZenBook 14", "Gram 16"],
    }
    svc = make_service(workdir / "stream.db", llm=ScriptedClient())
    tid = svc.create_tenant("stream", tenant_id="stream")["tenant_id"]
    vec, win = NaiveVectorMemory(svc.embedder), SlidingWindowMemory(WINDOW_N)
    truth: dict[str, str] = {}
    ts = 1_760_000_000.0
    n = 0

    def say(text: str) -> list[dict[str, Any]]:
        nonlocal ts, n
        ts += 60.0
        r = svc.write_turn(tid, TurnWrite("u", f"s{n // 40:02d}", "user", text, ts, turn_index=n), f"stream|{n}")
        vec.write(tid, "u", "user", text, ts)
        win.write(tid, "u", "user", text, ts)
        n += 1
        return r["ops"]

    for a, vals in attrs.items():
        truth[a] = vals[0]
        say(f"My {a} is {vals[0]}.")
    expected_contra = detected_contra = true_pos = 0
    legit_updates = 0
    current_changes = 0
    checkpoints: list[dict[str, Any]] = []
    kinds: Counter = Counter()
    for step in range(n_statements):
        a = rng.choice(list(attrs))
        r = rng.random()
        before = truth[a]
        if r < 0.62:
            wrong = rng.choice([v for v in attrs[a] if v != truth[a]])
            ops = say(rng.choice(["My {a} is {v}.", "As I said, my {a} is {v}."]).format(a=a, v=wrong))
            expected_contra += 1
            kind = "conflicting_claim"
        elif r < 0.72:
            nv = rng.choice([v for v in attrs[a] if v != truth[a]])
            ops = say(f"Update: my {a} is now {nv}.")
            truth[a] = nv
            legit_updates += 1
            kind = "cued_update"
        elif r < 0.87:
            ops = say(f"Reminder that my {a} is {truth[a]}.")
            kind = "restatement"
        else:
            ops = say("Can you help me draft an agenda for tomorrow's planning meeting?")
            kind = "filler"
        kinds[kind] += 1
        flagged = any(o["op"].startswith("contradiction") for o in ops)
        detected_contra += flagged
        true_pos += flagged and kind == "conflicting_claim"
        cur = {f["attribute"]: f["value"] for f in svc.list_facts(tid, "u", "current")}
        current_changes += cur.get(a) != before
        if (step + 1) % 50 == 0:
            row: dict[str, Any] = {"after_statements": step + 1}
            for name in ("memory_service", "naive_vector", "sliding_window"):
                ok = 0
                for attr, val in truth.items():
                    q = f"What is my {attr}?"
                    if name == "memory_service":
                        texts = [x["text"] for x in svc.search(tid, SearchRequest("u", q, k=5, now=ts))["results"]]
                    elif name == "naive_vector":
                        texts = [x["text"] for x in vec.search(tid, "u", q, 5)]
                    else:
                        texts = [x["text"] for x in win.search(tid, "u", q)]
                    first = next((t for t in texts if any(mentions_value(t, v) for v in attrs[attr])), "")
                    ok += mentions_value(first, val)
                row[name] = ok / len(truth)
            checkpoints.append(row)
    cur = {f["attribute"]: f["value"] for f in svc.list_facts(tid, "u", "current")}
    rows = svc.db.conn().one("SELECT COUNT(*) AS n FROM facts WHERE tenant_id=?", (tid,))["n"]
    open_c = len(svc.list_contradictions(tid, "u", "open"))
    all_c = len(svc.list_contradictions(tid, "u"))
    mean = lambda k: round(sum(c[k] for c in checkpoints) / len(checkpoints), 4)  # noqa: E731
    return {
        "extractor": "scripted, 0% error (isolates store logic)", "statements": n, "by_kind": dict(kinds),
        "conflicting_claims": expected_contra, "flagged": detected_contra,
        "precision": round(true_pos / detected_contra, 4) if detected_contra else None,
        "recall": round(true_pos / expected_contra, 4) if expected_contra else None,
        "cued_updates": legit_updates, "current_value_changes": current_changes,
        "current_value_changes_not_caused_by_update": current_changes - legit_updates,
        "final_current_values_correct": sum(cur.get(a) == v for a, v in truth.items()), "attributes": len(truth),
        "fact_rows_at_end": rows, "contradiction_rows_total": all_c, "contradiction_rows_open": open_c,
        "history_cap": svc.settings.history_cap,
        "current_value_accuracy_mean_over_checkpoints": {k: mean(k) for k in ("memory_service", "naive_vector", "sliding_window")},
        "checkpoints": checkpoints,
    }  # fmt: skip


# ----------------------------------------------------------------------------- 3. budget exhaustion


def budget_exhaustion(convs: list[dict[str, Any]], workdir: Path, fractions: tuple[float, ...] = (1.0, 0.5, 0.25, 0.1, 0.05, 0.02)) -> dict[str, Any]:
    """Ingest one tenant's conversations under shrinking byte budgets."""
    tenant = convs[0]["tenant"]

    def run(budget: int) -> dict[str, Any]:
        svc = make_service(workdir / "budget.db", llm=ScriptedClient())
        svc.create_tenant("b", budget_bytes=budget, tenant_id=tenant)
        accepted = rejected = 0
        max_ratio = 0.0
        evicted = Counter()
        rejected_left_rows = 0
        c = svc.db.conn()
        for conv in convs:
            for t in conv["turns"]:
                try:
                    r = svc.write_turn(tenant, turn_write(conv, t), idem_key(conv, t))
                    accepted += 1
                    evicted.update({k: v for k, v in r["evicted"].items() if k != "bytes_freed"})
                except BudgetExhausted:
                    rejected += 1
                    left = c.one("SELECT COUNT(*) AS n FROM episodes WHERE tenant_id=? AND user_id=? AND session_id=? AND turn_index=?", (tenant, conv["user_id"], t["session"], t["i"]))["n"]
                    rejected_left_rows += left
                if budget:
                    max_ratio = max(max_ratio, c.one("SELECT used_bytes FROM tenants WHERE tenant_id=?", (tenant,))["used_bytes"] / budget)
        rows = []
        for conv in convs:
            for q in conv["questions"]:
                texts, _, _ = ask_service(svc, conv, q)
                rows.append({**q, "bucket": bucket(q["distance_turns"]), **score_question(q, texts, 5)})
        agg = aggregate(rows)
        u = svc.usage(tenant)
        out = {
            "budget_bytes": budget, "writes_accepted": accepted, "writes_rejected_507": rejected,
            "rows_left_by_rejected_writes": rejected_left_rows, "max_used_over_budget_ratio": round(max_ratio, 4),
            "episodes_evicted": evicted["episodes_evicted"], "history_versions_evicted": evicted["history_evicted"],
            "contested_evicted": evicted["contested_evicted"], "used_bytes_at_end": u["used_bytes"],
            "usage_counter_drift_bytes": u["used_bytes"] - u["recomputed_bytes"], "current_facts_at_end": u["semantic"]["current"],
            "recall_at_5": agg["recall_at_k"]["@5"], "current_version_accuracy": agg["current_version"]["accuracy"],
        }  # fmt: skip
        svc.db.close()
        return out

    base = run(0)
    out = {"tenant": tenant, "conversations": len(convs), "turns": sum(len(c["turns"]) for c in convs), "extractor": "scripted, 0% error", "unconstrained": base, "runs": []}
    for f in fractions:
        r = run(int(base["used_bytes_at_end"] * f))
        r["budget_fraction_of_unconstrained"] = f
        out["runs"].append(r)
    return out

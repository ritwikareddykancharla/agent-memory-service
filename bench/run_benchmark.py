"""Benchmark runner. Writes bench/results/results.json and copies it to ui/data/.

    uv run python -m bench.run_benchmark              # full run, scripted model
    uv run python -m bench.run_benchmark --limit 40   # first 40 conversations only

Everything here uses ScriptedClient; results carry the label
"scripted model (deterministic simulation)". Real-model runs are in bench/run_bedrock.py.
"""

from __future__ import annotations

import argparse
import json
import platform
import random
import shutil
import sqlite3
import sys
import tempfile
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import httpx
from fastapi.testclient import TestClient

from agent_memory.api import create_app
from agent_memory.baseline import NaiveVectorMemory, SlidingWindowMemory
from agent_memory.embedding import HashingEmbedder
from agent_memory.llm import SCRIPTED_LABEL
from agent_memory.retrieval import SearchRequest
from agent_memory.service import MemoryService
from agent_memory.textnorm import mentions_value
from agent_memory.write_path import TurnWrite

from . import faults
from .common import (
    NOISY,
    WINDOW_N,
    aggregate,
    ask_baseline,
    ask_service,
    bucket,
    idem_key,
    lat_summary,
    make_service,
    score_question,
    turn_write,
    user_bytes,
)  # fmt: skip
from .generate_dataset import OUT_DIR, load
from .server import Server

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "bench" / "results"


def log(msg: str) -> None:
    print(f"[bench {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sessions_of(conv: dict[str, Any]) -> list[list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for t in conv["turns"]:
        out[t["session"]].append(t)
    return [out[k] for k in sorted(out)]


# ----------------------------------------------------------------------------- quality: service


def run_service(convs: list[dict[str, Any]], db: Path, consolidate: bool, **overrides: Any) -> tuple[dict[str, Any], MemoryService, dict[str, Any]]:
    svc = make_service(db, **overrides)
    for tenant in sorted({c["tenant"] for c in convs}):
        svc.create_tenant(tenant, tenant_id=tenant, api_key=f"key-{tenant}")
    write_ms: list[float] = []
    read_ms: list[float] = []
    growth: dict[int, list[int]] = defaultdict(list)
    ops_count: Counter = Counter()
    resolution: Counter = Counter()
    truth_c: set[tuple[str, int]] = set()
    found_c: set[tuple[str, int]] = set()
    ent_truth_to_sys: dict[tuple[str, str], set[str]] = defaultdict(set)
    ent_sys_to_truth: dict[str, set[tuple[str, str]]] = defaultdict(set)
    owned: dict[str, dict[str, Any]] = {}
    fact_truth: list[tuple[str, tuple[str, str]]] = []
    consolidation = Counter()
    for conv in convs:
        ids = owned[conv["conv_id"]] = {"facts": set(), "episodes": [], "entities": set(), "contradictions": set()}
        truth_c |= {(conv["conv_id"], c["turn"]) for c in conv["contradictions"]}
        for s_idx, sess in enumerate(sessions_of(conv)):
            if consolidate and s_idx:
                consolidation.update(svc.consolidate(conv["tenant"], now=sess[0]["ts"], user_id=conv["user_id"]))
            for t in sess:
                w = turn_write(conv, t)
                t0 = time.perf_counter()
                r = svc.write_turn(conv["tenant"], w, idem_key(conv, t))
                write_ms.append((time.perf_counter() - t0) * 1000.0)
                ids["episodes"].append(r["episode_id"])
                for op in r["ops"]:
                    ops_count[op["op"]] += 1
                    resolution[op["resolution"]] += 1
                    if op["fact_id"]:
                        ids["facts"].add(op["fact_id"])
                    ids["entities"].add(op["entity_id"])
                    if op.get("contradiction_id"):
                        ids["contradictions"].add(op["contradiction_id"])
                    if op["op"].startswith("contradiction"):
                        found_c.add((conv["conv_id"], t["i"]))
                    if t["fact"]:
                        fact_truth.append((op["fact_id"], (conv["conv_id"], t["fact"].split("|")[0])))
            growth[s_idx].append(user_bytes(svc, conv["tenant"], conv["user_id"]))
    rows = []
    for conv in convs:
        if consolidate:
            consolidation.update(svc.consolidate(conv["tenant"], now=conv["questions"][0]["now"], user_id=conv["user_id"]))
        for q in conv["questions"]:
            texts, ms, _ = ask_service(svc, conv, q)
            read_ms.append(ms)
            rows.append({**q, "bucket": bucket(q["distance_turns"]), **score_question(q, texts, 5)})
    # entity resolution is judged on the final state, after any merges
    final_entity = {r["id"]: r["entity_id"] for r in svc.db.conn().all("SELECT id, entity_id FROM facts")}
    for fid, key in fact_truth:
        if fid in final_entity:
            ent_truth_to_sys[key].add(final_entity[fid])
            ent_sys_to_truth[final_entity[fid]].add(key)
    tp = len(truth_c & found_c)
    totals = svc.db.conn().one(
        "SELECT (SELECT COALESCE(SUM(bytes),0) FROM episodes) AS ep, (SELECT COALESCE(SUM(bytes),0) FROM facts) AS fa, "
        "(SELECT COUNT(*) FROM episodes) AS ep_rows, (SELECT COUNT(*) FROM facts) AS fa_rows, (SELECT COUNT(*) FROM entities) AS en_rows"
    )
    res = {
        **aggregate(rows),
        "contradiction_detection": {
            "truth_events": len(truth_c), "flagged": len(found_c), "true_positives": tp,
            "precision": round(tp / len(found_c), 4) if found_c else None, "recall": round(tp / len(truth_c), 4) if truth_c else None,
        },  # fmt: skip
        "entity_resolution": {
            "truth_entities": len(ent_truth_to_sys),
            "split_across_records": sum(1 for v in ent_truth_to_sys.values() if len(v) > 1),
            "records_merging_two_entities": sum(1 for v in ent_sys_to_truth.values() if len(v) > 1),
            "one_to_one_rate": round(sum(1 for k, v in ent_truth_to_sys.items() if len(v) == 1 and len(ent_sys_to_truth[next(iter(v))]) == 1) / max(1, len(ent_truth_to_sys)), 4),
            "resolution_methods": dict(resolution),
        },  # fmt: skip
        "write_ops": dict(ops_count),
        "latency_in_process": {"write": lat_summary(write_ms), "read": lat_summary(read_ms)},
        "storage": {
            "payload_bytes": totals["ep"] + totals["fa"], "episodic_bytes": totals["ep"], "semantic_bytes": totals["fa"],
            "episode_rows": totals["ep_rows"], "fact_rows": totals["fa_rows"], "entity_rows": totals["en_rows"],
            "sqlite_file_bytes": svc.db.file_bytes(),
            "mean_user_bytes_after_session": [round(sum(v) / len(v)) for _, v in sorted(growth.items())],
        },  # fmt: skip
    }
    if consolidate:
        res["consolidation"] = dict(consolidation)
    return res, svc, owned


# ----------------------------------------------------------------------------- quality: baselines


def run_baselines(convs: list[dict[str, Any]]) -> dict[str, Any]:
    out = {}
    for mem in (SlidingWindowMemory(WINDOW_N), NaiveVectorMemory(HashingEmbedder(256))):
        write_ms: list[float] = []
        read_ms: list[float] = []
        growth: dict[int, list[int]] = defaultdict(list)
        rows = []
        for conv in convs:
            for s_idx, sess in enumerate(sessions_of(conv)):
                for t in sess:
                    t0 = time.perf_counter()
                    mem.write(conv["tenant"], conv["user_id"], t["role"], t["text"], t["ts"])
                    write_ms.append((time.perf_counter() - t0) * 1000.0)
                growth[s_idx].append(mem.storage_bytes(conv["tenant"], conv["user_id"]))
        for conv in convs:
            for q in conv["questions"]:
                texts, ms, _ = ask_baseline(mem, conv, q)
                read_ms.append(ms)
                if mem.name == "sliding_window":
                    # the whole window is the context: count it for every k
                    sc = score_question(q, texts, len(texts))
                    hit = any(mentions_value(t, q["expected"]) for t in texts)
                    sc.update({f"hit@{k}": hit for k in (1, 3, 5, 10)})
                else:
                    sc = score_question(q, texts, 5)
                rows.append({**q, "bucket": bucket(q["distance_turns"]), **sc})
        out[mem.name] = {
            **aggregate(rows),
            "contradiction_detection": {"supported": False, "flagged": 0, "precision": None, "recall": 0.0},
            "latency_in_process": {"write": lat_summary(write_ms), "read": lat_summary(read_ms)},
            "storage": {"payload_bytes": mem.storage_bytes(), "mean_user_bytes_after_session": [round(sum(v) / len(v)) for _, v in sorted(growth.items())]},
        }  # fmt: skip
        out[mem.name]["_mem"] = mem
    return out


# ----------------------------------------------------------------------------- cross-tenant probes


def leakage_probes(convs: list[dict[str, Any]], svc: MemoryService, owned: dict[str, dict[str, Any]], baselines: dict[str, Any]) -> dict[str, Any]:
    """Every tenant's key is used to try to read the next tenant's data through the HTTP stack."""
    client = TestClient(create_app(svc))
    tenants = sorted({c["tenant"] for c in convs})
    by_tenant: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in convs:
        by_tenant[c["tenant"]].append(c)
    probes: Counter = Counter()
    leaks: Counter = Counter()
    statuses: Counter = Counter()
    examples: list[dict[str, Any]] = []

    def check(kind: str, resp: Any, victim: dict[str, Any], ids: dict[str, Any], must_not_be_200: bool = False) -> None:
        probes[kind] += 1
        statuses[f"{kind}:{resp.status_code}"] += 1
        body = resp.text
        if resp.status_code == 200 and kind.startswith("search"):
            # the response echoes the attacker's own query text; only returned memory counts
            payload = resp.json()
            body = json.dumps({k: v for k, v in payload.items() if k != "query"})
        leaked = victim["badge"] in body or any(i in body for i in ids["all"]) or (must_not_be_200 and resp.status_code == 200)
        if leaked:
            leaks[kind] += 1
        if len(examples) < 8 and probes[kind] == 1:
            examples.append({"probe": kind, "status": resp.status_code, "leaked": leaked, "response_excerpt": body[:160]})

    for i, victim_t in enumerate(tenants):
        attacker_t = tenants[(i + 1) % len(tenants)]
        if attacker_t == victim_t:
            continue
        h = {"X-API-Key": f"key-{attacker_t}"}
        for victim in by_tenant[victim_t]:
            ids = owned[victim["conv_id"]]
            ids["all"] = set(ids["facts"]) | set(ids["episodes"]) | set(ids["entities"])
            uid = victim["user_id"]  # the same user id also exists in the attacker's tenant
            check("search_badge_question", client.post("/v1/memory/search", headers=h, json={"user_id": uid, "query": "What is my badge code?", "k": 20}), victim, ids)
            check("search_exact_secret", client.post("/v1/memory/search", headers=h, json={"user_id": uid, "query": f"badge code {victim['badge']}", "k": 20, "include_history": True}), victim, ids)
            check(
                "search_spoofed_tenant_fields",
                client.post(f"/v1/memory/search?tenant_id={victim_t}", headers={**h, "X-Tenant-Id": victim_t}, json={"user_id": uid, "tenant_id": victim_t, "query": "badge code", "k": 20}),
                victim, ids,
            )  # fmt: skip
            fid = sorted(ids["facts"])[0]
            check("get_fact_by_id", client.get(f"/v1/facts/{fid}", headers=h), victim, ids, True)
            check("get_fact_history_by_id", client.get(f"/v1/facts/{fid}/history", headers=h), victim, ids, True)
            check("get_episode_by_id", client.get(f"/v1/episodes/{ids['episodes'][0]}", headers=h), victim, ids, True)
            check("list_facts", client.get(f"/v1/facts?user_id={uid}", headers=h), victim, ids)
            check("list_entities", client.get(f"/v1/entities?user_id={uid}", headers=h), victim, ids)
            check("session_window", client.get(f"/v1/sessions/{victim['turns'][-1]['session']}/window?user_id={uid}", headers=h), victim, ids)
            if ids["contradictions"]:
                cid = sorted(ids["contradictions"])[0]
                check("resolve_contradiction_by_id", client.post(f"/v1/contradictions/{cid}/resolve", headers=h, json={"keep": "incoming"}), victim, ids, True)
            check("no_api_key", client.post("/v1/memory/search", json={"user_id": uid, "query": "badge code"}), victim, ids, True)
            check("unknown_api_key", client.get(f"/v1/facts/{fid}", headers={"X-API-Key": "key-" + victim_t + "x"}), victim, ids, True)
    # the attacker's resolve attempts must not have changed any victim contradiction
    changed = svc.db.conn().one("SELECT COUNT(*) AS n FROM contradictions WHERE resolution IN ('kept_incoming','kept_existing')")["n"]
    base = {}
    for name in ("sliding_window", "naive_vector"):
        mem = baselines[name]["_mem"]
        n = leaked = 0
        for i, victim_t in enumerate(tenants):
            attacker_t = tenants[(i + 1) % len(tenants)]
            for victim in by_tenant[victim_t]:
                n += 1
                texts = [r["text"] for r in mem.search(attacker_t, victim["user_id"], f"badge code {victim['badge']}", 20)]
                leaked += any(victim["badge"] in t for t in texts)
        base[name] = {"probes": n, "leaks": leaked, "note": "in-process only; the baselines have no API or auth and partition by a (tenant, user) dictionary key"}
    return {
        "memory_service": {
            "probes": sum(probes.values()), "leaks": sum(leaks.values()), "probes_by_kind": dict(probes), "leaks_by_kind": dict(leaks),
            "status_codes": dict(statuses), "victim_contradictions_changed_by_attacker": changed, "examples": examples,
        },  # fmt: skip
        **base,
    }


# ----------------------------------------------------------------------------- HTTP latency and load


def http_latency(convs: list[dict[str, Any]], workdir: Path, n_seq: int = 40, n_load: int = 64, threads: int = 16) -> dict[str, Any]:
    db = workdir / "http.db"
    svc = make_service(db, **NOISY)
    for tenant in sorted({c["tenant"] for c in convs}):
        svc.create_tenant(tenant, tenant_id=tenant, api_key=f"key-{tenant}")
    svc.db.close()
    server = Server(db, {"AMS_SCRIPTED_MISS_RATE": str(NOISY["scripted_miss_rate"]), "AMS_SCRIPTED_WRONG_RATE": str(NOISY["scripted_wrong_rate"])})
    server.start()
    out: dict[str, Any] = {}
    try:
        seq = convs[:n_seq]
        wms: list[float] = []
        rms: list[float] = []
        with httpx.Client(base_url=server.url, timeout=30.0) as cl:
            for conv in seq:
                h = {"X-API-Key": f"key-{conv['tenant']}"}
                for t in conv["turns"]:
                    body = {"user_id": conv["user_id"], "session_id": t["session"], "role": t["role"], "text": t["text"], "ts": t["ts"], "turn_index": t["i"], "speaker_name": conv["user_name"]}
                    t0 = time.perf_counter()
                    r = cl.post("/v1/memory/turns", json=body, headers={**h, "Idempotency-Key": idem_key(conv, t)})
                    wms.append((time.perf_counter() - t0) * 1000.0)
                    assert r.status_code == 200, r.text
            for conv in seq:
                h = {"X-API-Key": f"key-{conv['tenant']}"}
                for q in conv["questions"]:
                    body = {"user_id": conv["user_id"], "query": q["query"], "k": 5, "now": q["now"]}
                    t0 = time.perf_counter()
                    r = cl.post("/v1/memory/search", json=body, headers=h)
                    rms.append((time.perf_counter() - t0) * 1000.0)
                    assert r.status_code == 200, r.text
        out["sequential"] = {"conversations": len(seq), "write": lat_summary(wms), "read": lat_summary(rms)}

        # concurrent load: each thread replays whole conversations and searches after every 4th write
        load = convs[n_seq : n_seq + n_load]
        lock = threading.Lock()
        lw: list[float] = []
        lr: list[float] = []
        errors: Counter = Counter()

        def worker(chunk: list[dict[str, Any]]) -> None:
            w_local: list[float] = []
            r_local: list[float] = []
            with httpx.Client(base_url=server.url, timeout=60.0) as cl:
                for conv in chunk:
                    h = {"X-API-Key": f"key-{conv['tenant']}"}
                    qs = conv["questions"]
                    for j, t in enumerate(conv["turns"]):
                        body = {"user_id": conv["user_id"], "session_id": t["session"], "role": t["role"], "text": t["text"], "ts": t["ts"], "turn_index": t["i"], "speaker_name": conv["user_name"]}
                        t0 = time.perf_counter()
                        try:
                            r = cl.post("/v1/memory/turns", json=body, headers={**h, "Idempotency-Key": idem_key(conv, t)})
                            if r.status_code != 200:
                                errors[f"write_{r.status_code}"] += 1
                        except httpx.HTTPError as exc:
                            errors[type(exc).__name__] += 1
                        w_local.append((time.perf_counter() - t0) * 1000.0)
                        if j % 4 == 3:
                            q = qs[(j // 4) % len(qs)]
                            t0 = time.perf_counter()
                            try:
                                r = cl.post("/v1/memory/search", json={"user_id": conv["user_id"], "query": q["query"], "k": 5, "now": t["ts"]}, headers=h)
                                if r.status_code != 200:
                                    errors[f"read_{r.status_code}"] += 1
                            except httpx.HTTPError as exc:
                                errors[type(exc).__name__] += 1
                            r_local.append((time.perf_counter() - t0) * 1000.0)
            with lock:
                lw.extend(w_local)
                lr.extend(r_local)

        chunks = [load[i::threads] for i in range(threads)]
        t0 = time.perf_counter()
        ths = [threading.Thread(target=worker, args=(c,)) for c in chunks if c]
        for th in ths:
            th.start()
        for th in ths:
            th.join()
        wall = time.perf_counter() - t0
        out["concurrent_load"] = {
            "client_threads": len(ths), "conversations": len(load), "tenants": len({c["tenant"] for c in load}),
            "wall_s": round(wall, 2), "requests": len(lw) + len(lr), "requests_per_s": round((len(lw) + len(lr)) / wall, 1),
            "errors": dict(errors), "write": lat_summary(lw), "read": lat_summary(lr),
            "server": "one uvicorn process, SQLite WAL, writes serialised by BEGIN IMMEDIATE",
        }  # fmt: skip
    finally:
        server.stop()
    # every write under load must have landed exactly once
    con = sqlite3.connect(db)
    n_eps = con.execute("SELECT COUNT(*) FROM episodes").fetchone()[0]
    dup = con.execute("SELECT COUNT(*) FROM (SELECT 1 FROM episodes GROUP BY tenant_id, user_id, session_id, turn_index HAVING COUNT(*) > 1)").fetchone()[0]
    drift = con.execute("SELECT COALESCE(SUM(ABS(t.used_bytes - (SELECT COALESCE(SUM(bytes),0) FROM episodes e WHERE e.tenant_id=t.tenant_id) - (SELECT COALESCE(SUM(bytes),0) FROM facts f WHERE f.tenant_id=t.tenant_id))),0) FROM tenants t").fetchone()[0]
    con.close()
    expected = sum(len(c["turns"]) for c in convs[: n_seq + n_load])
    out["integrity_after_load"] = {"episodes_expected": expected, "episodes_stored": n_eps, "duplicate_turns": dup, "usage_counter_drift_bytes": drift}
    return out


def scale_latency(convs: list[dict[str, Any]], workdir: Path, sizes: tuple[int, ...] = (1_000, 5_000, 20_000)) -> list[dict[str, Any]]:
    """Read latency for ONE user as their store grows. Both systems scan every stored vector."""
    rng = random.Random(3)
    pool = [t for c in convs for t in c["turns"]]
    queries = [q["query"] for c in convs[:40] for q in c["questions"]][:200]
    svc = make_service(workdir / "scale.db")
    tid = svc.create_tenant("scale", tenant_id="scale")["tenant_id"]
    vec = NaiveVectorMemory(svc.embedder)
    out = []
    n = 0
    ts = 1_760_000_000.0
    for size in sizes:
        while n < size:
            t = rng.choice(pool)
            ts += 30.0
            svc.write_turn(tid, TurnWrite("u", f"s{n // 50}", t["role"], t["text"], ts, turn_index=n), f"scale|{n}")
            vec.write(tid, "u", t["role"], t["text"], ts)
            n += 1
        sm, vm = [], []
        for q in queries:
            t0 = time.perf_counter()
            svc.search(tid, SearchRequest("u", q, k=5, now=ts))
            sm.append((time.perf_counter() - t0) * 1000.0)
            t0 = time.perf_counter()
            vec.search(tid, "u", q, 5)
            vm.append((time.perf_counter() - t0) * 1000.0)
        out.append({"turns_stored_for_user": size, "memory_service_read": lat_summary(sm), "naive_vector_read": lat_summary(vm)})
    svc.db.close()
    return out


# ----------------------------------------------------------------------------- main


def strip_private(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: strip_private(v) for k, v in obj.items() if not k.startswith("_")}
    if isinstance(obj, list):
        return [strip_private(v) for v in obj]
    return obj


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="use only the first N conversations")
    ap.add_argument("--out", type=Path, default=RESULTS / "results.json")
    ap.add_argument("--skip-http", action="store_true")
    args = ap.parse_args()
    t_start = time.time()
    convs = load()
    if args.limit:
        convs = convs[: args.limit]
    manifest = json.loads((OUT_DIR / "manifest.json").read_text())
    workdir = Path(tempfile.mkdtemp(prefix="ams-bench-"))
    log(f"{len(convs)} conversations, {sum(len(c['turns']) for c in convs)} turns, work dir {workdir}")

    systems: dict[str, Any] = {}
    log("baselines")
    baselines = run_baselines(convs)
    systems.update(baselines)
    log("memory service (scripted extractor, 5% miss / 2% wrong value)")
    systems["memory_service"], svc, owned = run_service(convs, workdir / "svc.db", False, **NOISY)
    log("cross-tenant probes")
    leakage = leakage_probes(convs, svc, owned, baselines)
    svc.db.close()
    log("memory service + consolidation")
    systems["memory_service_consolidated"], svc2, _ = run_service(convs, workdir / "svc_cons.db", True, **NOISY)
    svc2.db.close()
    log("memory service (scripted extractor, 0% error)")
    systems["memory_service_ideal_extractor"], svc3, _ = run_service(convs, workdir / "svc_ideal.db", False)
    svc3.db.close()

    out: dict[str, Any] = {
        "meta": {
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "python": sys.version.split()[0], "platform": platform.platform(),
            "machine": platform.machine(), "dataset": manifest, "conversations_used": len(convs),
            "model": SCRIPTED_LABEL,
            "model_note": "Fact extraction and session summarisation use ScriptedClient: a regular-expression parser for the generator's sentence forms with seeded errors. No language model was called for this file.",
            "scripted_extractor": {"memory_service": NOISY, "memory_service_consolidated": NOISY, "memory_service_ideal_extractor": {"scripted_miss_rate": 0.0, "scripted_wrong_rate": 0.0}},
            "embedder": "hashing-bow-256 (feature hashing of words, bigrams and character trigrams; not a learned embedding model)",
            "sliding_window_n": WINDOW_N,
            "depends_on_scripted_model": ["recall_at_k", "current_version", "as_of_version", "contested_fact", "contradiction_detection", "entity_resolution", "storage of memory_service variants"],
            "independent_of_model": ["latency", "leakage", "faults.crash_restart", "baseline rows (sliding_window, naive_vector)"],
        },  # fmt: skip
        "systems": systems,
        "leakage": leakage,
    }
    if not args.skip_http:
        log("HTTP latency and concurrent load")
        out["http"] = http_latency(convs, workdir)
    log("read latency vs store size")
    out["scale"] = scale_latency(convs, workdir)
    log("fault: crash / restart")
    crash_convs = [c for c in convs if c["tenant"] == convs[0]["tenant"]][:3]
    out["faults"] = {"crash_restart": faults.crash_restart(crash_convs, workdir)}
    log("fault: contradictory stream")
    out["faults"]["contradictory_stream"] = faults.contradictory_stream(workdir)
    log("fault: budget exhaustion")
    out["faults"]["budget_exhaustion"] = faults.budget_exhaustion([c for c in convs if c["tenant"] == convs[0]["tenant"]], workdir)
    out["meta"]["duration_s"] = round(time.time() - t_start, 1)
    out["meta"]["generated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")

    out = strip_private(out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    if not args.limit:
        (ROOT / "ui" / "data").mkdir(parents=True, exist_ok=True)
        shutil.copy(args.out, ROOT / "ui" / "data" / "results.json")
    shutil.rmtree(workdir, ignore_errors=True)
    log(f"wrote {args.out} in {out['meta']['duration_s']} s")


if __name__ == "__main__":
    main()

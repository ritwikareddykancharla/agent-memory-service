# Agent memory service

**Live UI:** https://d3ou6cyk65v5bp.cloudfront.net · **Design:** [doc/system_design.md](doc/system_design.md) · **Diagram:** [doc/architecture.excalidraw](doc/architecture.excalidraw)

Memory for conversational agents, built as a standalone HTTP service with its own API instead of a module inside one agent. An agent posts each conversation turn to the service and asks it what is relevant before answering. The service keeps three stores per user:

- **Short-term**: a bounded window of the most recent turns of each session.
- **Episodic**: every past turn with its timestamp, importance and embedding, and later a summary per old session.
- **Semantic**: facts about entities (`entity, attribute, value`) with a validity range, so that a newer value supersedes an older one and the older one stays readable as history.

The write path resolves entity names to one record, applies temporal updates, and flags a statement that conflicts with a stored fact instead of silently overwriting it. A scheduled job consolidates old sessions into summaries and forgets by decay and by a per-tenant byte budget. Every row belongs to a tenant, and the tenant comes only from the API key. Retrieval blends relevance, recency and importance and returns the score breakdown with each result.

The repository also contains the two baselines it is measured against (a sliding window of the last N turns, and a vector search with no temporal handling), a seeded dataset generator, a benchmark runner with four injected failures, and a static inspector UI.

## Architecture

```mermaid
flowchart LR
    agent[Agent or any client] -->|X-API-Key, Idempotency-Key| api[HTTP API<br/>FastAPI]

    subgraph write [Write path: POST /v1/memory/turns]
        extract[Extract facts<br/>LLMClient] --> embed[Embed text<br/>Embedder]
        embed --> txn[One transaction:<br/>episode, window row,<br/>entity resolution, fact versions,<br/>contradictions, budget,<br/>idempotency record]
    end

    subgraph read [Read path: POST /v1/memory/search]
        link[Link entities<br/>in the query] --> rank[Score = relevance<br/>+ recency + importance]
    end

    subgraph sched [Scheduler]
        cons[Consolidation<br/>old sessions to summaries]
        forget[Forgetting<br/>decay and byte budget]
    end

    subgraph db [SQLite or PostgreSQL, every row keyed by tenant]
        st[(Short-term store)]
        ep[(Episodic store)]
        sem[(Semantic store:<br/>entities, fact versions,<br/>contradictions)]
        idem[(Idempotency log)]
    end

    api --> extract
    api --> link
    txn --> st & ep & sem & idem
    rank --> ep & sem
    cons --> ep & sem
    forget --> ep & sem

    api -. process killed mid-write:<br/>transaction rolls back .-> txn
    agent -. restart, retry with the same key:<br/>answered from the log or executed once .-> api
```

- Low-level design, data model, sequence diagrams and failure modes: [`doc/system_design.md`](doc/system_design.md)
- API specification: [`doc/api.md`](doc/api.md)
- Editable diagram (opens at excalidraw.com): [`doc/architecture.excalidraw`](doc/architecture.excalidraw)

## Quickstart

Requires Python 3.12 or newer and [uv](https://docs.astral.sh/uv/). No credentials are needed: the default extractor is the scripted model and the default embedder is local.

```bash
uv sync
uv run pytest -q                                   # unit and integration tests
uv run uvicorn agent_memory.api:app_factory --factory --port 8000
# inspector UI:  http://localhost:8000/      OpenAPI:  http://localhost:8000/docs
```

```bash
# create a tenant, write two turns, ask a question
KEY=$(curl -s -X POST localhost:8000/v1/admin/tenants -H 'X-Admin-Key: dev-admin-key' \
        -H 'content-type: application/json' -d '{"name":"demo"}' | python3 -c 'import sys,json;print(json.load(sys.stdin)["api_key"])')

curl -s -X POST localhost:8000/v1/memory/turns -H "X-API-Key: $KEY" -H 'content-type: application/json' \
  -d '{"user_id":"u1","session_id":"s1","role":"user","turn_index":0,"text":"My employer is Onyx Biotech."}'
curl -s -X POST localhost:8000/v1/memory/turns -H "X-API-Key: $KEY" -H 'content-type: application/json' \
  -d '{"user_id":"u1","session_id":"s1","role":"user","turn_index":1,"text":"Update: my employer is now Ember Foods."}'

curl -s -X POST localhost:8000/v1/memory/search -H "X-API-Key: $KEY" -H 'content-type: application/json' \
  -d '{"user_id":"u1","query":"Who is my employer?","k":3}'
```

Reproduce the measurements:

```bash
uv run python -m bench.generate_dataset     # rewrites bench/dataset/ from the fixed seed; output is byte-identical
uv run python -m bench.run_benchmark        # about 5 minutes; writes bench/results/results.json and ui/data/results.json
uv run python -m bench.record_trace         # writes ui/data/trace.json for the inspector
uv run python -m bench.render_readme        # rewrites the results sections of this file from the JSON
AWS_PROFILE=<profile> ./bench/run_bedrock.sh   # optional: small real-model run on Amazon Bedrock
```

To use a real model for extraction in the running service, set `AMS_LLM=bedrock` (model from `BEDROCK_LLM_MODEL_ID`, region from `AWS_REGION`, credentials from the standard AWS environment).

## Results

Two kinds of numbers are reported, and they are kept apart.

- **Real measurements of this code** that involve no model: crash recovery, tenant isolation, latency, throughput, storage, budget enforcement.
- **Numbers that depend on fact extraction.** In the main benchmark, extraction is done by a **scripted model (deterministic simulation)**, not a language model. These numbers show how the store logic behaves given an extractor of a stated quality. They are not a claim about any language model. A small run with a real model on Amazon Bedrock is reported separately below.

<!-- results:start -->
Generated by `bench/render_readme.py` from `bench/results/results.json` (run finished 2026-12-08T22:01:43+0530, 304.9 s, macOS-26.6.2-arm64-arm-64bit-Mach-O, Python 3.13.15).

Dataset: 520 conversations, 3,413 sessions, 47,000 turns, 9,278 questions with known answers, seed 20261208.

### Measurements that do not depend on a model

| Injected failure | Result |
|---|---|
| Server killed 26 times during 292 writes, restarted, client retried with the same key | 0 partial or duplicate rows; 0 duplicate episodes; 0 acknowledged writes lost; stored state identical to an uninterrupted run: yes; restart to first answer p50 437.8 ms, max 687.7 ms |
| Same kill schedule with the transaction and idempotency record switched off (comparison) | 30 partial or duplicate rows; 22 duplicate episodes; 23,399 extra bytes counted against the tenant |
| 6,133 read attempts through the HTTP API with another tenant's key | 0 responses contained another tenant's data; 0 victim records changed |

| Memory service over HTTP (uvicorn on localhost, model time excluded) | p50 | p95 | p99 | Requests |
|---|---:|---:|---:|---:|
| Write, one client | 2.29 ms | 3.48 ms | 5.20 ms | 3,812 |
| Read, one client | 3.22 ms | 4.40 ms | 7.92 ms | 759 |
| Write, 16 concurrent clients | 7.87 ms | 123 ms | 468 ms | 5,642 |
| Read, 16 concurrent clients | 11.49 ms | 70.15 ms | 354 ms | 1,389 |

Under the concurrent load: 455.3 requests per second across 7 tenants, 0 errors, 9,454 of 9,454 turns stored, 0 duplicates.

| Turns stored for one user | Memory service read p50 | p95 | Naive vector read p50 | p95 |
|---|---:|---:|---:|---:|
| 1,000 | 6.75 ms | 10.98 ms | 0.185 ms | 0.266 ms |
| 5,000 | 35.51 ms | 51.47 ms | 0.784 ms | 0.995 ms |
| 20,000 | 88.94 ms | 133 ms | 2.36 ms | 3.32 ms |

| Measure | Sliding window (baseline) | Naive vector search (baseline) | Memory service | Memory service + consolidation | Memory service, extractor with 0% error |
|---|---:|---:|---:|---:|---:|
| Write p50, in process | 0.001 ms | 0.029 ms | 0.362 ms | 0.381 ms | 0.341 ms |
| Write p95, in process | 0.001 ms | 0.064 ms | 1.10 ms | 1.18 ms | 0.868 ms |
| Read p50, in process | 0.004 ms | 0.041 ms | 1.45 ms | 1.21 ms | 1.33 ms |
| Read p95, in process | 0.011 ms | 0.132 ms | 3.31 ms | 1.80 ms | 2.04 ms |
| Stored payload, all users | 0.38 MB | 47.73 MB | 60.73 MB | 34.95 MB | 61.50 MB |

The storage row for the three memory-service columns depends on the scripted model, because the number of stored facts does. The baselines keep everything in process memory and have no durability, which is most of why their latencies are lower.

### Measurements that depend on the scripted model (deterministic simulation)

Fact extraction and session summaries in this section were produced by `ScriptedClient`, a regular-expression parser for the dataset's sentence forms with seeded errors. No language model was called. The two "Memory service" columns drop 5.0% of facts and give 2.0% a wrong value on purpose; the last column has no injected error and shows the store logic alone. The sliding window holds 20 turns and is credited with its whole window at every k. Both baselines are unaffected by the scripted model.

| Measure | Sliding window (baseline) | Naive vector search (baseline) | Memory service | Memory service + consolidation | Memory service, extractor with 0% error |
|---|---:|---:|---:|---:|---:|
| Recall@1 of planted facts | 42.6% | 66.8% | 80.3% | 81.8% | 85.5% |
| Recall@5 | 42.6% | 90.0% | 91.4% | 92.5% | 95.3% |
| Recall@10 | 42.6% | 92.2% | 95.4% | 96.3% | 98.1% |
| Recall@5, question shares no words with the fact | 41.8% | 4.1% | 46.7% | 46.1% | 48.9% |
| Current-version accuracy | 60.3% | 28.1% | 89.7% | 90.7% | 96.0% |
| Answered with an outdated version | 0.0% | 62.8% | 6.9% | 6.0% | 1.1% |
| Version valid at an earlier time (as-of) | 7.1% | 64.2% | 95.3% | 97.2% | 98.6% |
| Current value kept after a conflicting claim | 6.3% | 39.5% | 85.0% | 87.3% | 91.4% |
| Contradiction detection precision | not supported | not supported | 91.2% | 91.7% | 99.1% |
| Contradiction detection recall | not supported | not supported | 88.0% | 89.6% | 97.3% |

Recall@5 by distance:

| Turns between evidence and question | Sliding window (baseline) | Naive vector search (baseline) | Memory service | Memory service + consolidation | Memory service, extractor with 0% error |
|---|---:|---:|---:|---:|---:|
| 1-10 (n=1,754) | 100.0% | 89.7% | 95.4% | 95.5% | 99.2% |
| 11-20 (n=1,412) | 100.0% | 89.9% | 94.3% | 94.0% | 98.8% |
| 21-40 (n=1,684) | 0.0% | 89.7% | 91.5% | 91.8% | 94.6% |
| 41-80 (n=2,071) | 0.0% | 90.7% | 87.9% | 90.4% | 91.7% |
| 81+ (n=503) | 0.0% | 89.9% | 82.9% | 88.3% | 89.7% |

Contradictory stream (scripted, 0% error (isolates store logic)): 605 statements about 5 facts, 357 of them conflicting claims and 70 real updates. Flagging precision 100.0%, recall 100.0%; 0 current-value changes not caused by a real update; 5 of 5 facts correct at the end; 89 fact rows at the end (history capped at 20 versions per fact). Mean share of the facts answered with the current value over the checkpoints: memory service 100.0%, naive vector 10.0%, sliding window 26.7%.

Consolidation replaced 28,266 turn episodes with 2,202 session summaries (28.73 MB to 2.48 MB for those sessions) and recovered 535 facts the extractor had missed at write time.

Entity resolution: 2,066 entities in the dataset; 91.5% ended as exactly one record, 175 were split across more than one record, 0 records merged two different entities.

Budget exhaustion (scripted, 0% error): one tenant, 10 conversations, 984 turns, written under shrinking byte budgets. The first six columns do not depend on a model; the last three do.

| Budget (share of unconstrained use) | Peak use of budget | Episodes evicted | Old versions evicted | Writes refused (507) | Rows left by refused writes | Current facts kept | Recall@5 | Current-version accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| No budget | n/a | 0 | 0 | 0 | 0 | 202 | 93.7% | 94.6% |
| 100% (1321.4 KB) | 100.0% | 0 | 0 | 0 | 0 | 202 | 93.7% | 94.6% |
| 50% (660.7 KB) | 100.0% | 647 | 0 | 0 | 0 | 202 | 93.7% | 94.6% |
| 25% (330.3 KB) | 100.0% | 960 | 0 | 0 | 0 | 202 | 95.6% | 98.2% |
| 10% (132.1 KB) | 100.0% | 873 | 50 | 111 | 0 | 129 | 60.1% | 64.3% |
| 5% (66.1 KB) | 99.9% | 772 | 27 | 212 | 0 | 64 | 31.6% | 35.7% |
| 2% (26.4 KB) | 98.7% | 708 | 10 | 276 | 0 | 25 | 13.3% | 16.1% |
<!-- results:end -->

### What the numbers say

- A sliding window answers everything inside its window and nothing outside it. It cannot answer "what was the value earlier" at all once the earlier statement has left the window.
- Plain vector search finds planted facts at any distance, but when a fact has changed it returns every version with nothing to tell them apart, so it frequently puts an outdated version first. That is the gap the semantic store closes: it returns the version marked current, and old statements still exist as history.
- The service is slower than both baselines on every latency row. The baselines are Python lists in process memory with no durability and no tenant boundary; the service does a transactional SQLite write per turn and reads vectors from SQLite per query. Read latency grows with the number of episodes stored for a user (see the scale table). Consolidation and forgetting bound that number; there is no vector index.
- Without consolidation the service stores more bytes than plain vector search, because it keeps facts in addition to turns. With consolidation it stores less.
- Questions that share no words with the stored fact are answered poorly by every system here. The local embedder hashes words and character n-grams; it has no notion of meaning. The service does better than plain vector search on those questions only because entity linking and the fact's attribute name give it something to match on.
- Entity resolution leaves some entities split across two records, mostly when a short name ("Keiko") is used before anything links it to the full name. It did not merge two different entities in this dataset.

## Real-model run on Amazon Bedrock

The run below used real model calls. It is deliberately small (one conversation) to keep the cost low, so read the counts and do not compare its rates with the scripted run.

<!-- bedrock:start -->
### Amazon Bedrock us.anthropic.claude-sonnet-4-6 (real model calls)

From `bench/results/bedrock_us-anthropic-claude-sonnet-4-6.json` (run finished 2026-12-08T22:01:47+0530, region us-west-2). One dataset conversation (`t40-u00`, 64 turns, 32 user turns) was written and queried through the service with fact extraction and session summaries done by the real model. One conversation. Too small for rates to be compared with the 520-conversation scripted run; read the counts.

| Measure | Count |
|---|---:|
| Fact statements extracted with the right value | 23 of 24 |
| Also classified correctly as statement, update or correction | 22 of 24 |
| Filler or distractor turns that produced a fact | 0 of 8 |
| Conflicting claims flagged | 1 of 1 (1 flagged in total) |
| Model calls | 33 (10,981 input tokens, 1,711 output tokens) |
| Model call latency | p50 968 ms, p95 2206 ms |
| Estimated cost | $0.0586 at $3.0 / $15.0 per million input / output tokens (assumed list price) |

| First match is the expected value (this one conversation) | Unchanged fact | Current version | Earlier version | Conflicted fact |
|---|---:|---:|---:|---:|
| Memory service, Bedrock extractor | 12 of 12 | 3 of 3 | 1 of 1 | 1 of 1 |
| Memory service, scripted extractor (0% error) | 12 of 12 | 3 of 3 | 1 of 1 | 1 of 1 |
| Naive vector search | 12 of 12 | 1 of 3 | 1 of 1 | 0 of 1 |
| Sliding window | 4 of 12 | 3 of 3 | 1 of 1 | 0 of 1 |
<!-- bedrock:end -->

## Injected failures

All four are run by `bench/run_benchmark.py` (code in `bench/faults.py` and `leakage_probes`), and all four are also covered by tests.

| Failure | How it is injected | What is checked |
|---|---|---|
| Restart in the middle of a write | `AMS_FAULT=<point>:<n>` makes the server call `os._exit(137)` at one of five points inside the write (after the episode insert, after the window update, after the facts, just before commit, just after commit). Further kills are `SIGKILL` sent at random moments. The server is restarted and the client retries with the same idempotency key. | Row-by-row comparison of the final database with an uninterrupted control run: no partial rows, no duplicates, no lost acknowledged write. The same schedule is repeated with the transaction and idempotency record disabled to show what they prevent. |
| Contradictory fact stream | Hundreds of statements about five facts, most of them claiming a wrong value with no sign of a change, mixed with real updates and restatements. | Every conflicting claim is flagged, the current value changes only on a real update, and the number of stored rows stays bounded. |
| Memory budget exhausted | One tenant's data is written under budgets from 100% down to 2% of what it needs. | Stored bytes never exceed the budget; eviction order is episodes, then old fact versions, then conflicting claims; current facts are never evicted; when they alone no longer fit, the write is refused with HTTP 507 and leaves no rows. |
| Cross-tenant read attempts | Every tenant's key is used against the next tenant's data: searches for the victim's exact secret value, fetches by id, spoofed tenant fields, list calls with the victim's user id. User ids repeat across tenants on purpose. | No response contains a victim id or the victim's unique badge code. |

## Engineering trade-offs

**One transaction per write, model work outside it.** Extraction and embedding happen before the transaction opens, so a slow model call never holds the write lock. Everything a turn changes, including the idempotency record, commits together or not at all. The cost: SQLite allows one writer, so concurrent writes queue (visible in the p95 and p99 under concurrent load). PostgreSQL would remove that limit; the code path exists but was not run.

**Idempotency instead of exactly-once delivery.** The service cannot know whether a client saw the response before a crash. It makes the retry safe: a key that committed returns the stored response, a key that did not commits once. Callers must send a stable key or a `turn_index`; a write without either is refused instead of being accepted with a random key.

**Flag a conflict instead of trusting the newest statement.** A different value replaces the current one only when the statement says something changed ("now", "moved to", "actually ... not ..."). Otherwise the current value is kept, the claim is stored as contested and a contradiction is opened for the caller to resolve. This protects against a mistaken or quoted statement overwriting a correct fact; the cost is that a real change stated without any cue is treated as a conflict until someone resolves it. That decision depends on the extractor labelling the cue correctly, which is the part a real model affects most.

**Assistant turns are not evidence.** Facts are extracted from user turns only, so that a model's own wrong statement cannot enter the semantic store. The assistant turn is still kept as an episode.

**Facts are never evicted to make room; writes are refused instead.** Under a byte budget the service gives up episodes first, then old versions, then contested claims. When current facts alone exceed the budget it returns 507. Quietly dropping what the user told it would be the worse failure.

**Consolidation trades detail for space.** Old sessions become one summary plus the facts extracted from them. The raw turns are deleted, so the exact wording is gone. The user's most recent session is never consolidated. For a one-turn session the summary can be slightly larger than the turn it replaces.

**A fixed scoring formula instead of a learned ranker.** `score = 0.55 relevance + 0.20 recency + 0.25 importance`, with relevance mixing cosine similarity and an entity-link match. It is inspectable (the API returns every component) and has no training data requirement, but the weights were set by hand on this dataset's trial runs and are not tuned for any real workload. A conflicting claim is multiplied by 0.6 so that it does not outrank the fact it disputes.

**A hashing embedder as the default.** It needs no credentials or model download and is deterministic, which the benchmark needs. It matches words, not meaning. The `Embedder` interface has a Bedrock Titan implementation for real use; that implementation was not run.

**Brute-force vector scan per user.** Simple and exact, and adequate while consolidation and forgetting keep a user's episode count in the low thousands. It is linear in store size and reads vectors from the database on every query; the scale table shows the cost. An index (pgvector on PostgreSQL, or an in-process cache of vectors) is the next step.

**Entity resolution is rule-based.** Exact alias, acronym, token subset, then a fuzzy match, then a new record; when a later mention bridges two records they are merged. It never merged two distinct entities in the benchmark, at the price of leaving some entities split. It has no access to context beyond the name.

## What this demonstrates

The points below quote public job postings and say which part of this repository corresponds to each.

- Capital One (the role title includes Agent Memory): "Experience developing AI and ML algorithms or technologies (e.g. LLM Inference, Similarity Search and VectorDBs, Guardrails, Memory)". The whole repository is a memory service; similarity search is `src/agent_memory/retrieval.py` and `embedding.py`; the write-side checks (conflict flagging, tenant isolation, budget refusal) are in `facts.py`, `service.py` and `forgetting.py`.
- ServiceNow: "conversational memory management" and "context engineering". The three stores, consolidation and forgetting are the memory management; `POST /v1/memory/search` returning a ranked, explained set of items plus the session window is what an agent would place in its context.
- Salesforce: "multi-step, tool-using AI agents (planning, reasoning, memory, tool invocation)". This is the memory component of such an agent, exposed over HTTP so that it can be called as a tool by any agent.
- Deloitte: "Cognitive Search & Vector DBs (retrieval, memory, context for agents)". Retrieval over embedded episodes and facts with entity linking, compared against a plain vector search baseline.
- Deloitte: "tool calling, routing, memory, and human-in-the-loop workflows". Contradictions are not auto-resolved: they are listed at `GET /v1/contradictions` and closed by `POST /v1/contradictions/{id}/resolve`, which is the point where a person or the agent decides.

## Not verified

- **Docker**: `Dockerfile` and `docker-compose.yml` were written without Docker available. They have not been built or run.
- **PostgreSQL**: the `postgresql://` storage path (`postgres` extra, `psycopg`) has not been run against a server. All tests and measurements use SQLite.
- **Titan embedder**: `TitanEmbedder` has not been called.
- **CI**: `.github/workflows/ci.yml` has not been executed on GitHub.
- Latency numbers come from one laptop while other processes were running; treat them as order-of-magnitude.

## Repository layout

```
src/agent_memory/           service: api, write_path, entities, facts, retrieval, consolidation, forgetting, db, llm, embedding
src/agent_memory/baseline/  sliding_window.py, naive_vector.py
tests/unit/  tests/integration/
bench/generate_dataset.py   seeded generator        bench/dataset/   generated conversations and manifest
bench/run_benchmark.py      benchmark runner        bench/faults.py  injected failures
bench/record_trace.py       recorded run for the UI bench/run_bedrock.sh  real-model subset
bench/render_readme.py      writes the results sections of this file from bench/results/*.json
bench/results/              results.json, bedrock_<model>.json
ui/                         index.html, app.js, styles.css, data/
doc/                        system_design.md, api.md, architecture.excalidraw
```

## License

MIT. See [`LICENSE`](LICENSE).

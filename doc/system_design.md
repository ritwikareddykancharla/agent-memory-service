# System design

Low-level design of the agent memory service: components, data model, the write and read sequences, maintenance, and what happens under each failure. The API is specified in [`api.md`](api.md). An editable version of the diagram below is in [`architecture.excalidraw`](architecture.excalidraw).

## 1. Components

```mermaid
flowchart LR
    agent[Agent or any client] -->|X-API-Key, Idempotency-Key| api[HTTP API<br/>api.py]

    subgraph write [Write path: write_path.py]
        extract[extraction.py<br/>LLMClient] --> embed[embedding.py<br/>Embedder]
        embed --> txn[One transaction:<br/>episode, window row,<br/>entities.py, facts.py,<br/>forgetting.enforce_budget,<br/>idempotency record]
    end

    subgraph read [Read path: retrieval.py]
        link[Link entities<br/>in the query] --> rank[Score = relevance<br/>+ recency + importance]
    end

    subgraph sched [Scheduler thread]
        cons[consolidation.py]
        forget[forgetting.py]
    end

    subgraph db [db.py: SQLite or PostgreSQL, every row keyed by tenant]
        st[(working_memory)]
        ep[(episodes)]
        sem[(entities, entity_aliases,<br/>facts, contradictions)]
        idem[(write_log)]
        ten[(tenants)]
    end

    api --> extract
    api --> link
    txn --> st & ep & sem & idem & ten
    rank --> ep & sem
    cons --> ep & sem
    forget --> ep & sem & ten

    api -. process killed mid-write:<br/>transaction rolls back .-> txn
    agent -. restart, retry with the same key:<br/>answered from write_log or executed once .-> api
```

| Module | Responsibility |
|---|---|
| `api.py` | FastAPI routes, request validation, API key to tenant, error mapping (404, 401, 507), static UI. |
| `service.py` | `MemoryService`: the only object the API and the benchmark talk to. Every method takes a tenant id. |
| `write_path.py` | One turn into all three stores inside one transaction. |
| `extraction.py`, `llm.py` | Prompts and parsing for fact extraction and session summaries. `LLMClient` protocol with `BedrockClient` (Converse API) and `ScriptedClient` (deterministic simulation with seeded miss, wrong-value and error rates). |
| `embedding.py` | `Embedder` protocol with `HashingEmbedder` (local) and `TitanEmbedder` (Bedrock). |
| `entities.py` | Entity resolution and merging. |
| `facts.py` | Temporal fact versioning and contradiction detection. |
| `retrieval.py` | Candidate selection, scoring, score breakdown, as-of reads. |
| `consolidation.py` | Old sessions to summary episodes plus re-extracted facts. |
| `forgetting.py` | Decay-based forgetting and byte-budget enforcement. |
| `db.py` | Schema, connections, transactions, deterministic ids. |
| `faults.py` | Crash points used by the crash-recovery test and benchmark. |
| `baseline/` | `SlidingWindowMemory`, `NaiveVectorMemory`. |

## 2. Data model

All tables carry `tenant_id`, and all except `tenants` and `maintenance_log` carry `user_id`. A unit test parses every SQL statement in `src/` and fails if one touches a tenant-scoped table without a `tenant_id` predicate.

```mermaid
erDiagram
    tenants ||--o{ episodes : owns
    tenants ||--o{ write_log : owns
    episodes ||--o| working_memory : "recent turns"
    entities ||--o{ entity_aliases : "known as"
    entities ||--o{ facts : "about"
    facts ||--o{ contradictions : "disputed by"
    episodes ||--o{ facts : "source of"

    tenants { text tenant_id PK
              text api_key_hash
              bigint budget_bytes
              bigint used_bytes }
    write_log { text tenant_id PK
                text idem_key PK
                text response }
    working_memory { text session_id PK
                     int turn_index PK
                     text role
                     text text }
    episodes { text id PK
               text session_id
               text kind "turn or summary"
               text state "active, stale, contested, consolidated, forgotten"
               float ts
               float importance
               blob embedding
               text extraction "ok, failed, skipped"
               int bytes }
    entities { text id PK
               text canonical_name
               text kind "self, person, org" }
    entity_aliases { text alias_norm PK
                     text entity_id
                     text method }
    facts { text id PK
            text entity_id
            text attribute
            text value
            text status "current, superseded, retracted, contested"
            float valid_from
            float valid_to
            text superseded_by
            text source_episode_id
            int confirmations }
    contradictions { text id PK
                     text existing_fact_id
                     text incoming_fact_id
                     int occurrences
                     text status "open or resolved" }
```

Notes:

- **Short-term store** is `working_memory`: at most `window_turns` rows per session; older rows are deleted in the same transaction that inserts a new one.
- **Episodic store** is `episodes`. A consolidated turn becomes a tombstone (state `consolidated`, text and vector removed, `consolidated_into` set to the summary's id), and a forgotten episode that a fact still cites becomes one too (state `forgotten`), so that facts keep a valid `source_episode_id`.
- **Semantic store** is `entities`, `entity_aliases`, `facts`, `contradictions`. A fact is one version: at most one row per (entity, attribute) has status `current` for single-valued attributes. `valid_from` and `valid_to` are event times taken from the turn's `ts`, not write times.
- **Ids are deterministic** hashes of their natural key (for an episode: tenant, user, session, turn index). Re-executing a write produces the same ids, which is what lets the crash test compare a crashed run with a control run row by row.
- `tenants.used_bytes` is a running counter of text plus vector bytes, updated in the same transaction as the rows it counts. `GET /v1/usage` also recomputes it from the rows so drift can be detected.

## 3. Write path

```mermaid
sequenceDiagram
    participant C as Client
    participant A as API
    participant M as LLMClient
    participant D as Database

    C->>A: POST /v1/memory/turns (Idempotency-Key)
    A->>D: read write_log for (tenant, key)
    alt key already committed
        D-->>A: stored response
        A-->>C: 200, deduplicated: true
    else new key
        A->>M: extract facts (user turns only)
        M-->>A: facts, or error (turn is still stored)
        A->>A: embed turn text and each fact
        A->>D: BEGIN IMMEDIATE
        A->>D: re-check write_log (another request may have won)
        A->>D: insert episode, upsert window row and trim
        loop each extracted fact
            A->>D: resolve entity (alias, acronym, subset, fuzzy, new, merge)
            A->>D: apply fact (insert, reinforce, supersede, contradiction, ...)
        end
        A->>D: enforce byte budget (evict, or raise and roll back)
        A->>D: insert write_log row with the response
        A->>D: COMMIT
        A-->>C: 200 with ops
    end
```

### Entity resolution

A mention is normalised (case, punctuation, titles such as "Dr.", company suffixes such as "Inc") and matched in this order:

1. First person ("I", "my") or the user's own name: the user's `self` entity.
2. Exact alias already recorded.
3. Acronym of a multi-word entity ("NPL" for "Northwind Paper Logistics"), or the reverse.
4. Token subset: every token of the mention appears in exactly one entity's name ("Keiko" for "Keiko Yilmaz"), or the reverse.
5. Fuzzy match at ratio 0.85 or higher on names of similar length (spelling variants).
6. Otherwise a new entity.

When step 3 or 4 matches more than one entity, the mention is ambiguous and a new entity is created instead of guessing. When a mention matches one entity by one rule and is itself already the name of a second record (for example the full name arrives after both the first name and an acronym created separate records), the two records are merged: aliases, facts and contradictions move to the older record. Every alias stores the method that linked it.

### Fact versioning and contradictions

For an incoming `(entity, attribute, value, cue, ts)` against the stored versions of that entity and attribute:

| Stored state | Incoming | Result |
|---|---|---|
| Nothing | any | `insert` as current. |
| Attribute holds a set (hobby, allergy, ...) | new member | `add_value`. |
| Current value equals incoming | any | `reinforce`: confirmation count and time. |
| Incoming equals an open contested claim | any | `contradiction_repeat`: `occurrences` + 1. |
| Incoming `ts` is older than the current version's `valid_from` | any | `backfill_history`: stored as superseded with a closed range. The current value does not change. |
| Current value differs | cue `update` | `supersede`: old row gets status `superseded` and `valid_to = ts`; new row is current. |
| Current value differs | cue `correction` | `supersede`, but the old row's status is `retracted` (it was never true). |
| Current value differs | cue `assert` (no sign of a change) | `contradiction`: the current row is untouched, the claim is stored with status `contested`, and a contradiction row is opened. |

On a real `supersede`, contested claims against the old value are dropped and their contradictions are closed as `existing_superseded`. History is capped at `history_cap` versions per (entity, attribute); the oldest superseded rows are trimmed first.

## 4. Read path

```mermaid
sequenceDiagram
    participant C as Client
    participant A as API
    participant D as Database

    C->>A: POST /v1/memory/search {user_id, query, k, as_of?}
    A->>A: embed the query
    A->>D: aliases for (tenant, user): link entities named in the query
    A->>D: facts for (tenant, user): current, or the version valid at as_of
    A->>D: active episodes for (tenant, user): ts, importance, vector
    A->>A: score all candidates, drop an episode if its own fact is already in the list
    A->>D: update access counters for the returned episodes
    A-->>C: top k with score breakdown, plus the session window if asked
```

```
relevance = 0.7 * cosine(query, item) + 0.3 * entity_match
recency   = 0.5 ^ (age_days / recency_half_life_days)
score     = (w_rel * relevance + w_rec * recency + w_imp * importance) * contested_penalty
```

- `entity_match` is 1 when the item is about an entity linked in the query.
- Importance is assigned at write time: user turns that produced a fact are higher than filler, facts are higher than episodes, contested claims are lower.
- `contested_penalty` (0.6) applies to contested facts and to the episode that made the claim, so that a recent conflicting statement does not outrank the stored current value.
- With `as_of`, a fact is a candidate if `valid_from <= as_of < valid_to` (or `valid_to` is null), whatever its status today, and episodes later than `as_of` are excluded.
- Episodes are scored with one matrix product over the user's vectors; only the top `2k` rows are then read in full.

## 5. Maintenance

**Consolidation** (`POST /v1/maintenance/consolidate`, or the scheduler). For each session whose last turn is older than `consolidate_after_days` and which is not that user's latest session:

1. Ask the model for a summary of the session's turns. If that fails the session is left as it is and counted in `summaries_failed`.
2. Re-run extraction over the user turns and apply the facts with origin `consolidation`. Facts already stored come back as `known`; facts from turns whose extraction had failed are new and are counted in `facts_recovered`. A conflicting claim that was already judged (flagged, resolved, or dropped by a later update) is not raised again.
3. In one transaction: insert the summary episode, turn the raw turn episodes into tombstones, adjust `used_bytes`.

**Forgetting** (`POST /v1/maintenance/forget`, or the scheduler).

- Decay: `retention = importance * 0.5 ^ (days_since_last_use / retention_half_life_days) * (1 + 0.25 * ln(1 + access_count))`, where last use is the later of the episode's time and its last retrieval. Episodes older than `forget_min_age_days` whose retention is below `forget_threshold` are deleted.
- Budget: if `used_bytes > budget_bytes`, evict in this order until use is below `budget_low_watermark * budget`: episodes by lowest retention, then superseded and retracted fact versions (oldest first), then contested claims. Current facts are never evicted. If the budget still cannot be met, `BudgetExhausted` is raised. On the write path that rolls back the transaction and the API answers 507.
- Old `working_memory` and `write_log` rows are pruned in the same pass.

## 6. Tenant isolation

- The tenant id is derived from the SHA-256 hash of `X-API-Key` and passed as an explicit argument to every `MemoryService` method. No route reads a tenant id from the request.
- Every query on a tenant-scoped table filters on `tenant_id` (checked by a static unit test over the SQL in `src/`).
- Lookups by id for a row of another tenant raise `NotFound`, which maps to the same 404 body as an id that does not exist.
- List and window routes for a user id that exists only in another tenant return empty lists.
- Entity resolution, retrieval, consolidation and budget accounting are all per (tenant, user); there is no cross-tenant index or cache.

## 7. Failure modes

| Failure | Behaviour | Where it is tested or measured |
|---|---|---|
| Process dies before the transaction commits | Nothing of the turn is stored. The client's retry executes the write once. | `tests/integration/test_crash_recovery.py`; `bench/faults.py::crash_restart` |
| Process dies after commit, before the response is sent | The retry finds the key in `write_log` and gets the stored response; nothing is written twice. | same |
| Two requests with the same key at the same time | The second one waits for the write lock, re-checks `write_log` inside the transaction and returns the stored response. | Sequential repeat in `tests/unit/test_isolation_and_idempotency.py`; the concurrent case is exercised only by the load run in `bench/run_benchmark.py` (duplicate count), not by a dedicated test |
| Model call fails or returns unparseable output | The turn is stored with `extraction: failed`; consolidation re-extracts later. | `tests/unit/test_embedding_and_extraction.py`, `test_maintenance.py` |
| A stream of statements contradicting stored facts | Each is flagged; repeats increment a counter instead of adding rows; the current value changes only on a real update; history is capped. | `bench/faults.py::contradictory_stream` |
| Byte budget exceeded | Eviction in the order above; if current facts alone do not fit, 507 and no rows from the rejected write. | `bench/faults.py::budget_exhaustion`; `tests/unit/test_maintenance.py` |
| Read with another tenant's key | 404 for ids, empty lists for user ids, no data from the other tenant in search. | `tests/unit/test_isolation_and_idempotency.py`, `tests/integration/test_api.py`; `leakage_probes` in the benchmark |
| Statement arrives late (older `ts` than the current version) | Stored as history; the current value is not replaced. | `tests/unit/test_facts.py` |
| Database file lost | Not handled. There is one SQLite file and no replication; backups are the operator's job. | not tested |
| Clock skew between clients | Not handled. `ts` is trusted as given; a wrong `ts` can make an update look late-arriving. | not tested |

## 8. Benchmark dataset

`bench/generate_dataset.py` builds the dataset from a fixed seed. Each conversation is one user's multi-session history with labelled turns:

- **plant**: a fact stated once. **update**: a later value with a change cue. **correction**: "actually X, not Y". **contradiction**: a different value with no cue. **reaffirm**: the current value restated. **multi**: a member of a set-valued attribute.
- **distractor**: a sentence that mentions a value of the same kind but is not about the user or a known entity. **chitchat**: filler.
- Entities are referred to by full name, short name, acronym, title plus name, and occasional misspellings.
- **Questions** with a known expected value, the list of outdated values, the turn the evidence came from, and a type: recall, current version, as-of, contested. Some are phrased with the fact's own words and some without.

The generator runs a self-check (no accidental value collisions between facts, every question answerable from the turns) and writes `conversations.jsonl.gz` plus a `manifest.json` with counts and a SHA-256 of the data. `tests/unit/test_dataset.py` regenerates from the seed and compares with the checked-in file.

Scoring needs no model. A question is a hit at k if the expected value appears in the text of the top k results. For version questions the verdict looks at the first result that mentions any version of the fact: `correct` if it is the expected one, `stale` if it is another version, `none` if no version was retrieved.

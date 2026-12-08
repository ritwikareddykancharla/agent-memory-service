# API specification

Base URL: `http://localhost:8000`. All bodies are JSON. FastAPI also serves an OpenAPI document at `/openapi.json` and a browsable copy at `/docs`.

The example responses below were captured from a local run with the scripted extractor and are shortened where marked with `...`.

## Authentication and tenancy

| Header | Used by | Meaning |
|---|---|---|
| `X-API-Key` | every `/v1/...` route except `/v1/admin/...` | Identifies the tenant. Only a SHA-256 hash of the key is stored. |
| `X-Admin-Key` | `/v1/admin/...` | Must equal `AMS_ADMIN_KEY`. |
| `Idempotency-Key` | `POST /v1/memory/turns` | Optional if the body has `turn_index`. |

The tenant is taken from the API key and from nothing else. A `tenant_id` in the query string, body or any other header is ignored. `user_id` is scoped inside the tenant: two tenants can both have a user `u1` and never see each other's rows.

## Errors

Every error has the shape `{"detail": {"code": "...", "message": "..."}}`, except request validation errors, which use FastAPI's default 422 body.

| Status | `code` | When |
|---|---|---|
| 400 | `idempotency_required` | A turn was posted with neither an `Idempotency-Key` header nor a `turn_index`. |
| 401 | `unauthorized` | Missing or unknown `X-API-Key`, or wrong `X-Admin-Key`. |
| 404 | `not_found` | The id does not exist, or it belongs to another tenant. The two cases return the same body. |
| 422 | (FastAPI validation) | A field is missing, has the wrong type or is out of range. |
| 507 | `budget_exhausted` | The tenant's byte budget cannot fit the write even after evicting everything that may be evicted. The body also carries `used_bytes` and `budget_bytes`. Nothing from the rejected turn is stored. |

A model failure during fact extraction is not an error for the caller: the turn is stored, the response has `"extraction": "failed"`, and consolidation extracts facts from that turn later.

---

## Health

### `GET /healthz`

No authentication.

```json
{"status": "ok", "llm": "scripted", "llm_simulated": true,
 "llm_label": "scripted model (deterministic simulation)",
 "embedder": "hashing-bow-256", "storage": "sqlite"}
```

## Admin

### `POST /v1/admin/tenants`

Creates a tenant and returns its API key. The key is shown once.

Request: `{"name": "acme", "budget_bytes": 0}`. `budget_bytes` is optional; `0` means no budget.

Response `201`:

```json
{"tenant_id": "t_072f93c6bb80", "name": "acme",
 "api_key": "ams_CA5F2pkI...", "budget_bytes": 0}
```

### `PUT /v1/admin/tenants/{tenant_id}/budget`

Request: `{"budget_bytes": 500000}`. Response: `{"tenant_id": "...", "budget_bytes": 500000}`. `404` for an unknown tenant. The new budget is enforced on the next write or the next forgetting pass.

### `POST /v1/admin/maintenance`

Runs consolidation and forgetting for every tenant. This is what the scheduler thread calls when `AMS_MAINTENANCE_INTERVAL_S` is greater than zero. Optional body: `{"now": 1766000000}` to run as of a given time.

---

## Write path

### `POST /v1/memory/turns`

Stores one conversation turn in all three stores.

| Field | Type | Required | Notes |
|---|---|---|---|
| `user_id` | string | yes | 1 to 120 characters |
| `session_id` | string | yes | 1 to 120 characters |
| `role` | `user`, `assistant`, `system`, `tool` | yes | Facts are extracted from `user` turns only. |
| `text` | string | yes | 1 to 8000 characters |
| `turn_index` | integer | see below | Position of the turn in the session. |
| `ts` | number | no | Unix seconds when the turn happened. Defaults to the server clock. |
| `importance` | number 0 to 1 | no | Overrides the importance the service would assign. |
| `speaker_name` | string | no | The user's own name, so that "Dana" in a later turn can resolve to the user. |

Idempotency: the key is the `Idempotency-Key` header if present, otherwise `user_id + session_id + turn_index`. A repeat of a key that has already committed returns the stored response with `"deduplicated": true` and writes nothing. If neither is supplied the request is refused with `400`.

Response `200`:

```json
{
 "episode_id": "ep_f83ab8baf6772344a728",
 "session_id": "s2",
 "turn_index": 0,
 "extraction": "ok",
 "model": "scripted",
 "model_simulated": true,
 "ops": [
  {
   "op": "supersede",
   "entity_id": "en_e84c47ec279d404125de", "entity": "user",
   "mention": "self", "resolution": "self", "entity_created": false,
   "attribute": "employer", "value": "Ember Foods", "cue": "update",
   "fact_id": "f_6249ea81c84c4e4e7e7d",
   "previous_fact_id": "f_95d07afb72f0a7eb4139",
   "previous_value": "Onyx Biotech", "previous_status": "superseded",
   "history_trimmed": 0
  }
 ],
 "evicted": {"episodes_evicted": 0, "history_evicted": 0, "contested_evicted": 0, "bytes_freed": 0},
 "used_bytes": 4202,
 "deduplicated": false
}
```

`extraction` is `ok`, `failed` (model error; retried by consolidation) or `skipped` (not a user turn).

Each entry in `ops` is one extracted fact and what the semantic store did with it:

| `op` | Meaning |
|---|---|
| `insert` | First value for this entity and attribute. |
| `reinforce` | Same value as the current one. Confirmation count and timestamp are updated. |
| `supersede` | The statement signalled a change (`cue` is `update` or `correction`). The new value is current; the old one is kept with status `superseded` (update) or `retracted` (correction) and a closed validity range. |
| `contradiction` | A different value with no sign of a change. The current value stays; the claim is stored with status `contested` and a contradiction record is opened. `contradiction_id` and `existing_value` are returned. |
| `contradiction_repeat` | The same conflicting claim again. The open record's `occurrences` is incremented. |
| `add_value` | The attribute holds a set (for example `allergy`), and a new member was added. |
| `backfill_history` | The statement is older than the current version (late-arriving write). It is stored as history and does not change the current value. |
| `known` | Already stored; nothing changed. |

`resolution` says how the mention was matched to an entity: `self`, `speaker_name`, `exact_alias`, `acronym`, `token_subset`, `fuzzy`, `new`, with `_merged` appended when the mention linked two existing records into one and `_ambiguous` when more than one record matched and a new one was created instead.

Errors: `400 idempotency_required`, `401`, `422`, `507 budget_exhausted`.

---

## Read path

### `POST /v1/memory/search`

Returns the top `k` items across the semantic and episodic stores, each with its score and the parts the score was built from.

| Field | Type | Default | Notes |
|---|---|---|---|
| `user_id` | string | required | |
| `query` | string | required | 1 to 2000 characters |
| `k` | integer 1 to 50 | 5 | |
| `session_id` | string | none | If given, the response also includes that session's short-term window under `window`. |
| `as_of` | number | none | Unix seconds. Facts are evaluated as they stood at that time: the version whose validity range contains it. Episodes after it are excluded. |
| `include_history` | boolean | false | Also return superseded and retracted versions. |
| `stores` | list of `semantic`, `episodic` | both | |
| `weights` | object | server settings | `{"relevance": 0.55, "recency": 0.2, "importance": 0.25}`. They are normalised to sum to 1. |
| `now` | number | server clock | Time used for recency. Useful for replaying recorded data. |

Scoring:

```
relevance = 0.7 * cosine(query, item) + 0.3 * entity_match
recency   = 0.5 ^ (age_days / 30)
score     = (0.55 * relevance + 0.20 * recency + 0.25 * importance) * contested_penalty
```

`entity_match` is 1 when the item is about an entity named in the query, otherwise 0. `contested_penalty` is 0.6 for a conflicting claim and for the episode that made it, otherwise 1. All five constants are settings.

Response `200`:

```json
{
 "query": "Who is my employer?",
 "linked_entities": [{"entity_id": "en_e84c...", "canonical": "user", "matched": "first person", "method": "self"}],
 "embedder": "hashing-bow-256",
 "weights": {"relevance": 0.55, "recency": 0.2, "importance": 0.25, "entity_match_share": 0.3},
 "as_of": null,
 "candidates_scored": 4,
 "results": [
  {
   "store": "semantic", "id": "f_6249ea81c84c4e4e7e7d",
   "text": "user's employer: Ember Foods",
   "entity": "user", "attribute": "employer", "value": "Ember Foods",
   "status": "current", "valid_from": 1766728000.0, "valid_to": null,
   "source_episode_id": "ep_f83ab8baf6772344a728",
   "open_contradictions": ["c_53da254ff951a9adb812"],
   "score": 0.797875,
   "breakdown": {
    "relevance": 0.7853, "cosine": 0.6933, "entity_match": 1.0,
    "recency": 0.9548, "importance": 0.7, "age_days": 2.0,
    "weighted": {"relevance": 0.4319, "recency": 0.191, "importance": 0.175},
    "contested_penalty": 1.0
   }
  },
  {
   "store": "episodic", "id": "ep_71882daeffc3edcd7704",
   "text": "My employer is Maple Systems.",
   "session_id": "s2", "turn_index": 1, "role": "user", "kind": "turn",
   "status": "contested", "score": 0.464858,
   "breakdown": {"...": "...", "contested_penalty": 0.6}
  }
 ]
}
```

A current fact that has an open conflicting claim lists it under `open_contradictions`, so the caller can tell the agent that the value is disputed.

### `GET /v1/sessions/{session_id}/window?user_id=...`

The short-term store: the last `AMS_WINDOW_TURNS` turns of one session, oldest first.

```json
{"session_id": "s2", "max_turns": 12,
 "turns": [{"turn_index": 0, "role": "user", "text": "Update: my employer is now Ember Foods.",
            "ts": 1766728000.0, "episode_id": "ep_f83ab8baf6772344a728"}]}
```

An unknown session returns an empty `turns` list, not `404`, so the response does not reveal whether another tenant uses that session id.

---

## Inspection

| Route | Returns |
|---|---|
| `GET /v1/facts?user_id=...&status=...` | `{"facts": [...]}`. `status` is optional: `current`, `superseded`, `retracted`, `contested`. |
| `GET /v1/facts/{fact_id}` | One fact version. |
| `GET /v1/facts/{fact_id}/history` | `{"entity_id", "attribute", "versions": [...]}`: every version of the same entity and attribute, oldest first. |
| `GET /v1/episodes/{episode_id}` | One episode (without its vector). `404` after the episode has been compacted or forgotten. |
| `GET /v1/entities?user_id=...` | `{"entities": [...]}`, each with its `aliases` and the method that linked each alias. |
| `GET /v1/contradictions?user_id=...&status=...` | `{"contradictions": [...]}`. `status` is `open` or `resolved`. |
| `GET /v1/usage` | Stored bytes and row counts per store for the tenant, the budget, and a recomputed byte total for checking the counter. |

A fact version:

```json
{"id": "f_95d07afb72f0a7eb4139", "user_id": "u1", "entity_id": "en_e84c...",
 "attribute": "employer", "value": "Onyx Biotech", "cardinality": "one",
 "status": "superseded", "valid_from": 1765000000.0, "valid_to": 1766728000.0,
 "superseded_by": "f_6249ea81c84c4e4e7e7d", "source_episode_id": "ep_2da8...",
 "origin": "extraction", "confirmations": 1, "importance": 0.7, "bytes": 1044}
```

A contradiction:

```json
{"id": "c_53da254ff951a9adb812", "user_id": "u1", "attribute": "employer",
 "existing_fact_id": "f_6249...", "incoming_fact_id": "f_9e5d...",
 "existing_value": "Ember Foods", "incoming_value": "Maple Systems",
 "detected_ts": 1766814400.0, "source_episode_id": "ep_7188...",
 "occurrences": 1, "status": "open", "resolution": null}
```

### `POST /v1/contradictions/{contradiction_id}/resolve`

Request: `{"keep": "existing"}` or `{"keep": "incoming"}`.

- `existing`: the conflicting claim is deleted and the record is closed.
- `incoming`: the claim becomes the current value and the previous value becomes `superseded`.

`404` if the id is unknown or belongs to another tenant.

---

## Maintenance

### `POST /v1/maintenance/consolidate`

Optional body: `{"user_id": "u1", "now": 1766000000}`.

For every session of the tenant whose last turn is older than `AMS_CONSOLIDATE_AFTER_DAYS` (14) and which is not the user's most recent session: writes one summary episode, re-extracts facts from the turns (this recovers turns whose extraction failed), and removes the raw turn episodes.

```json
{"sessions": 1, "episodes_compacted": 1, "bytes_before": 1052, "bytes_after": 1084,
 "facts_recovered": 0, "summaries_failed": 0}
```

### `POST /v1/maintenance/forget`

Optional body: `{"now": 1766000000}`. Removes episodes whose retention has decayed below `AMS_FORGET_THRESHOLD`, then enforces the byte budget.

```json
{"decayed_episodes": 0, "decay_bytes_freed": 0, "episodes_evicted": 0,
 "history_evicted": 0, "contested_evicted": 0, "bytes_freed": 0}
```

### `DELETE /v1/users/{user_id}`

Deletes every row for that user in the caller's tenant (episodes, window, entities, facts, contradictions, idempotency records) and returns the number of rows deleted per table.

---

## Configuration

Environment variables. All are optional.

| Variable | Default | Meaning |
|---|---|---|
| `AMS_DATABASE_URL` | `sqlite:///./data/memory.db` | `sqlite:///path` or `postgresql://...` (the PostgreSQL path needs the `postgres` extra and has not been run; see the README). |
| `AMS_ADMIN_KEY` | `dev-admin-key` | Value expected in `X-Admin-Key`. |
| `AMS_LLM` | `scripted` | `scripted` or `bedrock`. |
| `BEDROCK_LLM_MODEL_ID` | `us.anthropic.claude-sonnet-4-6` | Used when `AMS_LLM=bedrock`. Region from `AWS_REGION`; credentials from the standard AWS environment. |
| `AMS_EMBEDDER` | `hashing` | `hashing` (local, no credentials) or `titan` (Bedrock, `BEDROCK_EMBED_MODEL_ID`; not run). |
| `AMS_EMBED_DIM` | `256` | Dimension of the hashing embedder. |
| `AMS_WINDOW_TURNS` | `12` | Size of the short-term window per session. |
| `AMS_WEIGHT_RELEVANCE`, `AMS_WEIGHT_RECENCY`, `AMS_WEIGHT_IMPORTANCE` | `0.55`, `0.20`, `0.25` | Retrieval weights. |
| `AMS_RECENCY_HALF_LIFE_DAYS` | `30` | |
| `AMS_CONTESTED_PENALTY` | `0.6` | |
| `AMS_HISTORY_CAP` | `20` | Maximum stored versions per entity and attribute. |
| `AMS_CONSOLIDATE_AFTER_DAYS` | `14` | |
| `AMS_RETENTION_HALF_LIFE_DAYS`, `AMS_FORGET_THRESHOLD`, `AMS_FORGET_MIN_AGE_DAYS` | `45`, `0.02`, `30` | Decay-based forgetting. |
| `AMS_DEFAULT_BUDGET_BYTES` | `0` | Budget given to new tenants. `0` is unlimited. |
| `AMS_MAINTENANCE_INTERVAL_S` | `0` | Seconds between scheduled maintenance runs. `0` disables the scheduler. |
| `AMS_UI_DIR` | repository `ui/` | Directory served at `/`. |
| `AMS_FAULT` | unset | Test only: `<point>:<n>` kills the process at the n-th pass through a fault point in the write path. |
| `AMS_UNSAFE_NONATOMIC` | `0` | Test only: disables the write transaction and idempotency record, for the crash comparison run. |

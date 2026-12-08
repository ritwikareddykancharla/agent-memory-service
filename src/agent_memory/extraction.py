"""Prompt construction and output parsing for the two model tasks:
turn-level fact extraction (write path) and session summarisation (consolidation)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from .llm import LLMClient, LLMError, LLMResponse

_SCHEMA = (
    'Each fact is an object {"entity": string, "attribute": string, "value": string, '
    '"cue": "assert"|"update"|"correction", "cardinality": "one"|"many"}.\n'
    '- entity: "self" when the speaker talks about themself (I, my); otherwise the name exactly as written, '
    "without relation words such as 'my colleague'.\n"
    "- attribute: the short noun phrase the speaker used (for example 'home city'), lower case.\n"
    "- value: the stated value only, as written.\n"
    '- cue: "update" when the wording signals a change (now, changed to, switched to, moved to, updated); '
    '"correction" when the speaker corrects an earlier statement (actually ..., not ...); otherwise "assert".\n'
    '- cardinality: "many" when the attribute naturally holds several values at once (hobbies, spoken '
    'languages) or the speaker adds one value to a set; otherwise "one".\n'
    "Only include facts the speaker states as true at the time of speaking. Do not include hypotheticals, "
    "questions, past states (used to, was), things read or overheard, or opinions."
)

EXTRACT_SYSTEM = (
    "You extract durable facts from one conversation turn for a memory store. "
    'Reply with JSON only: {"facts": [...]}. ' + _SCHEMA
)
SUMMARISE_SYSTEM = (
    "You consolidate one past conversation session for a memory store. Reply with JSON only: "
    '{"summary": string, "facts": [...]}. The summary is one or two sentences naming the durable facts '
    'stated in the session. Each fact also carries "turn": the bracketed index of the user turn it came '
    "from. Use user turns only. " + _SCHEMA
)


@dataclass
class ExtractedFact:
    entity: str
    attribute: str
    value: str
    cue: str = "assert"
    cardinality: str = "one"
    turn: int | None = None


def _parse_json(text: str) -> dict[str, Any] | None:
    cleaned = text.strip()
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, re.S)
    if m:
        cleaned = m.group(1)
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        obj = json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def _facts(obj: dict[str, Any]) -> list[ExtractedFact]:
    out: list[ExtractedFact] = []
    for f in obj.get("facts") or []:
        if not isinstance(f, dict):
            continue
        ent, attr, val = str(f.get("entity") or "").strip(), str(f.get("attribute") or "").strip(), str(f.get("value") or "").strip()
        if not (ent and attr and val):
            continue
        cue = f.get("cue") if f.get("cue") in {"assert", "update", "correction"} else "assert"
        card = "many" if f.get("cardinality") == "many" else "one"
        turn = f.get("turn")
        out.append(ExtractedFact(ent, attr, val, cue, card, int(turn) if isinstance(turn, int) else None))
    return out


def extract_facts(llm: LLMClient, text: str, role: str) -> tuple[list[ExtractedFact], str, LLMResponse | None]:
    """Returns (facts, status, response). status is 'ok', 'skipped' (non-user turn) or 'failed'.
    A failed extraction never fails the write: the episode is stored and consolidation retries later."""
    if role != "user":
        return [], "skipped", None
    prompt = f"TASK: extract_facts\nSPEAKER_ROLE: {role}\n<turn>\n{text}\n</turn>"
    try:
        resp = llm.complete(EXTRACT_SYSTEM, prompt, max_tokens=500)
    except LLMError:
        return [], "failed", None
    obj = _parse_json(resp.text)
    if obj is None:
        return [], "failed", resp
    return _facts(obj), "ok", resp


def summarise_session(
    llm: LLMClient, session_id: str, turns: list[tuple[int, str, str]]
) -> tuple[str | None, list[ExtractedFact], LLMResponse | None]:
    lines = "\n".join(f"[{i}] {role}: {' '.join(text.split())}" for i, role, text in turns)
    prompt = f"TASK: summarise_session\nSESSION: {session_id}\n<session>\n{lines}\n</session>"
    try:
        resp = llm.complete(SUMMARISE_SYSTEM, prompt, max_tokens=1200)
    except LLMError:
        return None, [], None
    obj = _parse_json(resp.text)
    if obj is None or not isinstance(obj.get("summary"), str):
        return None, [], resp
    return obj["summary"], _facts(obj), resp

"""Language-model interface.

Two implementations:

* `BedrockClient`  - real calls, Amazon Bedrock Converse through boto3.
* `ScriptedClient` - deterministic simulation. It does not call a model. It parses the
  templated sentence forms listed in `_PATTERNS` with regular expressions and then
  drops or corrupts facts at configured, seeded rates. Results produced with it must be
  labelled "scripted model (deterministic simulation)".
"""

from __future__ import annotations

import json
import os
import random
import re
import time
import zlib
from dataclasses import dataclass
from typing import Any, Protocol

DEFAULT_MODEL_ID = "us.anthropic.claude-sonnet-4-6"
SCRIPTED_LABEL = "scripted model (deterministic simulation)"


@dataclass
class LLMResponse:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    model: str = ""
    simulated: bool = False


class LLMError(RuntimeError):
    pass


class LLMClient(Protocol):
    name: str
    simulated: bool

    def complete(self, system: str, prompt: str, max_tokens: int = 700) -> LLMResponse: ...


# --------------------------------------------------------------------------- Bedrock


class BedrockClient:
    """Bedrock Converse wrapper. Credentials and profile come from the standard AWS
    environment (AWS_PROFILE, AWS_REGION, ...); nothing is hard-coded here."""

    simulated = False

    def __init__(self, model_id: str | None = None, region: str | None = None, max_attempts: int = 6) -> None:
        import boto3
        from botocore.config import Config

        self.model_id = model_id or os.getenv("BEDROCK_LLM_MODEL_ID", DEFAULT_MODEL_ID)
        self.name = self.model_id
        self.max_attempts = max_attempts
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self._client = boto3.client(
            "bedrock-runtime",
            region_name=region or os.getenv("AWS_REGION", "us-west-2"),
            config=Config(retries={"max_attempts": 1, "mode": "standard"}, read_timeout=60, connect_timeout=15),
        )

    def complete(self, system: str, prompt: str, max_tokens: int = 700) -> LLMResponse:
        from botocore.exceptions import BotoCoreError, ClientError

        retryable = {
            "ThrottlingException",
            "TooManyRequestsException",
            "ServiceUnavailableException",
            "ModelTimeoutException",
            "InternalServerException",
        }
        last: Exception | None = None
        for attempt in range(self.max_attempts):
            t0 = time.perf_counter()
            try:
                resp = self._client.converse(
                    modelId=self.model_id,
                    system=[{"text": system}],
                    messages=[{"role": "user", "content": [{"text": prompt}]}],
                    inferenceConfig={"maxTokens": max_tokens, "temperature": 0.0},
                )
            except ClientError as exc:
                last = exc
                if exc.response.get("Error", {}).get("Code", "") not in retryable:
                    raise LLMError(str(exc)) from exc
                time.sleep(min(8.0, 0.5 * 2**attempt) + random.random() * 0.25)
                continue
            except BotoCoreError as exc:
                last = exc
                time.sleep(min(8.0, 0.5 * 2**attempt))
                continue
            usage = resp.get("usage", {})
            text = "\n".join(b["text"] for b in resp["output"]["message"]["content"] if "text" in b).strip()
            self.calls += 1
            self.input_tokens += int(usage.get("inputTokens", 0))
            self.output_tokens += int(usage.get("outputTokens", 0))
            return LLMResponse(
                text=text,
                input_tokens=int(usage.get("inputTokens", 0)),
                output_tokens=int(usage.get("outputTokens", 0)),
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                model=self.model_id,
                simulated=False,
            )
        raise LLMError(f"Bedrock call failed after {self.max_attempts} attempts: {last}")


# --------------------------------------------------------------------------- Scripted

_PREFIX = (
    r"(?:(?:just so you know|for the record|fyi|as i said|as i mentioned|reminder that|remember that|"
    r"note that|by the way)[,:]?\s+)?"
)
_UPD = r"(?:(?:quick )?update[:,]\s+)?"
_POSS = r"(?P<poss>my|.+?'s)"
_ATTR = r"(?P<attr>[\w -]{2,40}?)"
_VAL = r"(?P<val>.+?)"

_PATTERNS: list[tuple[str, str, re.Pattern[str]]] = [
    ("correction", "one", re.compile(rf"(?:correction|actually)[:,]\s+{_POSS} {_ATTR} is {_VAL}, not (?P<old>.+)", re.I)),
    (
        "update",
        "one",
        re.compile(rf"{_UPD}{_POSS} {_ATTR} is now {_VAL}(?:,? (?:it )?(?:used to be|was previously|was) (?P<old>.+))?", re.I),
    ),
    (
        "update",
        "one",
        re.compile(rf"{_UPD}i(?:'ve| have)? (?:just )?(?:changed|switched|moved|updated) (?P<poss>my) {_ATTR} to {_VAL}", re.I),
    ),
    ("update", "one", re.compile(rf"{_POSS} {_ATTR} has (?:been )?(?:changed|updated|moved|switched) to {_VAL}", re.I)),
    ("assert", "many", re.compile(rf"one of {_POSS} {_ATTR} is {_VAL}", re.I)),
    ("assert", "many", re.compile(rf"(?:please )?add {_VAL} to {_POSS} {_ATTR}", re.I)),
    ("assert", "one", re.compile(rf"{_PREFIX}{_POSS} {_ATTR} is {_VAL}", re.I)),
]
_ABBREV = re.compile(r"\b(Dr|Mr|Mrs|Ms|Prof|Inc|Ltd|Co|Corp)\.", re.I)
_MANY_ATTRS = {"hobbies", "spoken languages", "languages"}


def _sentences(text: str) -> list[str]:
    text = text.replace("’", "'")
    text = _ABBREV.sub(r"\1", text)
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def rule_extract(text: str) -> list[dict[str, Any]]:
    """Deterministic parser for the sentence forms in `_PATTERNS`."""
    out: list[dict[str, Any]] = []
    for raw in _sentences(text):
        if raw.endswith("?") or raw.lower().startswith("if "):
            continue
        sent = raw.rstrip(".! ")
        for cue, card, pat in _PATTERNS:
            m = pat.fullmatch(sent)
            if not m:
                continue
            attr, val = m.group("attr").strip(), m.group("val").strip()
            if len(attr.split()) > 4 or len(val.split()) > 6 or not val:
                continue
            poss = m.group("poss")
            entity = "self" if poss.lower() == "my" else poss[:-2].strip()
            if attr.lower() in _MANY_ATTRS:
                card = "many"
            fact = {"entity": entity, "attribute": attr, "value": val, "cue": cue, "cardinality": card}
            old = m.groupdict().get("old")
            if old:
                fact["_old"] = old.strip()
            out.append(fact)
            break
    return out


class ScriptedClient:
    """Deterministic stand-in for a model.

    miss_rate   - probability an extractable fact is silently dropped.
    wrong_rate  - probability a fact is returned with a wrong value (old/new swapped when the
                  sentence names both, otherwise the value is truncated).
    error_rate  - probability the whole call returns unparseable output.
    Draws are seeded from (seed, task, text), so the same input always gives the same output
    regardless of call order or process restarts.
    """

    simulated = True

    def __init__(self, seed: int = 7, miss_rate: float = 0.0, wrong_rate: float = 0.0, error_rate: float = 0.0) -> None:
        self.seed, self.miss_rate, self.wrong_rate, self.error_rate = seed, miss_rate, wrong_rate, error_rate
        self.name = "scripted"
        self.calls = 0

    def _rng(self, salt: str, text: str) -> random.Random:
        return random.Random(zlib.crc32(f"{self.seed}|{salt}|{text}".encode()))

    def _noisy(self, facts: list[dict[str, Any]], salt: str, text: str, scale: float = 1.0) -> list[dict[str, Any]]:
        rng = self._rng(salt, text)
        out = []
        for f in facts:
            f = dict(f)
            old = f.pop("_old", None)
            r = rng.random()
            if r < self.miss_rate * scale:
                continue
            if r < (self.miss_rate + self.wrong_rate) * scale:
                words = f["value"].split()
                if old:
                    f["value"] = old
                elif len(words) > 1:
                    f["value"] = " ".join(words[:-1])
                else:
                    continue
            out.append(f)
        return out

    def complete(self, system: str, prompt: str, max_tokens: int = 700) -> LLMResponse:
        self.calls += 1
        task = re.search(r"^TASK: (\w+)", prompt, re.M)
        kind = task.group(1) if task else ""
        if self.error_rate and self._rng("err", prompt).random() < self.error_rate:
            return LLMResponse(text="(scripted malformed output)", model=self.name, simulated=True)
        if kind == "extract_facts":
            body = re.search(r"<turn>\n(.*)\n</turn>", prompt, re.S)
            text = body.group(1) if body else ""
            payload: dict[str, Any] = {"facts": self._noisy(rule_extract(text), "extract", text)}
        elif kind == "summarise_session":
            facts: list[dict[str, Any]] = []
            n = 0
            for m in re.finditer(r"^\[(\d+)\] (user|assistant): (.*)$", prompt, re.M):
                n += 1
                if m.group(2) != "user":
                    continue
                for f in self._noisy(rule_extract(m.group(3)), "summarise", m.group(3), scale=0.5):
                    f["turn"] = int(m.group(1))
                    facts.append(f)
            final: dict[tuple[str, str], str] = {}
            for f in facts:
                final[(f["entity"], f["attribute"])] = f["value"]
            if final:
                stated = "; ".join(f"{'user' if e == 'self' else e} {a}: {v}" for (e, a), v in final.items())
            else:
                stated = "no durable facts stated"
            payload = {"summary": f"{stated} ({n} turns)", "facts": facts}
        else:
            payload = {}
        return LLMResponse(text=json.dumps(payload), model=self.name, simulated=True)


def make_llm(kind: str, seed: int = 7, miss_rate: float = 0.0, wrong_rate: float = 0.0) -> LLMClient:
    if kind == "bedrock":
        return BedrockClient()
    return ScriptedClient(seed=seed, miss_rate=miss_rate, wrong_rate=wrong_rate)

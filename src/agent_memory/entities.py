"""Entity resolution: map the different ways an entity is mentioned to one record.

Resolution order for a mention, within one (tenant, user) scope:
  1. exact_alias   - normalised mention already in the alias table
  2. acronym       - mention is the initials of a known name, or the reverse
  3. token_subset  - mention tokens are a subset of a known name's tokens, or the reverse
  4. fuzzy         - character similarity >= 0.85 (typos)
  5. new           - otherwise a new entity is created
When several entities match at the same step and the mention contains a known name of each
of them ("Elena Okafor" after separate records for "Elena" and "Okafor"), the records are
merged ("token_subset_merged"). Otherwise the most recently mentioned one wins and the method
is reported with an "_ambiguous" suffix.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher

from .db import Conn, hid
from .textnorm import SELF_MENTIONS, display_entity, initials, norm_entity, tokens

_CAP_SPAN = re.compile(r"[A-Z][\w.&-]*(?:\s+[A-Z][\w.&-]*)*")
_QUESTION_WORDS = {
    "what", "which", "where", "who", "when", "how", "remind", "tell", "is", "does", "do", "can", "and",
    "the", "a", "i", "my", "please", "whats", "was", "has",
}  # fmt: skip
FUZZY_THRESHOLD = 0.85


@dataclass
class Resolution:
    entity_id: str
    canonical: str
    method: str
    created: bool = False


class EntityResolver:
    def __init__(self, conn: Conn, tenant_id: str, user_id: str) -> None:
        self.conn, self.tenant_id, self.user_id = conn, tenant_id, user_id
        self._aliases: dict[str, str] | None = None
        self._entities: dict[str, dict] | None = None
        self._bridged: set[str] = set()

    # -- cache -------------------------------------------------------------
    def _load(self) -> None:
        if self._aliases is not None:
            return
        self._entities = {
            r["id"]: dict(r)
            for r in self.conn.all(
                "SELECT id, canonical_name, norm_name, kind, last_mentioned_ts FROM entities "
                "WHERE tenant_id=? AND user_id=?",
                (self.tenant_id, self.user_id),
            )
        }
        self._aliases = {
            r["alias_norm"]: r["entity_id"]
            for r in self.conn.all(
                "SELECT alias_norm, entity_id FROM entity_aliases WHERE tenant_id=? AND user_id=?",
                (self.tenant_id, self.user_id),
            )
        }

    def canonical(self, entity_id: str) -> str:
        self._load()
        assert self._entities is not None
        e = self._entities.get(entity_id)
        return e["canonical_name"] if e else entity_id

    def kind(self, entity_id: str) -> str:
        self._load()
        assert self._entities is not None
        e = self._entities.get(entity_id)
        return e["kind"] if e else "other"

    # -- writes ------------------------------------------------------------
    def _create(self, display: str, norm: str, kind: str, ts: float) -> str:
        self._load()
        assert self._entities is not None
        eid = hid("en", self.tenant_id, self.user_id, kind, norm)
        self.conn.execute(
            "INSERT INTO entities (id, tenant_id, user_id, canonical_name, norm_name, kind, created_ts, "
            "last_mentioned_ts) VALUES (?,?,?,?,?,?,?,?)",
            (eid, self.tenant_id, self.user_id, display, norm, kind, ts, ts),
        )
        self._entities[eid] = {"id": eid, "canonical_name": display, "norm_name": norm, "kind": kind, "last_mentioned_ts": ts}
        return eid

    def _add_alias(self, norm: str, entity_id: str, display: str, method: str) -> None:
        self._load()
        assert self._aliases is not None
        if not norm or norm in self._aliases:
            return
        self.conn.execute(
            "INSERT INTO entity_aliases (tenant_id, user_id, alias_norm, entity_id, alias_display, method) "
            "VALUES (?,?,?,?,?,?)",
            (self.tenant_id, self.user_id, norm, entity_id, display, method),
        )
        self._aliases[norm] = entity_id

    def _merge(self, dst: str, src: str) -> None:
        """Fold entity `src` into `dst`. Where both held a current value for the same
        single-valued attribute, the later one stays current and the earlier becomes history."""
        assert self._aliases is not None and self._entities is not None
        t, u = self.tenant_id, self.user_id
        self.conn.execute("UPDATE facts SET entity_id=? WHERE tenant_id=? AND user_id=? AND entity_id=?", (dst, t, u, src))
        self.conn.execute("UPDATE contradictions SET entity_id=? WHERE tenant_id=? AND user_id=? AND entity_id=?", (dst, t, u, src))
        self.conn.execute("UPDATE entity_aliases SET entity_id=? WHERE tenant_id=? AND user_id=? AND entity_id=?", (dst, t, u, src))
        self.conn.execute(
            "UPDATE episodes SET entity_ids=REPLACE(entity_ids, ?, ?) WHERE tenant_id=? AND user_id=? AND entity_ids LIKE ?",
            (src, dst, t, u, f"%{src}%"),
        )
        self.conn.execute("DELETE FROM entities WHERE tenant_id=? AND id=?", (t, src))
        rows = self.conn.all(
            "SELECT id, attribute, valid_from FROM facts WHERE tenant_id=? AND user_id=? AND entity_id=? AND status='current' "
            "AND cardinality='one' ORDER BY attribute, valid_from DESC, id",
            (t, u, dst),
        )
        newest: dict[str, tuple[str, float]] = {}
        for r in rows:
            if r["attribute"] not in newest:
                newest[r["attribute"]] = (r["id"], r["valid_from"])
                continue
            keep_id, keep_from = newest[r["attribute"]]
            self.conn.execute(
                "UPDATE facts SET status='superseded', valid_to=?, superseded_by=? WHERE tenant_id=? AND id=?",
                (keep_from, keep_id, t, r["id"]),
            )
        for alias, eid in list(self._aliases.items()):
            if eid == src:
                self._aliases[alias] = dst
        gone = self._entities.pop(src)
        self._entities[dst]["last_mentioned_ts"] = max(self._entities[dst]["last_mentioned_ts"], gone["last_mentioned_ts"])

    def self_entity(self, ts: float, speaker_name: str | None = None) -> str:
        self._load()
        assert self._entities is not None
        eid = next((i for i, e in self._entities.items() if e["kind"] == "self"), None)
        if eid is None:
            eid = self._create("user", f"user:{self.user_id}", "self", ts)
        if speaker_name:
            norm = norm_entity(speaker_name)
            self._add_alias(norm, eid, display_entity(speaker_name), "speaker_name")
            for tok in norm.split():
                if len(tok) > 2:
                    self._add_alias(tok, eid, tok, "speaker_name")
        return eid

    # -- matching ----------------------------------------------------------
    def _match(self, norm: str) -> tuple[str, list[str]]:
        """Return (method, entity ids) for the best non-exact match step that has any hit."""
        assert self._aliases is not None and self._entities is not None
        mtoks = set(norm.split())
        compact = norm.replace(" ", "")
        acr: set[str] = set()
        sub: set[str] = set()
        fuz: set[str] = set()
        for alias, eid in self._aliases.items():
            if self._entities[eid]["kind"] == "self" and alias in SELF_MENTIONS:
                continue
            atoks = set(alias.split())
            if (len(mtoks) == 1 and 2 <= len(compact) <= 6 and len(atoks) >= 2 and initials(alias) == compact) or (
                len(atoks) == 1 and len(mtoks) >= 2 and initials(norm) == alias and 2 <= len(alias) <= 6
            ):
                acr.add(eid)
            elif mtoks and atoks and (mtoks < atoks or atoks < mtoks):
                sub.add(eid)
            elif SequenceMatcher(None, norm, alias).ratio() >= FUZZY_THRESHOLD:
                fuz.add(eid)
        # records the mention itself ties together: it spells out an acronym record's initials
        # and/or contains a complete known name of the record
        self._bridged = acr | {e for a, e in self._aliases.items() if e in sub and set(a.split()) < mtoks}
        for method, ids in (("acronym", acr), ("token_subset", sub), ("fuzzy", fuz)):
            if ids:
                return method, sorted(ids, key=lambda i: (-self._entities[i]["last_mentioned_ts"], i))  # type: ignore[index]
        return "new", []

    def resolve(self, mention: str, ts: float, create: bool = True) -> Resolution | None:
        self._load()
        assert self._aliases is not None and self._entities is not None
        if mention.strip().lower() in SELF_MENTIONS:
            if not create and not any(e["kind"] == "self" for e in self._entities.values()):
                return None
            return Resolution(self.self_entity(ts), "user", "self")
        norm = norm_entity(mention)
        if not norm:
            return None
        display = display_entity(mention)
        eid = self._aliases.get(norm)
        method = "exact_alias"
        created = False
        if eid is None:
            method, ids = self._match(norm)
            if ids:
                eid = ids[0]
                group = sorted(set(ids) | self._bridged) if set(ids) <= self._bridged else ids
                if create and len(group) > 1 and set(group) <= self._bridged:
                    # "Elena Okafor" after separate records for "Elena" and "Okafor", or a full
                    # name after separate records for its acronym and its short form
                    for src in group:
                        if src != eid:
                            self._merge(eid, src)
                    method += "_merged"
                elif len(ids) > 1:
                    method += "_ambiguous"
            elif not create:
                return None
            else:
                eid = self._create(display, norm, "other", ts)
                created = True
            if create:
                self._add_alias(norm, eid, display, method)
        ent = self._entities[eid]
        if create:
            # a longer mention that contains the stored name becomes the canonical name
            ctoks, mtoks = set(ent["norm_name"].split()), set(norm.split())
            if ent["kind"] != "self" and ctoks < mtoks:
                ent["canonical_name"], ent["norm_name"] = display, norm
            ent["last_mentioned_ts"] = max(ts, ent["last_mentioned_ts"])
            self.conn.execute(
                "UPDATE entities SET canonical_name=?, norm_name=?, last_mentioned_ts=? WHERE tenant_id=? AND id=?",
                (ent["canonical_name"], ent["norm_name"], ent["last_mentioned_ts"], self.tenant_id, eid),
            )
        return Resolution(eid, ent["canonical_name"], method, created)

    # -- read-only query linking ---------------------------------------------
    def link_query(self, query: str) -> list[dict]:
        """Entities a query refers to. Explicit names win over first-person words: in
        "what is my colleague Dana's office" the target is Dana, not the user."""
        self._load()
        assert self._aliases is not None and self._entities is not None
        qtoks = tokens(re.sub(r"'s\b", "", query.replace("’", "'")))
        qstr = " " + " ".join(qtoks) + " "
        found: dict[str, dict] = {}
        for alias, eid in self._aliases.items():
            if alias in SELF_MENTIONS or self._entities[eid]["kind"] == "self" and alias.startswith("user:"):
                continue
            if f" {alias} " in qstr:
                found.setdefault(eid, {"entity_id": eid, "canonical": self._entities[eid]["canonical_name"], "matched": alias, "method": "exact_alias"})
        if not found:
            for span in _CAP_SPAN.findall(re.sub(r"'s\b", "", query.replace("’", "'"))):
                words = span.split()
                while words and words[0].lower() in _QUESTION_WORDS:
                    words = words[1:]
                if not words:
                    continue
                res = self.resolve(" ".join(words), 0.0, create=False)
                if res and res.method != "self":
                    found.setdefault(res.entity_id, {"entity_id": res.entity_id, "canonical": res.canonical, "matched": " ".join(words), "method": res.method})
        if not found and set(qtoks) & SELF_MENTIONS:
            eid = next((i for i, e in self._entities.items() if e["kind"] == "self"), None)
            if eid:
                found[eid] = {"entity_id": eid, "canonical": "user", "matched": "first person", "method": "self"}
        return list(found.values())

"""Text normalisation shared by the embedder, entity resolver and fact store."""

from __future__ import annotations

import re

_TITLES = {"dr", "mr", "mrs", "ms", "prof", "professor", "sir", "madam"}
_CORP = {"inc", "llc", "ltd", "corp", "co", "gmbh", "plc", "corporation", "incorporated", "limited", "company"}
_RELATION = re.compile(
    r"^(?:my|our)\s+(?:colleague|coworker|friend|manager|client|vendor|contact|sister|brother|"
    r"neighbour|neighbor|partner|supplier|customer|teammate)\s+",
    re.I,
)
_WORD = re.compile(r"[a-z0-9]+")
_ATTR_CANON = {
    "hobbies": "hobby",
    "spoken languages": "spoken language",
    "languages": "spoken language",
    "favourite airline": "favorite airline",
}
SELF_MENTIONS = {"i", "me", "my", "myself", "mine", "self"}


def tokens(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def strip_relation(mention: str) -> str:
    return _RELATION.sub("", mention.strip())


def norm_entity(mention: str) -> str:
    """Canonical comparison form of an entity mention: titles, corporate suffixes and
    punctuation removed, lower-cased."""
    m = strip_relation(mention)
    m = re.sub(r"'s\b", "", m)
    toks = [t for t in tokens(m) if t not in _TITLES and t not in _CORP]
    if toks and toks[0] == "the":
        toks = toks[1:]
    return " ".join(toks)


def display_entity(mention: str) -> str:
    return re.sub(r"\s+", " ", strip_relation(mention)).strip(" .,")


def norm_attribute(attr: str) -> str:
    a = " ".join(tokens(attr))
    return _ATTR_CANON.get(a, a)


def norm_value(value: str) -> str:
    v = " ".join(value.lower().strip().strip(".,;:!?\"'").split())
    if v.startswith("the "):
        v = v[4:]
    return v


def initials(norm_name: str) -> str:
    return "".join(t[0] for t in norm_name.split() if t)


def mentions_value(text: str, value: str) -> bool:
    """Word-boundary, case-insensitive containment test used by the benchmark scorer."""
    return re.search(r"(?<![a-z0-9])" + re.escape(value.lower()) + r"(?![a-z0-9])", text.lower()) is not None

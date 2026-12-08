"""Seeded generator for the benchmark dataset.

Produces multi-session conversations with planted facts, later updates, corrections,
un-cued contradictions, reaffirmations, multi-valued additions and distractor turns, plus
questions with known answers. Output is deterministic for a given seed.

    uv run python -m bench.generate_dataset            # writes bench/dataset/
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
from pathlib import Path
from typing import Any

from agent_memory.textnorm import mentions_value

SEED = 20261208
N_TENANTS = 52
USERS_PER_TENANT = 10
OUT_DIR = Path(__file__).parent / "dataset"
DAY = 86400.0

CITIES = "Lisbon Porto Madrid Lyon Turin Graz Leeds Cork Bergen Tampere Gdansk Brno Split Ghent Malmo Aarhus Bilbao Nantes Bologna Leipzig Utrecht Basel Tartu Kaunas Plovdiv Cluj Valencia Seville Toulouse Dresden Krakow Riga Vilnius Tallinn Oulu Trondheim Stavanger Galway Aberdeen Cardiff".split()
COMPANIES = ["Harbor Analytics", "Pinecrest Labs", "Quartz Robotics", "Lantern Health", "Driftwood Media", "Copperfield Energy", "Silverline Freight", "Maple Systems", "Onyx Biotech", "Redwood Capital", "Bluepeak Software", "Ember Foods", "Granite Insurance", "Tidewater Shipping", "Falcon Aerospace", "Willow Education"]
TITLES = ["staff engineer", "product manager", "data analyst", "design lead", "account executive", "support lead", "finance controller", "security architect", "research scientist", "operations manager", "solutions consultant", "release manager", "technical writer", "site reliability engineer", "procurement specialist", "legal counsel", "marketing strategist", "payroll administrator", "field technician", "quality inspector"]
CONTACTS = ["Ingrid Solberg", "Tomasz Wrona", "Aiko Tanabe", "Farid Haddad", "Bronwen Pryce", "Mateo Quiroga", "Sunita Rao", "Declan Foyle", "Yara Nassar", "Oskar Lindqvist", "Chidi Obi", "Helga Brandt", "Rafael Pinto", "Nadia Karim", "Viktor Dolan", "Mei Fujita", "Callum Reyes", "Zofia Banas", "Idris Mensah", "Petra Vogel"]
EDITORS = ["Vim", "Emacs", "Helix", "Zed", "Neovim", "Sublime Text", "Kate", "Kakoune", "Geany", "BBEdit", "Lapce", "Brackets", "Notepad++", "TextMate"]
PHONES = ["Pixel 9", "Fairphone 5", "Galaxy S24", "Xperia 10", "Moto G84", "Nothing Phone 2", "iPhone 15", "OnePlus 12", "Zenfone 11", "Redmi Note 13", "Nokia G42", "Honor 90", "Poco F6", "Razr 50"]
COFFEES = ["flat white", "oat latte", "double espresso", "cortado", "americano", "macchiato", "cold brew", "mocha", "cappuccino", "filter coffee", "ristretto", "long black", "chai latte", "iced latte"]
DIETS = ["vegetarian", "vegan", "pescatarian", "gluten-free", "keto", "halal", "kosher", "dairy-free", "low-sodium", "paleo", "nut-free", "flexitarian"]
AIRLINES = ["Aurora Airways", "Cobalt Air", "Sunline", "Meridian Jet", "Polar Wings", "Atlas Airlines", "Juniper Air", "Calypso Air", "Vela Airways", "Tundra Air", "Marlin Jet", "Saffron Air"]
LAPTOPS = ["ThinkPad X1", "Framework 13", "XPS 15", "MacBook Air", "ZenBook 14", "Surface Laptop 5", "Latitude 7440", "EliteBook 840", "Yoga Slim 7", "Swift Go 14", "Gram 16", "Spectre x360"]
CODENAMES = ["Bluebird", "Ironwood", "Kestrel", "Nightjar", "Larkspur", "Obsidian", "Peregrine", "Quicksilver", "Rosewood", "Sandpiper", "Thistle", "Umbra", "Vesper", "Wolfram", "Yarrow", "Zephyr"]
PETS = ["Biscuit", "Mochi", "Pepper", "Waffles", "Juno", "Otis", "Clover", "Ziggy", "Nugget", "Pickle", "Sprout", "Tango", "Hazel", "Ravioli"]
CARS = ["Skoda Octavia", "Nissan Leaf", "Volvo V60", "Toyota Yaris", "Renault Zoe", "Kia Niro", "Mazda CX-5", "Fiat Panda", "Dacia Duster", "Honda Jazz", "Seat Ibiza", "Opel Corsa"]
HOBBIES = ["chess", "rowing", "pottery", "bouldering", "birdwatching", "fencing", "origami", "kayaking", "woodworking", "beekeeping", "archery", "calligraphy", "salsa dancing", "trail running"]
LANGUAGES = ["Portuguese", "Swedish", "Polish", "Greek", "Turkish", "Korean", "Hindi", "Swahili", "Finnish", "Dutch", "Czech", "Catalan"]
MONTHS = ["January", "February", "March", "April", "June", "July", "August", "September", "October", "November", "December"]
TIERS = ["Bronze", "Silver", "Gold", "Platinum", "Starter", "Enterprise", "Growth", "Premier"]
PLANS = ["basic support", "priority support", "24x7 support", "business hours support", "dedicated support", "community support"]
CONTACT_METHODS = ["email", "phone call", "text message", "video call", "Slack", "Teams chat", "postal mail"]

SELF_ATTRS = {
    "home city": CITIES, "employer": COMPANIES, "job title": TITLES, "manager": CONTACTS,
    "preferred editor": EDITORS, "phone model": PHONES, "coffee order": COFFEES, "diet": DIETS,
    "favorite airline": AIRLINES, "laptop model": LAPTOPS, "project codename": CODENAMES,
    "pet name": PETS, "car model": CARS,
}  # fmt: skip
PERSON_ATTRS = {
    "office location": CITIES, "role": TITLES, "birthday month": MONTHS, "home city": CITIES,
    "phone model": PHONES, "preferred editor": EDITORS, "preferred contact method": CONTACT_METHODS,
}  # fmt: skip
ORG_ATTRS = {
    "headquarters": CITIES, "account tier": TIERS, "renewal month": MONTHS, "primary contact": CONTACTS,
    "support plan": PLANS,
}  # fmt: skip
MULTI_ATTRS = {"hobbies": HOBBIES, "spoken languages": LANGUAGES}
PARAPHRASE = {
    "home city": "Where do I live these days?", "employer": "Which company do I work for?",
    "job title": "What do I do for work?", "manager": "Who do I report to?",
    "preferred editor": "Which program do I write code in?", "phone model": "What handset do I carry?",
    "coffee order": "What do I usually drink at the cafe?", "diet": "What are my eating restrictions?",
    "favorite airline": "Who do I like to fly with?", "laptop model": "What computer do I use?",
    "project codename": "What is the internal name of the thing I am building?",
    "pet name": "What is my dog called?", "car model": "What do I drive?",
}  # fmt: skip

FIRST = "Priya Elena Dana Marcus Linh Tobias Amara Felix Noor Sven Keiko Luca Imani Arjun Greta Hugo Leila Milan Signe Tariq Wren Bao Carys Dmitri Esme Goran Hana Ilse Jonas Kira Lars Maeve Nico Odette Pavel Rhea Soren Tessa Ulla Viggo".split()
LAST = "Raman Okafor Whitfield Okoye Varga Lindholm Achebe Moreau Castellan Dubrow Eklund Ferrante Galanis Hoffmeier Ivarsson Jaramillo Kowalczyk Lambrecht Mwangi Novak Oyelaran Petrenko Quintero Rasmussen Szabo Thorvald Umarov Valdes Weatherby Xanthos Yilmaz Zubiri Abernathy Bellweather Cardenas Delacroix Engstrom Fairbairn Gallagher Hawthorne".split()
PERSON_TITLES = ["Dr.", "Prof.", "Ms.", "Mr."]
ORG_A = "Northwind Brightwater Kingsbridge Stonehaven Ashgrove Fernhill Goldcrest Highmoor Ivybank Larchmont Marrowdale Netherby Oakhollow Pendlewick Ravenscar Saltmarsh Thornbury Underhill Wexcombe Yarnfield".split()
ORG_B = "Logistics Dynamics Holdings Partners Industries Ventures Networks Materials Optics Trading Foundry Mutual Provisions Textiles Brewing Cartography".split()
ORG_C = ["Group", "Alliance", "Collective", "Works", "Union", "Trust"]
ORG_SUFFIX = ["Inc.", "Ltd.", "LLC", "GmbH"]

ASSERT_SELF = ["My {a} is {v}.", "Just so you know, my {a} is {v}.", "For the record, my {a} is {v}.", "By the way, my {a} is {v}."]
ASSERT_ENT = ["{e}'s {a} is {v}.", "For the record, {e}'s {a} is {v}.", "Note that {e}'s {a} is {v}."]
ASSERT_PERSON_EXTRA = ["My colleague {e}'s {a} is {v}."]
UPDATE_SELF = ["I've changed my {a} to {v}.", "Update: my {a} is now {v}.", "My {a} is now {v}, it used to be {old}.", "Quick update: I've switched my {a} to {v}."]
UPDATE_ENT = ["{e}'s {a} is now {v}.", "{e}'s {a} has changed to {v}.", "Update: {e}'s {a} is now {v}, it used to be {old}."]
CORRECT_SELF = ["Correction: my {a} is {v}, not {old}.", "Actually, my {a} is {v}, not {old}."]
CORRECT_ENT = ["Correction: {e}'s {a} is {v}, not {old}."]
CONTRA_SELF = ["My {a} is {v}.", "As I said, my {a} is {v}."]
CONTRA_ENT = ["{e}'s {a} is {v}.", "As I said, {e}'s {a} is {v}."]
REAFFIRM_SELF = ["Reminder that my {a} is {v}.", "As I mentioned, my {a} is {v}."]
REAFFIRM_ENT = ["Reminder that {e}'s {a} is {v}.", "As I mentioned, {e}'s {a} is {v}."]
MULTI_PLANT = ["One of my {a} is {v}."]
MULTI_ADD = ["Add {v} to my {a}.", "One of my {a} is {v}."]
DISTRACT = [
    "I read an article about how people choose a {a}; one person there picked {v}.",
    "If my {a} were {v}, things would be different.",
    "A podcast guest said their {a} was {v} for years.",
    "Someone asked me whether {v} would make a good {a}.",
    "Years ago my {a} was {v}, long before any of this.",
]
ACK = ["Noted.", "Got it, thanks.", "Understood.", "Thanks, I have that.", "Okay, saved."]
ECHO_SELF = "Got it, your {a} is {v}."
ECHO_ENT = "Understood, {e}'s {a} is {v}."
CHITCHAT = [
    ("Can you help me draft an agenda for tomorrow's planning meeting?", "Sure. Start with open items, then priorities, then owners and dates."),
    ("I need a shorter way to say that the deadline slipped.", "Try: the date moved by one week because of a late dependency."),
    ("What's a good way to structure a status report?", "Lead with outcomes, then risks, then what you need from readers."),
    ("Summarise the difference between a mutex and a semaphore.", "A mutex admits one holder; a semaphore admits a counted number of holders."),
    ("Give me three questions to ask in a vendor review.", "Ask about uptime history, support response times and exit terms."),
    ("How do I politely decline a meeting invitation?", "Thank them, say you cannot attend, and offer to review the notes afterwards."),
    ("Remind me how exponential backoff works.", "Each retry waits longer than the last, usually doubling, with random jitter added."),
    ("I'm trying to write a clearer commit message.", "Use a short imperative subject line and explain the reason in the body."),
    ("What's the usual format for meeting minutes?", "Attendees, decisions, action items with owners, and open questions."),
    ("Can you suggest a name for a weekly sync?", "Something plain works: weekly project sync."),
    ("Explain idempotency in one sentence.", "Doing the operation twice leaves the system in the same state as doing it once."),
    ("How should I prepare for a performance review?", "List outcomes with evidence, note what you learned, and bring goals for next period."),
    ("What is a good checklist before a release?", "Tests green, rollback plan written, monitoring in place, owners on call."),
    ("I want to tidy my inbox this week.", "Sort by sender, archive anything older than a month, and unsubscribe as you go."),
    ("How long should a design document be?", "Long enough to cover the problem, options and decision; usually a few pages."),
    ("Suggest a way to break up a large pull request.", "Separate refactoring from behaviour changes and land the refactoring first."),
    ("What is the point of a retrospective?", "To agree on one or two concrete changes to how the team works."),
    ("Help me phrase a reminder about timesheets.", "Please submit timesheets by Friday noon so payroll can close on schedule."),
    ("What makes a good incident summary?", "Timeline, impact, cause, what fixed it, and what will prevent a repeat."),
    ("Can you outline a simple onboarding plan?", "Week one access and introductions, week two a small task, week three a review."),
    ("How do I estimate a task I have never done?", "Break it into steps, compare each to something similar, and add a margin."),
    ("Give me a tip for running shorter meetings.", "Circulate the question to be decided beforehand and end when it is decided."),
    ("What should a runbook contain?", "Symptoms, checks, the steps to take, and who to escalate to."),
    ("I keep losing track of follow-ups.", "Write each one down with a date the moment you promise it."),
    ("Explain what a feature flag is for.", "It lets you ship code switched off and turn it on for chosen users later."),
    ("What is a reasonable code review turnaround?", "Within one working day for most changes."),
    ("How can I make a table easier to read?", "Align numbers to the right, keep units in the header and drop gridlines."),
    ("Suggest a way to end a long thread.", "Summarise the decision in one message and move details to a document."),
    ("What belongs in a project kickoff?", "Goal, scope, people, timeline and how decisions get made."),
    ("Any advice for writing test names?", "State the condition and the expected result in plain words."),
]


def _all_values() -> list[str]:
    pools = [CITIES, COMPANIES, TITLES, CONTACTS, EDITORS, PHONES, COFFEES, DIETS, AIRLINES, LAPTOPS, CODENAMES, PETS, CARS, HOBBIES, LANGUAGES, MONTHS, TIERS, PLANS, CONTACT_METHODS]
    return sorted({v for p in pools for v in p})


def self_check() -> None:
    """No value may occur inside another value or inside filler text; scoring relies on it."""
    vals = _all_values()
    for a in vals:
        for b in vals:
            assert a == b or not mentions_value(b, a), f"value {a!r} occurs inside value {b!r}"
    filler = [s for pair in CHITCHAT for s in pair] + ACK
    templates = ASSERT_SELF + ASSERT_ENT + UPDATE_SELF + UPDATE_ENT + CORRECT_SELF + CONTRA_SELF + REAFFIRM_SELF + MULTI_ADD + DISTRACT + list(PARAPHRASE.values())
    attrs = list(SELF_ATTRS) + list(PERSON_ATTRS) + list(ORG_ATTRS) + list(MULTI_ATTRS)
    names = FIRST + LAST + ORG_A + ORG_B + ORG_C
    for v in vals:
        for s in filler + templates + attrs + names:
            assert not mentions_value(s, v), f"value {v!r} occurs in fixed text {s!r}"


def typo(rng: random.Random, name: str) -> str:
    words = name.split()
    i = max(range(len(words)), key=lambda j: len(words[j]))
    w = words[i]
    if len(w) < 7:
        return name
    k = rng.randrange(2, len(w) - 2)
    words[i] = w[:k] + w[k + 1 :]
    return " ".join(words)


class Conversation:
    def __init__(self, rng: random.Random, tenant: str, user_id: str, conv_id: str, t0: float) -> None:
        self.rng, self.tenant, self.user_id, self.conv_id = rng, tenant, user_id, conv_id
        self.used: set[str] = set()
        self.n_sessions = rng.randint(5, 8)
        self.sessions: list[list[dict[str, Any]]] = [[] for _ in range(self.n_sessions)]
        self.facts: dict[str, dict[str, Any]] = {}
        self.t0 = t0
        firsts = rng.sample(FIRST, 4)
        lasts = rng.sample(LAST, 4)
        self.user_name = f"{firsts[0]} {lasts[0]}"
        self.entities: dict[str, dict[str, Any]] = {}
        n_people = rng.randint(1, 2)
        shared_first = n_people == 2 and rng.random() < 0.15
        for i in range(n_people):
            first = firsts[1] if shared_first else firsts[1 + i]
            last = lasts[1 + i]
            title = rng.choice(PERSON_TITLES)
            aliases = [f"{title} {first} {last}", f"{first} {last}", last, f"{title} {last}"]
            if not shared_first:
                aliases.append(first)
            self.entities[f"p{i}"] = {"type": "person", "canonical": f"{first} {last}", "aliases": aliases}
        n_orgs = rng.randint(1, 2)
        org_a = rng.sample(ORG_A, n_orgs)
        org_b = rng.sample(ORG_B, n_orgs)
        org_c = rng.sample(ORG_C, n_orgs)
        for i in range(n_orgs):
            full = f"{org_a[i]} {org_b[i]} {org_c[i]}"
            acronym = "".join(w[0] for w in full.split())
            aliases = [f"{full} {rng.choice(ORG_SUFFIX)}", full, acronym, f"{org_a[i]} {org_b[i]}", org_a[i]]
            self.entities[f"o{i}"] = {"type": "org", "canonical": full, "aliases": aliases}

    def pick(self, pool: list[str]) -> str | None:
        free = [v for v in pool if v not in self.used]
        if not free:
            return None
        v = self.rng.choice(free)
        self.used.add(v)
        return v

    def mention(self, ekey: str) -> tuple[str, str]:
        """Return (text as written, alias it is a form of)."""
        ent = self.entities[ekey]
        alias = self.rng.choice(ent["aliases"])
        if self.rng.random() < 0.04 and len(alias.split()) >= 2:
            return typo(self.rng, alias), alias
        return alias, alias

    def add(self, session: int, kind: str, text: str, reply: str, fact: str | None = None, value: str | None = None, **extra: Any) -> None:
        self.sessions[session].append({"kind": kind, "text": text, "reply": reply, "fact": fact, "value": value, **extra})

    def render(self, ekey: str, self_tpls: list[str], ent_tpls: list[str], attr: str, v: str, old: str | None = None) -> tuple[str, str | None]:
        if ekey == "self":
            return self.rng.choice(self_tpls).format(a=attr, v=v, old=old), None
        tpls = ent_tpls + (ASSERT_PERSON_EXTRA if ent_tpls is ASSERT_ENT and self.entities[ekey]["type"] == "person" else [])
        written, alias = self.mention(ekey)
        return self.rng.choice(tpls).format(e=written, a=attr, v=v, old=old), alias

    def reply_for(self, ekey: str, attr: str, v: str, echo_ok: bool = True) -> str:
        if echo_ok and self.rng.random() < 0.4:
            if ekey == "self":
                return ECHO_SELF.format(a=attr, v=v)
            return ECHO_ENT.format(e=self.entities[ekey]["canonical"], a=attr, v=v)
        return self.rng.choice(ACK)

    def plan_fact(self, ekey: str, attr: str, pool: list[str], fixed_value: str | None = None, mutable: bool = True) -> None:
        rng, S = self.rng, self.n_sessions
        v = fixed_value or self.pick(pool)
        if v is None:
            return
        key = f"{ekey}|{attr}"
        s0 = rng.randrange(0, S)
        text, alias = self.render(ekey, ASSERT_SELF, ASSERT_ENT, attr, v)
        fact = {"key": key, "entity": ekey, "attribute": attr, "versions": [{"value": v, "session": s0, "how": "plant"}], "contradictions": [], "plant_alias": alias}
        self.facts[key] = fact
        self.add(s0, "plant", text, self.reply_for(ekey, attr, v), key, v)
        later = list(range(s0 + 1, S))
        if not mutable or not later:
            return
        events: list[str] = []
        if rng.random() < 0.42:
            events += ["update"] * (2 if rng.random() < 0.3 else 1)
        tail: list[str] = []
        if rng.random() < 0.14:
            tail.append("contradiction")
        if rng.random() < 0.25:
            tail.append("reaffirm")
        rng.shuffle(tail)
        events += tail
        events = events[: len(later)]
        slots = sorted(rng.sample(later, len(events)))
        cur = v
        for ev, s in zip(events, slots, strict=True):
            if ev == "update":
                nv = self.pick(pool)
                if nv is None:
                    continue
                correction = rng.random() < 0.15
                if correction:
                    text, _ = self.render(ekey, CORRECT_SELF, CORRECT_ENT, attr, nv, cur)
                else:
                    text, _ = self.render(ekey, UPDATE_SELF, UPDATE_ENT, attr, nv, cur)
                fact["versions"].append({"value": nv, "session": s, "how": "correction" if correction else "update"})
                self.add(s, "correction" if correction else "update", text, self.reply_for(ekey, attr, nv), key, nv)
                cur = nv
            elif ev == "contradiction":
                cv = self.pick(pool)
                if cv is None:
                    continue
                text, _ = self.render(ekey, CONTRA_SELF, CONTRA_ENT, attr, cv)
                fact["contradictions"].append({"value": cv, "session": s, "against": cur})
                self.add(s, "contradiction", text, rng.choice(ACK), key, cv)
            else:
                shown = cur.upper() if rng.random() < 0.3 else cur
                text, _ = self.render(ekey, REAFFIRM_SELF, REAFFIRM_ENT, attr, shown)
                self.add(s, "reaffirm", text, self.reply_for(ekey, attr, cur), key, cur)

    def build(self) -> dict[str, Any]:
        rng = self.rng
        for attr in rng.sample(list(SELF_ATTRS), rng.randint(6, 9)):
            self.plan_fact("self", attr, SELF_ATTRS[attr])
        for ekey, ent in self.entities.items():
            table = PERSON_ATTRS if ent["type"] == "person" else ORG_ATTRS
            for attr in rng.sample(list(table), rng.randint(2, 3)):
                self.plan_fact(ekey, attr, table[attr])
        self.badge = "BDG-" + hashlib.sha256(f"{SEED}|{self.conv_id}".encode()).hexdigest()[:6].upper()
        self.plan_fact("self", "badge code", [], fixed_value=self.badge, mutable=False)
        # multi-valued attribute: later values are additions, not conflicts
        mattr = rng.choice(list(MULTI_ATTRS))
        mvals = [v for v in (self.pick(MULTI_ATTRS[mattr]) for _ in range(rng.randint(2, 3))) if v]
        msess = sorted(rng.sample(range(self.n_sessions), len(mvals)))
        for i, (v, s) in enumerate(zip(mvals, msess, strict=True)):
            tpl = MULTI_PLANT[0] if i == 0 else rng.choice(MULTI_ADD)
            self.add(s, "multi", tpl.format(a=mattr, v=v), rng.choice(ACK), f"self|{mattr}", v)
        self.multi = {"attribute": mattr, "values": mvals}
        # lexical distractors: mention an attribute and a value without asserting a fact
        for fact in list(self.facts.values()):
            if fact["attribute"] == "badge code" or rng.random() > 0.5:
                continue
            pool = {**SELF_ATTRS, **PERSON_ATTRS, **ORG_ATTRS}[fact["attribute"]]
            dv = self.pick(pool)
            if dv:
                self.add(rng.randrange(self.n_sessions), "distractor", rng.choice(DISTRACT).format(a=fact["attribute"], v=dv), rng.choice(ACK))

        # lay the sessions out as turns
        turns: list[dict[str, Any]] = []
        ts = self.t0
        for s, events in enumerate(self.sessions):
            rng.shuffle(events)
            while len(events) < rng.randint(5, 7):
                u, a = rng.choice(CHITCHAT)
                events.insert(rng.randrange(len(events) + 1), {"kind": "chitchat", "text": u, "reply": a, "fact": None, "value": None})
            ts += rng.uniform(1.0, 14.0) * DAY
            for e in events:
                for role, text in (("user", e["text"]), ("assistant", e["reply"])):
                    ts += rng.uniform(20.0, 90.0)
                    turns.append({
                        "i": len(turns), "session": f"s{s:02d}", "role": role, "text": text, "ts": round(ts, 3),
                        "kind": e["kind"] if role == "user" else "reply", "fact": e["fact"] if role == "user" else None,
                        "value": e["value"] if role == "user" else None,
                    })  # fmt: skip
        n = len(turns)
        user_turn = {(t["fact"], t["value"], t["kind"]): t for t in turns if t["fact"]}

        def last_mention(value: str) -> int:
            return max(t["i"] for t in turns if mentions_value(t["text"], value))

        contradictions = []
        questions: list[dict[str, Any]] = []
        end_ts = turns[-1]["ts"] + DAY
        for key, fact in self.facts.items():
            ekey, attr = fact["entity"], fact["attribute"]
            for v in fact["versions"]:
                t = user_turn[(key, v["value"], v["how"])]
                v["turn"], v["ts"] = t["i"], t["ts"]
                del v["session"]
            for c in fact["contradictions"]:
                t = user_turn[(key, c["value"], "contradiction")]
                c["turn"], c["ts"] = t["i"], t["ts"]
                del c["session"]
                contradictions.append({"turn": t["i"], "fact": key, "value": c["value"], "against": c["against"]})
            cur = fact["versions"][-1]["value"]
            stale = [v["value"] for v in fact["versions"][:-1]]
            alias_shift = False
            if ekey == "self":
                phrasing = "paraphrase" if attr in PARAPHRASE and rng.random() < 0.2 else "lexical"
                query = PARAPHRASE[attr] if phrasing == "paraphrase" else rng.choice(["What is my {a}?", "Remind me, what is my {a}?", "What is my {a} now?"]).format(a=attr)
            else:
                phrasing = "lexical"
                others = [a for a in self.entities[ekey]["aliases"] if a != fact["plant_alias"]]
                alias = rng.choice(others)
                alias_shift = True
                query = rng.choice(["What is {e}'s {a}?", "Remind me, what is {e}'s {a}?"]).format(e=alias, a=attr)
            if fact["contradictions"]:
                qtype = "contested"
            elif stale:
                qtype = "current"
            else:
                qtype = "recall"
            if attr == "badge code":
                qtype = "recall"
            lm = last_mention(cur)
            questions.append({
                "qid": f"{self.conv_id}-q{len(questions)}", "type": qtype, "query": query, "fact": key, "expected": cur,
                "stale": stale + [c["value"] for c in fact["contradictions"]], "phrasing": phrasing, "alias_shift": alias_shift,
                "now": round(end_ts, 3), "as_of": None, "evidence_turn": lm, "distance_turns": n - lm,
            })  # fmt: skip
            # history question: which value held at an earlier time
            if len(fact["versions"]) >= 2 and not fact["contradictions"] and rng.random() < 0.5:
                i = rng.randrange(len(fact["versions"]) - 1)
                a_, b_ = fact["versions"][i], fact["versions"][i + 1]
                if b_["how"] == "update":
                    who = "my" if ekey == "self" else self.entities[ekey]["canonical"] + "'s"
                    lm = max(t["i"] for t in turns if t["ts"] <= (a_["ts"] + b_["ts"]) / 2 and mentions_value(t["text"], a_["value"]))
                    questions.append({
                        "qid": f"{self.conv_id}-q{len(questions)}", "type": "as_of", "query": f"What was {who} {attr} at that time?",
                        "fact": key, "expected": a_["value"], "stale": [v["value"] for v in fact["versions"] if v["value"] != a_["value"]],
                        "phrasing": "lexical", "alias_shift": False, "now": round(end_ts, 3),
                        "as_of": round((a_["ts"] + b_["ts"]) / 2, 3), "evidence_turn": lm, "distance_turns": n - lm,
                    })  # fmt: skip
        return {
            "conv_id": self.conv_id, "tenant": self.tenant, "user_id": self.user_id, "user_name": self.user_name,
            "badge": self.badge, "entities": self.entities, "multi": self.multi, "facts": list(self.facts.values()),
            "contradictions": contradictions, "turns": turns, "questions": questions,
        }  # fmt: skip


def generate(seed: int = SEED, n_tenants: int = N_TENANTS, users_per_tenant: int = USERS_PER_TENANT) -> list[dict[str, Any]]:
    self_check()
    rng = random.Random(seed)
    convs = []
    for t in range(n_tenants):
        for u in range(users_per_tenant):
            # user ids repeat across tenants on purpose: isolation must not depend on unique user ids
            conv = Conversation(random.Random(rng.getrandbits(64)), f"t{t:02d}", f"user-{u:02d}", f"t{t:02d}-u{u:02d}", 1_750_000_000.0 + rng.uniform(0, 30) * DAY)
            convs.append(conv.build())
    return convs


def write(convs: list[dict[str, Any]], out_dir: Path, seed: int) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = "".join(json.dumps(c, separators=(",", ":"), sort_keys=True) + "\n" for c in convs).encode()
    path = out_dir / "conversations.jsonl.gz"
    with open(path, "wb") as fh, gzip.GzipFile(fileobj=fh, mode="wb", mtime=0, filename="") as gz:
        gz.write(raw)
    kinds: dict[str, int] = {}
    qtypes: dict[str, int] = {}
    for c in convs:
        for t in c["turns"]:
            kinds[t["kind"]] = kinds.get(t["kind"], 0) + 1
        for q in c["questions"]:
            qtypes[q["type"]] = qtypes.get(q["type"], 0) + 1
    manifest = {
        "seed": seed, "generator": "bench/generate_dataset.py", "file": path.name,
        "sha256_uncompressed": hashlib.sha256(raw).hexdigest(), "conversations": len(convs),
        "tenants": len({c["tenant"] for c in convs}), "sessions": sum(len({t["session"] for t in c["turns"]}) for c in convs),
        "turns": sum(len(c["turns"]) for c in convs), "user_turns_by_kind": dict(sorted(kinds.items())),
        "facts": sum(len(c["facts"]) for c in convs),
        "fact_updates": sum(len(f["versions"]) - 1 for c in convs for f in c["facts"]),
        "contradictions": sum(len(c["contradictions"]) for c in convs),
        "questions": sum(len(c["questions"]) for c in convs), "questions_by_type": dict(sorted(qtypes.items())),
    }  # fmt: skip
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def load(out_dir: Path = OUT_DIR) -> list[dict[str, Any]]:
    with gzip.open(out_dir / "conversations.jsonl.gz", "rt") as fh:
        return [json.loads(line) for line in fh]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    args = ap.parse_args()
    print(json.dumps(write(generate(args.seed), args.out, args.seed), indent=2))

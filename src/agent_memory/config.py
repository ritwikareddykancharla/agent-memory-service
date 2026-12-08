"""Runtime settings. Every value can be overridden with an AMS_* environment variable."""

from __future__ import annotations

import os
from dataclasses import dataclass, fields, replace
from typing import Any

DAY = 86400.0


@dataclass(frozen=True)
class Settings:
    database_url: str = "sqlite:///./data/memory.db"
    admin_key: str = "dev-admin-key"
    llm: str = "scripted"  # scripted | bedrock
    embedder: str = "hashing"  # hashing | titan
    embed_dim: int = 256

    # short-term store
    window_turns: int = 12

    # retrieval blend
    weight_relevance: float = 0.55
    weight_recency: float = 0.20
    weight_importance: float = 0.25
    entity_match_share: float = 0.30  # share of the relevance term given to entity-link match
    recency_half_life_days: float = 30.0
    track_access: bool = True
    contested_penalty: float = 0.6

    # temporal store
    history_cap: int = 20  # superseded versions kept per (entity, attribute)

    # consolidation
    consolidate_after_days: float = 14.0
    maintenance_interval_s: float = 0.0  # 0 disables the background scheduler

    # forgetting
    retention_half_life_days: float = 45.0
    forget_threshold: float = 0.02
    forget_min_age_days: float = 30.0
    default_budget_bytes: int = 0  # 0 = unlimited
    budget_low_watermark: float = 0.9

    # fault / comparison switches
    unsafe_nonatomic: bool = False  # autocommit per statement, no idempotency log (comparison only)

    # scripted model
    scripted_seed: int = 7
    scripted_miss_rate: float = 0.0
    scripted_wrong_rate: float = 0.0

    def with_(self, **kw: Any) -> Settings:
        return replace(self, **kw)

    @classmethod
    def from_env(cls) -> Settings:
        kw: dict[str, Any] = {}
        for f in fields(cls):
            raw = os.getenv("AMS_" + f.name.upper())
            if raw is None:
                continue
            if f.type == "bool":
                kw[f.name] = raw.lower() in {"1", "true", "yes"}
            elif f.type == "int":
                kw[f.name] = int(raw)
            elif f.type == "float":
                kw[f.name] = float(raw)
            else:
                kw[f.name] = raw
        return cls(**kw)

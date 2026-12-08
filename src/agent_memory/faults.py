"""Crash-injection hook used by the restart-mid-write scenario.

AMS_FAULT="<point>:<n>" makes the process exit immediately (os._exit, no cleanup, no
rollback handler, no flushed response) the n-th time execution reaches <point>.
Unset, `hit` is a dictionary lookup and nothing else.
"""

from __future__ import annotations

import os

POINTS = ("after_episode_insert", "after_window", "after_facts", "before_commit", "after_commit")

_spec = os.getenv("AMS_FAULT", "")
_point, _, _n = _spec.partition(":")
_target = int(_n) if _n.isdigit() else 0
_count = 0


def hit(point: str) -> None:
    global _count
    if not _target or point != _point:
        return
    _count += 1
    if _count == _target:
        os._exit(137)

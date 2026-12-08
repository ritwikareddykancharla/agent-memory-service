"""Generates doc/architecture.excalidraw. Run from the repository root:

    python doc/make_architecture.py

The file it writes opens and edits normally at excalidraw.com. doc/architecture.svg is the
rendered copy shown in the README.
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from excal import (  # noqa: E402
                   BG_BLUE,
                   BG_GRAY,
                   BG_GREEN,
                   BG_RED,
                   BG_VIOLET,
                   BG_YELLOW,
                   RED,
                   STROKE_BLUE,
                   STROKE_GREEN,
                   STROKE_VIOLET,
                   STROKE_YELLOW,
                   Diagram,
)

d = Diagram()
d.title("Agent memory service",
        "Black arrows: request path.   Red dashed arrows: process killed during a write, then restart and retry.")

# clients and API
d.box("agent", 40, 450, 170, 90, "Agent\n(any client)", bg=BG_GRAY)
d.box("api", 300, 430, 200, 130, "HTTP API\nX-API-Key -> tenant\nIdempotency-Key", bg=BG_GRAY)
d.arrow([(210, 495), (300, 495)], start="agent", end="api", label="HTTP", label_at=(236, 470))

# write path
d.group(580, 270, 700, 190, "Write path: POST /v1/memory/turns")
d.box("extract", 600, 330, 180, 100, "Extract facts\n(LLMClient)")
d.box("embed", 820, 330, 180, 100, "Embed text\n(Embedder)")
d.box("txn", 1040, 310, 220, 130, "One transaction\nepisode + fact versions\n+ contradictions\n+ idempotency record",
      bg=BG_BLUE, stroke=STROKE_BLUE, size=15)
d.arrow([(500, 460), (540, 460), (540, 380), (600, 380)], start="api", end="extract", label="write",
        label_at=(546, 354))
d.arrow([(780, 380), (820, 380)], start="extract", end="embed")
d.arrow([(1000, 380), (1040, 380)], start="embed", end="txn")

# read path
d.group(580, 500, 440, 170, "Read path: POST /v1/memory/search")
d.box("link", 600, 550, 180, 100, "Link entities\nnamed in the query")
d.box("rank", 820, 550, 180, 100, "Score and rank\nrelevance + recency\n+ importance", size=15)
d.arrow([(500, 530), (540, 530), (540, 600), (600, 600)], start="api", end="link", label="read",
        label_at=(546, 608))
d.arrow([(780, 600), (820, 600)], start="link", end="rank")

# scheduler
d.group(580, 710, 440, 170, "Scheduler (background thread)")
d.box("consol", 600, 760, 180, 100, "Consolidation\nold sessions ->\nsummaries", size=15)
d.box("forget", 820, 760, 180, 100, "Forgetting\ndecay + per-tenant\nbyte budget", size=15)

# storage
d.group(1360, 270, 280, 610, "SQLite or PostgreSQL")
d.box("short", 1380, 320, 240, 90, "Short-term store\nlast N turns per session", bg=BG_YELLOW, stroke=STROKE_YELLOW,
      size=15)
d.box("epis", 1380, 430, 240, 90, "Episodic store\nturns + session summaries", bg=BG_VIOLET, stroke=STROKE_VIOLET,
      size=15)
d.box("sem", 1380, 540, 240, 110, "Semantic store\nentities and aliases\nfact versions, validity ranges",
      bg=BG_GREEN, stroke=STROKE_GREEN, size=15)
d.box("idem", 1380, 670, 240, 80, "Idempotency log\nkey -> stored response", size=15)
d.box("tenant", 1380, 770, 240, 80, "Tenants, budgets, usage", size=15)

d.arrow([(1260, 375), (1360, 375)], start="txn", label="commit", label_at=(1284, 348))
d.arrow([(1360, 600), (1000, 600)], end="rank", label="rows for this tenant", label_at=(1100, 574))
d.arrow([(1000, 810), (1360, 810)], start="forget", label="summarise, delete", label_at=(1110, 784))

# failure and recovery
d.box("fail", 1040, 130, 320, 90, "Process killed inside the write\nbefore COMMIT: nothing stored\nafter COMMIT: all stored",
      bg=BG_RED, stroke=RED, size=15)
d.box("recover", 300, 130, 380, 90,
      "Restart. Client retries with the same key:\nkey in log -> stored response\nelse -> executed once", bg=BG_RED,
      stroke=RED, size=15)
d.arrow([(1150, 310), (1150, 220)], start="txn", end="fail", color=RED, dashed=True, label="kill -9 / os._exit",
        label_at=(1164, 236))
d.arrow([(1040, 175), (680, 175)], start="fail", end="recover", color=RED, dashed=True,
        label="transaction rolls back", label_at=(780, 148))
d.arrow([(400, 220), (400, 430)], start="recover", end="api", color=RED, dashed=True,
        label="retry, same\nIdempotency-Key", label_at=(414, 300))

d.save(str(pathlib.Path(__file__).resolve().parent / "architecture.excalidraw"))

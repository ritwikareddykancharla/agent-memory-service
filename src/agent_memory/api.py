"""HTTP API (FastAPI). See doc/api.md for the full specification."""

from __future__ import annotations

import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .config import Settings
from .forgetting import BudgetExhausted
from .llm import SCRIPTED_LABEL
from .retrieval import SearchRequest
from .service import MemoryService, NotFound
from .write_path import TurnWrite


class TenantCreate(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    budget_bytes: int | None = Field(default=None, ge=0)


class BudgetUpdate(BaseModel):
    budget_bytes: int = Field(ge=0)


class TurnIn(BaseModel):
    user_id: str = Field(min_length=1, max_length=120)
    session_id: str = Field(min_length=1, max_length=120)
    role: Literal["user", "assistant", "system", "tool"]
    text: str = Field(min_length=1, max_length=8000)
    turn_index: int | None = Field(default=None, ge=0)
    ts: float | None = None
    importance: float | None = Field(default=None, ge=0.0, le=1.0)
    speaker_name: str | None = Field(default=None, max_length=120)


class Weights(BaseModel):
    relevance: float | None = Field(default=None, ge=0)
    recency: float | None = Field(default=None, ge=0)
    importance: float | None = Field(default=None, ge=0)


class SearchIn(BaseModel):
    user_id: str = Field(min_length=1, max_length=120)
    query: str = Field(min_length=1, max_length=2000)
    k: int = Field(default=5, ge=1, le=50)
    session_id: str | None = None
    as_of: float | None = None
    include_history: bool = False
    stores: list[Literal["semantic", "episodic"]] = ["semantic", "episodic"]
    weights: Weights | None = None
    now: float | None = None


class ResolveIn(BaseModel):
    keep: Literal["existing", "incoming"]


class MaintenanceIn(BaseModel):
    user_id: str | None = None
    now: float | None = None


def create_app(service: MemoryService | None = None, settings: Settings | None = None) -> FastAPI:
    svc = service or MemoryService(settings)
    stop = threading.Event()

    def scheduler() -> None:
        while not stop.wait(svc.settings.maintenance_interval_s):
            try:
                svc.run_maintenance()
            except Exception:  # noqa: BLE001 - the scheduler must survive one failed tick
                pass

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        thread = None
        if svc.settings.maintenance_interval_s > 0:
            thread = threading.Thread(target=scheduler, name="maintenance", daemon=True)
            thread.start()
        yield
        stop.set()
        if thread:
            thread.join(timeout=2)

    app = FastAPI(title="Agent memory service", version="0.1.0", lifespan=lifespan)
    app.state.service = svc

    def tenant(x_api_key: str | None = Header(default=None)) -> str:
        tid = svc.authenticate(x_api_key) if x_api_key else None
        if tid is None:
            raise HTTPException(status_code=401, detail={"code": "unauthorized", "message": "missing or unknown X-API-Key"})
        return tid

    def admin(x_admin_key: str | None = Header(default=None)) -> None:
        if x_admin_key != svc.settings.admin_key:
            raise HTTPException(status_code=401, detail={"code": "unauthorized", "message": "missing or wrong X-Admin-Key"})

    @app.exception_handler(NotFound)
    async def _nf(_: Request, exc: NotFound) -> JSONResponse:
        # the same answer whether the id never existed or belongs to another tenant
        return JSONResponse(status_code=404, content={"detail": {"code": "not_found", "message": "no such resource"}})

    @app.exception_handler(BudgetExhausted)
    async def _be(_: Request, exc: BudgetExhausted) -> JSONResponse:
        return JSONResponse(
            status_code=507,
            content={"detail": {"code": "budget_exhausted", "message": str(exc), "used_bytes": exc.used, "budget_bytes": exc.budget}},
        )

    @app.get("/healthz")
    def healthz() -> dict[str, Any]:
        return {
            "status": "ok", "llm": svc.llm.name, "llm_simulated": svc.llm.simulated,
            "llm_label": SCRIPTED_LABEL if svc.llm.simulated else "Amazon Bedrock",
            "embedder": svc.embedder.name, "storage": svc.db.dialect,
        }  # fmt: skip

    # ---- admin ------------------------------------------------------------
    @app.post("/v1/admin/tenants", status_code=201, dependencies=[Depends(admin)])
    def create_tenant(body: TenantCreate) -> dict[str, Any]:
        return svc.create_tenant(body.name, body.budget_bytes)

    @app.put("/v1/admin/tenants/{tenant_id}/budget", dependencies=[Depends(admin)])
    def set_budget(tenant_id: str, body: BudgetUpdate) -> dict[str, Any]:
        if tenant_id not in svc.tenant_ids():
            raise NotFound(tenant_id)
        svc.set_budget(tenant_id, body.budget_bytes)
        return {"tenant_id": tenant_id, "budget_bytes": body.budget_bytes}

    @app.post("/v1/admin/maintenance", dependencies=[Depends(admin)])
    def maintenance_all(body: MaintenanceIn | None = None) -> dict[str, Any]:
        return svc.run_maintenance(body.now if body else None)

    # ---- write / read --------------------------------------------------------
    @app.post("/v1/memory/turns")
    def write(body: TurnIn, tid: str = Depends(tenant), idempotency_key: str | None = Header(default=None)) -> dict[str, Any]:
        w = TurnWrite(
            user_id=body.user_id, session_id=body.session_id, role=body.role, text=body.text,
            ts=body.ts if body.ts is not None else time.time(), turn_index=body.turn_index,
            importance=body.importance, speaker_name=body.speaker_name,
        )  # fmt: skip
        if idempotency_key is None and body.turn_index is None:
            raise HTTPException(status_code=400, detail={"code": "idempotency_required", "message": "send an Idempotency-Key header or a turn_index"})
        return svc.write_turn(tid, w, idempotency_key)

    @app.post("/v1/memory/search")
    def do_search(body: SearchIn, tid: str = Depends(tenant)) -> dict[str, Any]:
        weights = {k: v for k, v in (body.weights.model_dump() if body.weights else {}).items() if v is not None}
        return svc.search(
            tid,
            SearchRequest(
                user_id=body.user_id, query=body.query, k=body.k, now=body.now or 0.0, session_id=body.session_id,
                as_of=body.as_of, include_history=body.include_history, stores=tuple(body.stores), weights=weights,
            ),  # fmt: skip
        )

    @app.get("/v1/sessions/{session_id}/window")
    def get_window(session_id: str, user_id: str, tid: str = Depends(tenant)) -> dict[str, Any]:
        return {"session_id": session_id, "max_turns": svc.settings.window_turns, "turns": svc.window(tid, user_id, session_id)}

    # ---- inspection ------------------------------------------------------------
    @app.get("/v1/facts")
    def facts(user_id: str, status: str | None = None, tid: str = Depends(tenant)) -> dict[str, Any]:
        return {"facts": svc.list_facts(tid, user_id, status)}

    @app.get("/v1/facts/{fact_id}")
    def fact(fact_id: str, tid: str = Depends(tenant)) -> dict[str, Any]:
        return svc.get_fact(tid, fact_id)

    @app.get("/v1/facts/{fact_id}/history")
    def history(fact_id: str, tid: str = Depends(tenant)) -> dict[str, Any]:
        return svc.fact_history(tid, fact_id)

    @app.get("/v1/episodes/{episode_id}")
    def episode(episode_id: str, tid: str = Depends(tenant)) -> dict[str, Any]:
        return svc.get_episode(tid, episode_id)

    @app.get("/v1/entities")
    def entities(user_id: str, tid: str = Depends(tenant)) -> dict[str, Any]:
        return {"entities": svc.list_entities(tid, user_id)}

    @app.get("/v1/contradictions")
    def contradictions(user_id: str, status: str | None = None, tid: str = Depends(tenant)) -> dict[str, Any]:
        return {"contradictions": svc.list_contradictions(tid, user_id, status)}

    @app.post("/v1/contradictions/{contradiction_id}/resolve")
    def resolve(contradiction_id: str, body: ResolveIn, tid: str = Depends(tenant)) -> dict[str, Any]:
        return svc.resolve_contradiction(tid, contradiction_id, body.keep)

    # ---- maintenance ---------------------------------------------------------
    @app.post("/v1/maintenance/consolidate")
    def do_consolidate(body: MaintenanceIn | None = None, tid: str = Depends(tenant)) -> dict[str, Any]:
        return svc.consolidate(tid, body.now if body else None, body.user_id if body else None)

    @app.post("/v1/maintenance/forget")
    def do_forget(body: MaintenanceIn | None = None, tid: str = Depends(tenant)) -> dict[str, Any]:
        return svc.forget(tid, body.now if body else None)

    @app.get("/v1/usage")
    def usage(tid: str = Depends(tenant)) -> dict[str, Any]:
        return svc.usage(tid)

    @app.delete("/v1/users/{user_id}")
    def delete_user(user_id: str, tid: str = Depends(tenant)) -> dict[str, Any]:
        return svc.delete_user(tid, user_id)

    ui_dir = Path(os.getenv("AMS_UI_DIR", Path(__file__).resolve().parents[2] / "ui"))
    if ui_dir.is_dir():
        app.mount("/", StaticFiles(directory=ui_dir, html=True), name="ui")
    return app


def app_factory() -> FastAPI:
    """uvicorn entry point: `uvicorn agent_memory.api:app_factory --factory`."""
    return create_app()

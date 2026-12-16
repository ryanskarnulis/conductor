from __future__ import annotations

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

import structlog
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.routing import APIRouter

from app.ai import turn_events
from app.ai.providers.llamacpp import provider_from_settings
from app.api import (
    routes_agent,
    routes_fleet,
    routes_memory,
    routes_page,
    routes_threads,
    routes_voice,
    turn_activity,
)
from app.config import get_settings
from app.db.session import SessionLocal
from app.fleet.manifests import fleet_from_settings
from app.fleet.tools import build_delegate_tools, default_client_factory
from app.logging_config import RequestIDMiddleware, configure_logging
from app.services.job_watcher import JobWatcher
from app.services.thinker import Thinker, think_provider_from_settings

logger = structlog.get_logger(__name__)

api_router = APIRouter()
api_router.include_router(routes_agent.router)
api_router.include_router(routes_threads.router)
api_router.include_router(routes_page.router)
api_router.include_router(routes_fleet.router)
api_router.include_router(routes_memory.router)
api_router.include_router(routes_voice.router)
api_router.include_router(routes_voice.status_router)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Discover the fleet once per process: register the ``ask_<app>`` tools on
    the shared registry and stash the fleet for ``routes_agent.get_conductor``
    (and ``routes_fleet``'s proxy). The MCP server does the same in its own
    ``main()`` — two drivers, one registry shape.

    Jobs (#76): job events go to the live channel, and the job watcher runs
    for the app's life (one thread; a restart resumes from the ledger)."""
    configure_logging()
    fleet = fleet_from_settings()
    client_factory = default_client_factory()
    build_delegate_tools(fleet, client_factory)
    app.state.fleet = fleet
    # Thread cleanup (#262) reaches the apps the way the ask tools do.
    app.state.client_factory = client_factory
    turn_events.set_job_sink(turn_activity.publish_job)
    watcher: JobWatcher | None = None
    if get_settings().conductor_job_watcher:
        narrate = get_settings().conductor_narrator
        # Conductor's own think jobs (#78) run on the 26B, in the background.
        thinker = (
            Thinker(SessionLocal, fleet, provider=think_provider_from_settings)
            if get_settings().thinking
            else None
        )
        watcher = JobWatcher(
            SessionLocal,
            fleet,
            provider=provider_from_settings if narrate else None,
            thinker=thinker,
        )
        watcher.start()
    app.state.job_watcher = watcher
    logger.info(
        "startup",
        env=get_settings().app_env,
        timezone=get_settings().conductor_timezone,
        agents=[fleet_app.name for fleet_app in fleet.agent_apps()],
    )
    try:
        yield
    finally:
        if watcher is not None:
            watcher.stop()


app = FastAPI(title="Conductor", lifespan=lifespan)
app.add_middleware(RequestIDMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=get_settings().cors_origins,
    allow_origin_regex=get_settings().cors_origin_regex,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(api_router, prefix="/api")


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "env": get_settings().app_env}


if __name__ == "__main__":
    uvicorn.run(
        "app.main:app",
        host=get_settings().api_host,
        port=get_settings().api_port,
        reload=True,
    )

"""FastAPI app. Run from backend/ with:

    uvicorn app.main:app --reload --port 8010
"""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .api.globe import router as globe_router
from .api.routes import router
from .api.ws import install_bridge, ws_router
from .core.config import settings
from .core.db import get_conn


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_conn()  # create schema on first boot
    install_bridge(asyncio.get_running_loop())
    yield


app = FastAPI(title="Orbital Collision Watch", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)
app.include_router(globe_router)
app.include_router(ws_router)


@app.get("/")
def root() -> dict:
    return {"service": "orbital-collision-watch", "docs": "/docs"}

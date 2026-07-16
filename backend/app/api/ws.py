"""WebSocket bridge: pipeline events (published from worker threads) are
forwarded onto the asyncio loop and fanned out to connected clients."""
from __future__ import annotations

import asyncio
import json

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from ..core import events

ws_router = APIRouter()

_clients: set[WebSocket] = set()
_loop: asyncio.AbstractEventLoop | None = None


async def _broadcast(event: dict) -> None:
    dead = []
    for ws in list(_clients):
        try:
            await ws.send_text(json.dumps(event))
        except Exception:
            dead.append(ws)
    for ws in dead:
        _clients.discard(ws)


def _on_event(event: dict) -> None:
    """Called from pipeline worker threads — hop onto the asyncio loop."""
    if _loop is not None and not _loop.is_closed():
        asyncio.run_coroutine_threadsafe(_broadcast(event), _loop)


def install_bridge(loop: asyncio.AbstractEventLoop) -> None:
    global _loop
    _loop = loop
    events.subscribe(_on_event)


@ws_router.websocket("/ws")
async def ws_endpoint(ws: WebSocket) -> None:
    await ws.accept()
    _clients.add(ws)
    try:
        await ws.send_text(json.dumps({"type": "hello", **events.last_status()}))
        while True:
            # Clients don't need to send anything; this keeps the socket open
            # and lets us notice disconnects.
            await ws.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        _clients.discard(ws)

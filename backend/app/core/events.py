"""Tiny thread-safe pub/sub bus. The pipeline (running in a worker thread)
publishes status events; the WebSocket layer bridges them onto the event
loop for connected clients."""
from __future__ import annotations

import threading
from datetime import datetime, timezone
from typing import Callable

_lock = threading.Lock()
_subscribers: list[Callable[[dict], None]] = []
_last_status: dict = {"stage": "idle", "message": "", "at": None}


def subscribe(cb: Callable[[dict], None]) -> Callable[[], None]:
    with _lock:
        _subscribers.append(cb)

    def unsubscribe() -> None:
        with _lock:
            if cb in _subscribers:
                _subscribers.remove(cb)

    return unsubscribe


def publish(stage: str, message: str, **extra) -> None:
    global _last_status
    event = {
        "stage": stage,
        "message": message,
        "at": datetime.now(timezone.utc).isoformat(),
        **extra,
    }
    with _lock:
        _last_status = event
        subs = list(_subscribers)
    for cb in subs:
        try:
            cb(event)
        except Exception:
            pass  # a dead subscriber must never break the pipeline


def last_status() -> dict:
    with _lock:
        return dict(_last_status)

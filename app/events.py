import asyncio
import json
import threading
from collections.abc import AsyncIterator
from datetime import datetime, timezone
from typing import Any

MAX_SUBSCRIBERS = 64
MAX_QUEUE_SIZE = 64


class EventBroker:
    """Thread-safe pub/sub broker bridging worker threads to async SSE clients."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._subscribers: set[tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any]]]] = (
            set()
        )

    def publish(self, event_type: str, payload: dict[str, Any]) -> None:
        message = {
            "type": event_type,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "data": payload,
        }
        with self._lock:
            targets = list(self._subscribers)
        for loop, queue in targets:
            if loop.is_closed():
                continue
            try:
                loop.call_soon_threadsafe(self._enqueue, queue, message)
            except RuntimeError:
                continue

    @staticmethod
    def _enqueue(queue: asyncio.Queue[dict[str, Any]], message: dict[str, Any]) -> None:
        if queue.full():
            try:
                queue.get_nowait()
            except asyncio.QueueEmpty:
                pass
        try:
            queue.put_nowait(message)
        except asyncio.QueueFull:
            pass

    async def subscribe(self, heartbeat_seconds: float = 20.0) -> AsyncIterator[str]:
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=MAX_QUEUE_SIZE)
        entry = (loop, queue)
        with self._lock:
            if len(self._subscribers) >= MAX_SUBSCRIBERS:
                oldest = next(iter(self._subscribers))
                self._subscribers.discard(oldest)
            self._subscribers.add(entry)
        try:
            yield ": connected\n\n"
            while True:
                try:
                    message = await asyncio.wait_for(queue.get(), timeout=heartbeat_seconds)
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
                    continue
                encoded = json.dumps(message, default=str)
                yield f"event: {message['type']}\ndata: {encoded}\n\n"
        finally:
            with self._lock:
                self._subscribers.discard(entry)

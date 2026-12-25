"""Async Pub-Sub EventBus with bounded queues & backpressure (PRD Sec 6.4)."""

from __future__ import annotations

import asyncio
from collections import defaultdict


class EventBus:
    """Non-blocking async pub-sub bus with drop counters under backpressure."""

    def __init__(self, maxsize: int = 256) -> None:
        self._subs: dict[str, list[asyncio.Queue[bytes]]] = defaultdict(list)
        self._maxsize = maxsize
        self.dropped: dict[str, int] = defaultdict(int)
        self.delivered: dict[str, int] = defaultdict(int)

    def subscribe(self, topic: str) -> asyncio.Queue[bytes]:
        q: asyncio.Queue[bytes] = asyncio.Queue(maxsize=self._maxsize)
        self._subs[topic].append(q)
        return q

    async def publish(self, topic: str, payload: bytes, *, timeout: float = 0.2) -> None:
        for q in self._subs[topic]:
            try:
                await asyncio.wait_for(q.put(payload), timeout=timeout)
                self.delivered[topic] += 1
            except TimeoutError:
                self.dropped[topic] += 1
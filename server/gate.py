"""Single-inference gate with a bounded FIFO queue (pure Python).

One inference runs at a time. ``live`` requests may wait while fewer than
``max_queue`` others are waiting; ``background`` requests run only when the gate
is idle AND nothing waits, otherwise they are rejected immediately so they can
never get ahead of live requests.
"""

from __future__ import annotations

import threading
from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager


class Busy(Exception):
    """Queue is full (or a background request found the gate occupied)."""


class InferenceGate:
    def __init__(self, max_queue: int) -> None:
        if max_queue < 0:
            raise ValueError("max_queue must be >= 0")
        self._max_queue = max_queue
        self._cond = threading.Condition()
        self._running = False
        self._queue: deque[object] = deque()

    @property
    def running(self) -> bool:
        return self._running

    @property
    def waiting(self) -> int:
        return len(self._queue)

    @contextmanager
    def slot(self, priority: str) -> Iterator[None]:
        ticket = object()
        with self._cond:
            if priority == "background":
                if self._running or self._queue:
                    raise Busy()
            elif self._running or self._queue:
                if len(self._queue) >= self._max_queue:
                    raise Busy()
            if self._running or self._queue:
                self._queue.append(ticket)
                try:
                    while self._running or self._queue[0] is not ticket:
                        self._cond.wait()
                finally:
                    # Leave the queue even if waiting is interrupted.
                    if self._queue and self._queue[0] is ticket:
                        self._queue.popleft()
                    elif ticket in self._queue:
                        self._queue.remove(ticket)
            self._running = True
        try:
            yield
        finally:
            with self._cond:
                self._running = False
                self._cond.notify_all()

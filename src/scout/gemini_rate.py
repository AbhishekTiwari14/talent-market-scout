"""In-process rolling limit for Gemini 3.8 Flash extraction."""

from collections import deque
from collections.abc import Callable
from threading import Lock
from time import monotonic, sleep

FLASH_38 = "gemini-3.8-flash"


class RequestWindow:
    def __init__(
        self,
        limit: int,
        *,
        now: Callable[[], float] = monotonic,
        wait: Callable[[float], None] = sleep,
    ) -> None:
        self._limit = limit
        self._now = now
        self._wait = wait
        self._starts: deque[float] = deque()
        self._lock = Lock()

    def reserve(self, allowed: Callable[[], bool] | None = None) -> bool:
        while True:
            with self._lock:
                now = self._now()
                while self._starts and now - self._starts[0] >= 60:
                    self._starts.popleft()
                if len(self._starts) < self._limit:
                    if allowed is not None and not allowed():
                        return False
                    self._starts.append(now)
                    return True
                delay = self._starts[0] + 60 - now
            self._wait(delay)


FLASH_38_WINDOW = RequestWindow(5)

"""A single bounded 503 retry for an explicitly guarded Gemini dispatch."""

from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from random import random
from time import sleep
from typing import Protocol

from scout.adzuna import retry_delay


class GeminiResponse(Protocol):
    @property
    def status_code(self) -> int: ...

    @property
    def headers(self) -> Mapping[str, str]: ...

    def close(self) -> None: ...


class GeminiDispatchStopped(RuntimeError):
    """A stopped recovery must not dispatch further requests."""


class GeminiRecovery:
    """Apply to one serialized recovery scope, with all sends metered by the caller."""

    def __init__(
        self,
        *,
        on_stop: Callable[[str], None],
        on_retry: Callable[[float], None],
        pause: Callable[[float], None] = sleep,
        jitter: Callable[[], float] = random,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
        max_delay: float = 45,
    ) -> None:
        self._on_stop = on_stop
        self._on_retry = on_retry
        self._pause = pause
        self._jitter = jitter
        self._now = now
        self._max_delay = max_delay
        self.stopped = False

    def stop(self, reason: str) -> None:
        if not self.stopped:
            self.stopped = True
            self._on_stop(reason)

    def dispatch[R: GeminiResponse](
        self, send: Callable[[], R], *, can_retry: Callable[[], bool]
    ) -> R:
        if self.stopped:
            raise GeminiDispatchStopped("Gemini recovery dispatch is stopped")
        response = send()
        if response.status_code != 503:
            return response
        if not can_retry():
            self.stop("retry_budget")
            return response
        delay = max(8.0, retry_delay(response.headers.get("Retry-After"), 0, self._now))
        if delay > self._max_delay:
            self.stop("retry_after_exceeds_wait")
            return response
        delay = min(delay + self._jitter(), self._max_delay)
        response.close()
        self._on_retry(delay)
        self._pause(delay)
        response = send()
        if response.status_code == 503:
            self.stop("persistent_503")
        return response

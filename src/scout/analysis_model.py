"""Native Gemini analysis with a transport-level request ceiling."""

from __future__ import annotations

from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import UTC, datetime
from json import JSONDecodeError
from random import random
from threading import Condition, Lock, get_ident
from time import perf_counter, sleep
from typing import Any

import httpx
import httpx2
from langchain_core.messages import AIMessage
from langsmith import tracing_context

from scout.adzuna import retry_delay
from scout.analysis import AnalysisModelError, ModelAttempt, ModelReply
from scout.evidence import ExtractionBatch
from scout.gemini import gemini_model
from scout.gemini_rate import FLASH_38, FLASH_38_WINDOW, RequestWindow


def _error_code(error: BaseException) -> str:
    chain: BaseException | None = error
    while chain is not None:
        status = getattr(chain, "status_code", None) or getattr(chain, "code", None)
        if isinstance(status, int) and 100 <= status <= 599:
            message = str(chain).casefold()
            suffix = "_schema" if "schema" in message else ""
            return f"model_error_http_{status}{suffix}"
        if isinstance(chain, httpx.TransportError):
            return "model_transport_error"
        chain = chain.__cause__ or chain.__context__
    return "model_error"


def _writer_error(error: BaseException, status: int | None, sent: bool) -> str:
    if status in (401, 403, 429):
        return {401: "authentication", 403: "permission", 429: "rate_limited"}[status]
    if status is not None and 500 <= status <= 599:
        return "provider_5xx"
    seen: set[int] = set()
    chain: BaseException | None = error
    while chain is not None and id(chain) not in seen:
        seen.add(id(chain))
        if isinstance(chain, (httpx.ConnectTimeout, httpx2.ConnectTimeout)):
            return "connect_timeout"
        if isinstance(chain, (httpx.ReadTimeout, httpx2.ReadTimeout)):
            return "read_timeout"
        if isinstance(chain, (httpx.TransportError, httpx2.TransportError)):
            return "transport_error"
        if status in (400, 422) and "schema" in str(chain).casefold():
            return "unsupported_schema"
        if isinstance(chain, JSONDecodeError) and sent:
            return "malformed_response"
        chain = chain.__cause__ or chain.__context__
    if not sent:
        return "request_construction"
    if status is not None and 400 <= status <= 499:
        return "provider_request_rejected"
    return "malformed_response" if status == 200 else "transport_error"


@dataclass(frozen=True)
class StructuredReply(ModelReply):
    diagnostic: str | None = None


class _ExtractionRun:
    """Per-client dispatch gate shared by all extraction workers in one run."""

    def __init__(self, budget: int) -> None:
        self.budget = budget
        self.requests = 0
        self.stopped: str | None = None
        self.retry_used = False
        self.retry_owner: int | None = None
        self.condition = Condition(Lock())

    def authorize(self) -> None:
        owner = get_ident()
        with self.condition:
            while self.retry_owner is not None and self.retry_owner != owner and not self.stopped:
                self.condition.wait()
            if self.stopped:
                raise AnalysisModelError(f"analysis_stopped_{self.stopped}")
            if self.requests >= self.budget:
                self.stopped = "model_budget"
                self.condition.notify_all()
                raise AnalysisModelError("model_budget")
            self.requests += 1

    def check_open(self) -> None:
        owner = get_ident()
        with self.condition:
            while self.retry_owner is not None and self.retry_owner != owner and not self.stopped:
                self.condition.wait()
            if self.stopped:
                raise AnalysisModelError(f"analysis_stopped_{self.stopped}")

    def dispatch(self, pace: RequestWindow | None) -> None:
        if pace is None:
            self.authorize()
            return
        while True:
            self.check_open()
            if pace.reserve(self._try_authorize):
                return

    def _try_authorize(self) -> bool:
        owner = get_ident()
        with self.condition:
            if self.stopped or (self.retry_owner is not None and self.retry_owner != owner):
                return False
            if self.requests >= self.budget:
                self.stopped = "model_budget"
                self.condition.notify_all()
                return False
            self.requests += 1
            return True

    def stop(self, reason: str) -> None:
        with self.condition:
            if self.stopped is None:
                self.stopped = reason
            self.condition.notify_all()

    def begin_retry(self) -> bool:
        owner = get_ident()
        with self.condition:
            if self.retry_used:
                if self.stopped is None:
                    self.stopped = "persistent_503"
                self.retry_owner = None
                self.condition.notify_all()
                return False
            self.retry_used = True
            if self.stopped:
                return False
            if self.requests >= self.budget:
                self.stopped = "retry_budget"
                self.condition.notify_all()
                return False
            self.retry_owner = owner
            return True

    def finish_retry(self, *, persistent: bool = False) -> None:
        with self.condition:
            if persistent and self.stopped is None:
                self.stopped = "persistent_503"
            self.retry_owner = None
            self.condition.notify_all()


_REQUEST_ATTEMPTS: ContextVar[list[ModelAttempt] | None] = ContextVar(
    "scout_gemini_request_attempts", default=None
)


def _record_attempt(start: float, status: int | None, issue: str | None = None) -> None:
    attempts = _REQUEST_ATTEMPTS.get()
    if attempts is None:
        return
    if issue is None and status is not None and status >= 400:
        issue = f"model_error_http_{status}"
    attempts.append(ModelAttempt(round((perf_counter() - start) * 1000), issue))


class _RetryTransport:
    def __init__(
        self,
        transport: Any,
        recovery: _ExtractionRun,
        pace: RequestWindow | None,
        *,
        pause: Callable[[float], None],
        jitter: Callable[[], float],
        now: Callable[[], datetime],
        on_dispatch: Callable[[], None],
    ) -> None:
        self._transport = transport
        self._recovery = recovery
        self._pace = pace
        self._pause = pause
        self._jitter = jitter
        self._now = now
        self._on_dispatch = on_dispatch

    def handle_request(self, request: Any) -> Any:
        response = self._send(request)
        status = response.status_code
        if status in (401, 403, 429):
            self._recovery.stop(f"http_{status}")
            return response
        if status != 503:
            return response
        if not self._recovery.begin_retry():
            self._recovery.finish_retry(persistent=self._recovery.stopped == "persistent_503")
            return response
        delay = max(8.0, retry_delay(response.headers.get("Retry-After"), 0, self._now))
        if delay > 45.0:
            self._recovery.stop("retry_after_exceeds_wait")
            self._recovery.finish_retry()
            return response
        response.close()
        try:
            self._pause(min(delay + self._jitter(), 45.0))
            repeated = self._send(request)
        except Exception:
            self._recovery.finish_retry()
            raise
        self._recovery.finish_retry(persistent=repeated.status_code == 503)
        return repeated

    def _send(self, request: Any) -> Any:
        self._recovery.dispatch(self._pace)
        self._on_dispatch()
        started = perf_counter()
        try:
            response = self._transport.handle_request(request)
        except Exception as error:
            code = _error_code(error)
            _record_attempt(started, None, code)
            raise
        _record_attempt(started, response.status_code)
        return response

    def close(self) -> None:
        self._transport.close()


class _HttpxRetryTransport(_RetryTransport, httpx.BaseTransport):
    def __init__(self, transport: httpx.BaseTransport, *args: Any, **kwargs: Any) -> None:
        _RetryTransport.__init__(self, transport, *args, **kwargs)


class _Httpx2RetryTransport(_RetryTransport, httpx2.BaseTransport):
    def __init__(self, transport: httpx2.BaseTransport, *args: Any, **kwargs: Any) -> None:
        _RetryTransport.__init__(self, transport, *args, **kwargs)


def _provider_schema(value: Any) -> Any:
    # Keep Gemini's generation grammar small. Python enforces string and array
    # lengths, regex patterns and extra fields after decoding the response.
    if isinstance(value, dict):
        return {
            key: _provider_schema(item)
            for key, item in value.items()
            if key
            not in {
                "title",
                "default",
                "pattern",
                "minLength",
                "maxLength",
                "maxItems",
                "additionalProperties",
            }
        }
    if isinstance(value, list):
        return [_provider_schema(item) for item in value]
    return value


class StructuredGemini:
    def __init__(
        self,
        model_id: str,
        api_key: str,
        budget: int,
        schema: dict[str, Any],
        *,
        writer_diagnostics: bool = False,
        transport: httpx.BaseTransport | httpx2.BaseTransport | None = None,
        pace: RequestWindow | None = None,
        extraction_budget: int | None = None,
        on_dispatch: Callable[[], None] | None = None,
        pause: Callable[[float], None] = sleep,
        jitter: Callable[[], float] = random,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self.requests = 0
        self._writer_diagnostics = writer_diagnostics
        self.http_status: int | None = None
        lock = Lock()
        self._recovery = (
            _ExtractionRun(extraction_budget) if extraction_budget is not None else None
        )
        self._pause = pause
        self._jitter = jitter
        self._now = now
        self._on_dispatch = on_dispatch or (lambda: None)

        def reserve(request: httpx.Request | httpx2.Request) -> None:
            if self._recovery is not None:
                self._recovery.check_open()
                return
            with lock:
                if self.requests >= budget:
                    raise AnalysisModelError("model_budget")
                self.requests += 1
            if pace is not None:
                pace.reserve()
            self._on_dispatch()

        def status(response: httpx.Response | httpx2.Response) -> None:
            self.http_status = response.status_code
            if self._recovery is None:
                return
            if response.status_code in (401, 403, 429):
                self._recovery.stop(f"http_{response.status_code}")

        hooks: dict[str, list[Any]] = {"request": [reserve]}
        if writer_diagnostics or self._recovery is not None:
            hooks["response"] = [status]
        client_args: dict[str, Any] = {
            "event_hooks": hooks,
            "follow_redirects": False,
        }
        if self._recovery is not None:

            def dispatched() -> None:
                self._on_dispatch()
                with lock:
                    self.requests += 1

            if transport is None:
                import os

                backend = os.environ.get("GOOGLE_GENAI_HTTP_CLIENT", "").casefold().strip()
                use_httpx2 = backend != "httpx"
                transport = (
                    httpx2.HTTPTransport(retries=0)
                    if use_httpx2
                    else httpx.HTTPTransport(retries=0)
                )
            options = {
                "pause": pause,
                "jitter": jitter,
                "now": now,
                "on_dispatch": dispatched,
            }
            if isinstance(transport, httpx2.BaseTransport):
                client_args["transport"] = _Httpx2RetryTransport(
                    transport, self._recovery, pace, **options
                )
            else:
                assert isinstance(transport, httpx.BaseTransport)
                client_args["transport"] = _HttpxRetryTransport(
                    transport, self._recovery, pace, **options
                )
        elif transport is not None:
            client_args["transport"] = transport
        self._structured = gemini_model(
            model_id, api_key, client_args=client_args
        ).with_structured_output(
            _provider_schema(schema),
            method="json_schema",
            include_raw=True,
        )

    def __call__(self, prompt: str) -> ModelReply:
        before = self.requests
        request_attempts: list[ModelAttempt] = []
        token = _REQUEST_ATTEMPTS.set(request_attempts)
        if self._writer_diagnostics:
            self.http_status = None
        try:
            try:
                with tracing_context(enabled=False):
                    output = self._structured.invoke(prompt)
            except AnalysisModelError as error:
                raise AnalysisModelError(str(error), tuple(request_attempts)) from None
            except Exception as error:
                code = (
                    _writer_error(error, self.http_status, self.requests > before)
                    if self._writer_diagnostics
                    else _error_code(error)
                )
                raise AnalysisModelError(code, tuple(request_attempts)) from None
        finally:
            _REQUEST_ATTEMPTS.reset(token)
        if not isinstance(output, dict):
            return StructuredReply(None, diagnostic="malformed_response")
        raw = output.get("raw")
        usage = raw.usage_metadata if isinstance(raw, AIMessage) else None
        diagnostic = None
        if self._writer_diagnostics and output.get("parsed") is None:
            diagnostic = (
                "malformed_response"
                if isinstance(raw, AIMessage) and raw.text.strip()
                else "empty_response"
            )
        return StructuredReply(
            payload=output.get("parsed"),
            input_tokens=usage.get("input_tokens") if usage else None,
            output_tokens=usage.get("output_tokens") if usage else None,
            total_tokens=usage.get("total_tokens") if usage else None,
            diagnostic=diagnostic,
            attempts=tuple(request_attempts),
        )


class GeminiAnalysis(StructuredGemini):
    def __init__(
        self,
        model_id: str,
        api_key: str,
        budget: int,
        *,
        transport: httpx.BaseTransport | httpx2.BaseTransport | None = None,
        pause: Callable[[float], None] = sleep,
        jitter: Callable[[], float] = random,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
        on_dispatch: Callable[[], None] | None = None,
    ) -> None:
        # Keep valid rows when another row fails local validation.
        pace = FLASH_38_WINDOW if model_id.removeprefix("models/") == FLASH_38 else None
        super().__init__(
            model_id,
            api_key,
            budget,
            ExtractionBatch.model_json_schema(),
            transport=transport,
            pace=pace,
            extraction_budget=budget,
            pause=pause,
            jitter=jitter,
            now=now,
            on_dispatch=on_dispatch,
        )

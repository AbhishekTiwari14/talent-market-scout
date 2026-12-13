"""Native Gemini analysis with a transport-level request ceiling."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from json import JSONDecodeError
from threading import Lock
from typing import Any

import httpx
import httpx2
from langchain_core.messages import AIMessage
from langsmith import tracing_context

from scout.analysis import AnalysisModelError, ModelReply
from scout.evidence import ExtractionBatch
from scout.gemini import gemini_model
from scout.gemini_rate import FLASH_38, FLASH_38_WINDOW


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
        pace: Callable[[], None] | None = None,
    ) -> None:
        self.requests = 0
        self._writer_diagnostics = writer_diagnostics
        self.http_status: int | None = None
        lock = Lock()

        def reserve(request: httpx.Request | httpx2.Request) -> None:
            with lock:
                if self.requests >= budget:
                    raise AnalysisModelError("model_budget")
                self.requests += 1
            if pace is not None:
                pace()

        def status(response: httpx.Response | httpx2.Response) -> None:
            self.http_status = response.status_code

        hooks: dict[str, list[Any]] = {"request": [reserve]}
        if writer_diagnostics:
            hooks["response"] = [status]
        client_args: dict[str, Any] = {
            "event_hooks": hooks,
            "follow_redirects": False,
        }
        if transport is not None:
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
        if self._writer_diagnostics:
            self.http_status = None
        try:
            with tracing_context(enabled=False):
                output = self._structured.invoke(prompt)
        except AnalysisModelError:
            raise
        except Exception as error:
            code = (
                _writer_error(error, self.http_status, self.requests > before)
                if self._writer_diagnostics
                else _error_code(error)
            )
            raise AnalysisModelError(code) from None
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
            output.get("parsed"),
            usage.get("input_tokens") if usage else None,
            usage.get("output_tokens") if usage else None,
            usage.get("total_tokens") if usage else None,
            diagnostic,
        )


class GeminiAnalysis(StructuredGemini):
    def __init__(self, model_id: str, api_key: str, budget: int) -> None:
        # Keep valid rows when another row fails local validation.
        pace = FLASH_38_WINDOW.reserve if model_id.removeprefix("models/") == FLASH_38 else None
        super().__init__(model_id, api_key, budget, ExtractionBatch.model_json_schema(), pace=pace)

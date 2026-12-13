"""Native Gemini analysis with a transport-level request ceiling."""

from __future__ import annotations

from threading import Lock
from typing import Any

import httpx
from langchain_core.messages import AIMessage
from langsmith import tracing_context

from scout.analysis import AnalysisModelError, ModelReply
from scout.evidence import ExtractionBatch
from scout.gemini import gemini_model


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
    def __init__(self, model_id: str, api_key: str, budget: int, schema: dict[str, Any]) -> None:
        self.requests = 0
        lock = Lock()

        def reserve(request: httpx.Request) -> None:
            with lock:
                if self.requests >= budget:
                    raise AnalysisModelError("model_budget")
                self.requests += 1

        client_args: dict[str, Any] = {
            "event_hooks": {"request": [reserve]},
            "follow_redirects": False,
        }
        self._structured = gemini_model(
            model_id, api_key, client_args=client_args
        ).with_structured_output(
            _provider_schema(schema),
            method="json_schema",
            include_raw=True,
        )

    def __call__(self, prompt: str) -> ModelReply:
        try:
            with tracing_context(enabled=False):
                output = self._structured.invoke(prompt)
        except AnalysisModelError:
            raise
        except Exception as error:
            raise AnalysisModelError(_error_code(error)) from None
        if not isinstance(output, dict):
            return ModelReply(None)
        raw = output.get("raw")
        usage = raw.usage_metadata if isinstance(raw, AIMessage) else None
        return ModelReply(
            output.get("parsed"),
            usage.get("input_tokens") if usage else None,
            usage.get("output_tokens") if usage else None,
            usage.get("total_tokens") if usage else None,
        )


class GeminiAnalysis(StructuredGemini):
    def __init__(self, model_id: str, api_key: str, budget: int) -> None:
        # Keep valid rows when another row fails local validation.
        super().__init__(model_id, api_key, budget, ExtractionBatch.model_json_schema())

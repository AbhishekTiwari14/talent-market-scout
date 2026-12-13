"""Bounded Gemini extraction recovery over mocked transports."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event, Lock

import httpx2
import pytest
from test_analysis import extraction, posting, scope

from scout.analysis import (
    AnalysisDependencies,
    AnalysisModelError,
    ModelAttempt,
    ModelReply,
    analyse_batch,
    analysis_summary,
)
from scout.analysis_model import GeminiAnalysis
from scout.gemini_rate import RequestWindow

PRIMARY = "gemini-3.1-flash-lite"


def payload() -> dict[str, object]:
    return {
        "candidates": [
            {
                "content": {"role": "model", "parts": [{"text": '{"rows":[]}'}]},
                "finishReason": "STOP",
            }
        ]
    }


def response(request, status: int = 200, headers: dict[str, str] | None = None):
    data = payload() if status == 200 else {"error": {"code": status, "message": "fixture"}}
    return httpx2.Response(status, request=request, headers=headers, json=data)


def model_for(handler, *, budget: int = 4, waits: list[float] | None = None):
    return GeminiAnalysis(
        PRIMARY,
        "fixture-key",
        budget,
        transport=httpx2.MockTransport(handler),
        pause=(waits.append if waits is not None else lambda _delay: None),
        jitter=lambda: 0.0,
    )


@pytest.mark.parametrize("status", [401, 403, 429])
def test_access_and_quota_failures_stop_queued_sends_and_isolate_next_run(status):
    sent: list[int] = []

    def fail(request):
        sent.append(status)
        return response(request, status)

    run = model_for(fail)
    with pytest.raises(AnalysisModelError):
        run("extract")
    with pytest.raises(AnalysisModelError):
        run("queued")
    assert sent == [status]
    assert run.requests == 1

    next_run = model_for(lambda request: response(request))
    assert next_run("extract").attempts[0].issue is None
    assert next_run.requests == 1


def test_later_429_keeps_the_successful_batch_and_blocks_remaining_sends():
    sent = 0

    def late_rate_limit(request):
        nonlocal sent
        sent += 1
        return response(request) if sent == 1 else response(request, 429)

    model = model_for(late_rate_limit)
    assert model("first batch").attempts[0].issue is None
    with pytest.raises(AnalysisModelError):
        model("second batch")
    with pytest.raises(AnalysisModelError):
        model("third batch")
    assert sent == model.requests == 2


def test_transient_503_repeats_once_and_accounts_for_both_sends():
    sent = 0
    waits: list[float] = []

    def recover(request):
        nonlocal sent
        sent += 1
        return response(request, 503, {"Retry-After": "0"}) if sent == 1 else response(request)

    model = model_for(recover, waits=waits)
    reply = model("extract")
    assert sent == model.requests == 2
    assert [attempt.issue for attempt in reply.attempts] == ["model_error_http_503", None]
    assert waits == [8.0]


def test_persistent_503_stops_after_the_single_repeat():
    sent = 0

    def unavailable(request):
        nonlocal sent
        sent += 1
        return response(request, 503, {"Retry-After": "0"})

    model = model_for(unavailable)
    with pytest.raises(AnalysisModelError) as error:
        model("extract")
    assert [attempt.issue for attempt in error.value.attempts] == [
        "model_error_http_503",
        "model_error_http_503",
    ]
    with pytest.raises(AnalysisModelError):
        model("queued")
    assert sent == model.requests == 2


def test_503_repeat_respects_exhausted_budget_and_maximum_delay():
    sent = 0

    def short_budget(request):
        nonlocal sent
        sent += 1
        return response(request, 503, {"Retry-After": "0"})

    model = model_for(short_budget, budget=1)
    with pytest.raises(AnalysisModelError) as exhausted:
        model("extract")
    assert len(exhausted.value.attempts) == sent == model.requests == 1

    waits: list[float] = []
    too_late = model_for(lambda request: response(request, 503, {"Retry-After": "90"}), waits=waits)
    with pytest.raises(AnalysisModelError) as delayed:
        too_late("extract")
    assert len(delayed.value.attempts) == too_late.requests == 1
    assert waits == []


def test_already_in_flight_response_is_preserved_when_another_worker_gets_403():
    second_started = Event()
    lock = Lock()
    sent = 0

    def one_in_flight(request):
        nonlocal sent
        with lock:
            sent += 1
            number = sent
        if number == 1:
            assert second_started.wait(3)
            return response(request, 403)
        second_started.set()
        return response(request)

    model = model_for(one_in_flight)
    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(model, "first")
        second = executor.submit(model, "second")
        second_result = second.result(timeout=10)
        with pytest.raises(AnalysisModelError):
            first.result(timeout=10)

    assert second_result.attempts and second_result.attempts[0].issue is None
    assert sent == model.requests == 2
    with pytest.raises(AnalysisModelError):
        model("queued")
    assert sent == model.requests == 2


def test_checkpoint_telemetry_counts_each_transport_attempt():
    replies = iter(
        [
            ModelReply(
                {"rows": [extraction("p1")]},
                attempts=(
                    ModelAttempt(8, "model_error_http_503"),
                    ModelAttempt(12),
                ),
            )
        ]
    )
    rows, batches = analyse_batch(
        AnalysisDependencies(lambda _prompt: next(replies)), scope(), [posting()]
    )
    calls = next(iter(batches.values()))["calls"]
    summary = analysis_summary(
        {"postings": {"p1": {}}, "analysis_rows": rows, "analysis_calls": batches}
    )
    assert len(calls) == summary["model_calls"] == 2
    assert calls[0]["issues"] == ["model_error_http_503"]
    assert calls[1]["validated"] == 1 and calls[1]["issues"] == []


def test_blocked_request_does_not_consume_a_shared_rate_slot():
    now = 0.0
    waits: list[float] = []

    def wait(delay: float) -> None:
        nonlocal now
        waits.append(delay)
        now += delay

    window = RequestWindow(1, now=lambda: now, wait=wait)
    assert not window.reserve(lambda: False)
    assert window.reserve()
    window.reserve()
    assert waits == [60.0]

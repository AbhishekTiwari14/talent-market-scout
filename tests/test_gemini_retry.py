from datetime import UTC, datetime

import httpx
import pytest

from scout.gemini_retry import GeminiDispatchStopped, GeminiRecovery


@pytest.mark.parametrize(
    ("replies", "available", "delays", "stop"),
    [
        ([(200, None)], True, [], []),
        ([(503, "11"), (200, None)], True, [11.5], []),
        ([(503, "Sun, 13 Dec 2026 09:00:12 GMT"), (200, None)], True, [12.5], []),
        ([(503, None), (503, None)], True, [8.5], ["persistent_503"]),
        ([(503, "90")], True, [], ["retry_after_exceeds_wait"]),
        ([(503, None)], False, [], ["retry_budget"]),
        ([(400, None)], True, [], []),
        ([(401, None)], True, [], []),
        ([(403, None)], True, [], []),
        ([(429, None)], True, [], []),
    ],
)
def test_recovery_counts_dispatches_and_respects_provider_delay(replies, available, delays, stop):
    dispatched = []
    failures = []
    retries = []
    waits = []

    def transport(request):
        status, retry_after = replies[len(dispatched)]
        dispatched.append(request.content)
        headers = {"Retry-After": retry_after} if retry_after else {}
        return httpx.Response(status, headers=headers, content=b"{}")

    recovery = GeminiRecovery(
        on_stop=failures.append,
        on_retry=retries.append,
        pause=waits.append,
        jitter=lambda: 0.5,
        now=lambda: datetime(2026, 12, 13, 9, tzinfo=UTC),
    )
    with httpx.Client(transport=httpx.MockTransport(transport)) as client:

        def send():
            return client.post("https://model.example/inference", json={"prompt": "offline"})

        result = recovery.dispatch(send, can_retry=lambda: available)
        assert result.status_code == replies[-1][0]
        assert len(dispatched) == len(replies)
        assert all(content == dispatched[0] for content in dispatched)
        assert failures == stop and retries == waits == delays
        if stop:
            with pytest.raises(GeminiDispatchStopped):
                recovery.dispatch(send, can_retry=lambda: True)
            assert len(dispatched) == len(replies)


def test_successful_batches_continue_after_transient_recovery():
    stops = []
    replies = iter((503, 200, 200))
    recovery = GeminiRecovery(on_stop=stops.append, on_retry=lambda _: None, pause=lambda _: None)

    def send():
        return httpx.Response(next(replies))

    assert recovery.dispatch(send, can_retry=lambda: True).status_code == 200
    assert recovery.dispatch(send, can_retry=lambda: True).status_code == 200
    assert not stops

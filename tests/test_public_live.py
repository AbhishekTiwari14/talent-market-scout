"""Offline configuration and concurrency tests for hosted Live limits."""

from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Barrier

import pytest

from scout.public_live import (
    PUBLIC_GEMINI_LIMIT,
    PublicLiveConfig,
    PublicLiveDenied,
    PublicLiveLedger,
    PublicRunMeter,
    public_live_config,
)

NOW = datetime(2026, 12, 14, tzinfo=UTC)


def values(**overrides: object) -> dict[str, object]:
    result: dict[str, object] = {
        "SCOUT_PUBLIC_LIVE": "true",
        "SCOUT_PUBLIC_LIVE_UNTIL": "2027-01-01T00:00:00Z",
        "SCOUT_PUBLIC_ADZUNA_BUDGET": "6",
        "SCOUT_PUBLIC_GEMINI_BUDGET": "60",
        "ADZUNA_APP_ID": "placeholder-id",
        "ADZUNA_APP_KEY": "placeholder-key",
        "GOOGLE_API_KEY": "placeholder-google-key",
    }
    result.update(overrides)
    return result


def active_config(**overrides: object) -> PublicLiveConfig:
    config = public_live_config(environ=values(**overrides), now=NOW)
    assert config is not None
    return config


class FakeClock:
    def __init__(self, start: datetime = NOW) -> None:
        self.value = start

    def __call__(self) -> datetime:
        return self.value

    def advance(self, seconds: int) -> None:
        self.value += timedelta(seconds=seconds)


def test_provider_credentials_do_not_enable_hosted_live() -> None:
    credentials = {
        "ADZUNA_APP_ID": "placeholder-id",
        "ADZUNA_APP_KEY": "placeholder-key",
        "GOOGLE_API_KEY": "placeholder-google-key",
    }
    assert public_live_config(environ=credentials, now=NOW) is None
    assert public_live_config(environ=values(SCOUT_PUBLIC_LIVE="false"), now=NOW) is None
    assert public_live_config(environ=values(SCOUT_PUBLIC_LIVE="yes"), now=NOW) is None


@pytest.mark.parametrize(
    "overrides",
    [
        {"SCOUT_PUBLIC_LIVE_UNTIL": "2027-01-01T00:00:00"},
        {"SCOUT_PUBLIC_LIVE_UNTIL": "2027-01-01T00:00:00+01:00"},
        {"SCOUT_PUBLIC_LIVE_UNTIL": "not-a-date"},
        {"SCOUT_PUBLIC_LIVE_UNTIL": "2026-12-13T00:00:00Z"},
        {"SCOUT_PUBLIC_ADZUNA_BUDGET": "0"},
        {"SCOUT_PUBLIC_ADZUNA_BUDGET": "7"},
        {"SCOUT_PUBLIC_ADZUNA_BUDGET": "1.5"},
        {"SCOUT_PUBLIC_GEMINI_BUDGET": "61"},
        {"SCOUT_PUBLIC_GEMINI_BUDGET": True},
        {"ADZUNA_APP_ID": ""},
        {"ADZUNA_APP_KEY": None},
        {"GOOGLE_API_KEY": "placeholder\nvalue"},
        {"SCOUT_MODEL": "model name"},
    ],
)
def test_incomplete_or_malformed_hosted_configuration_is_disabled(overrides) -> None:
    assert public_live_config(environ=values(**overrides), now=NOW) is None


def test_root_secrets_and_server_environment_are_supported_without_mutation() -> None:
    source = values()
    config = public_live_config(secrets=source, environ={}, now=NOW)
    assert config is not None
    assert config.settings.scout_model == "gemini-3.1-flash-lite"
    assert config.settings.analysis_model == "gemini-3.1-flash-lite"
    overridden = public_live_config(
        secrets=source,
        environ={"SCOUT_PUBLIC_LIVE": "false"},
        now=NOW,
    )
    assert overridden is None
    assert source["SCOUT_PUBLIC_LIVE"] == "true"


def test_config_repr_redacts_provider_values() -> None:
    config = active_config()
    rendered = repr(config)
    assert "placeholder" not in rendered
    assert "credentials=<redacted>" in repr(config.settings)


def test_independent_cumulative_budgets_and_reopen(tmp_path: Path) -> None:
    clock = FakeClock()
    path = tmp_path / "shared" / "budget.sqlite3"
    config = active_config(SCOUT_PUBLIC_ADZUNA_BUDGET="1", SCOUT_PUBLIC_GEMINI_BUDGET="2")
    ledger = PublicLiveLedger(path, now=clock)
    assert ledger.remaining(config) == (1, 2)
    with ledger.execution("visitor-a", "run-a", new_run=True):
        ledger.reserve("adzuna", "run-a", config)
        ledger.reserve("gemini", "run-a", config)
    clock.advance(3)
    with ledger.execution("visitor-b", "run-b", new_run=True):
        ledger.reserve("gemini", "run-b", config)
        with pytest.raises(PublicLiveDenied, match="allowance"):
            ledger.reserve("adzuna", "run-b", config)
    reopened = PublicLiveLedger(path, now=clock)
    assert reopened.usage() == (1, 2)
    assert reopened.remaining(config) == (0, 0)


def test_per_run_provider_limits_are_charged_before_each_attempt(tmp_path: Path) -> None:
    config = active_config()
    ledger = PublicLiveLedger(tmp_path / "budget.sqlite3")
    with ledger.execution("visitor", "run", new_run=True):
        ledger.reserve("adzuna", "run", config)
        with pytest.raises(PublicLiveDenied):
            ledger.reserve("adzuna", "run", config)
        for _ in range(PUBLIC_GEMINI_LIMIT):
            ledger.reserve("gemini", "run", config)
        with pytest.raises(PublicLiveDenied):
            ledger.reserve("gemini", "run", config)
    assert ledger.usage() == (1, PUBLIC_GEMINI_LIMIT)


def test_last_shared_request_is_atomic_when_sessions_race(tmp_path: Path) -> None:
    ledger = PublicLiveLedger(tmp_path / "budget.sqlite3")
    config = active_config(SCOUT_PUBLIC_ADZUNA_BUDGET="1")
    barrier = Barrier(2)

    def contender(label: str) -> str:
        try:
            barrier.wait(timeout=5)
            ledger.reserve("adzuna", "one-active-run", config)
            return "charged"
        except PublicLiveDenied:
            return "denied"

    with ledger.execution("visitor", "one-active-run", new_run=True):
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(contender, ("a", "b")))
    assert results.count("charged") == 1
    assert ledger.usage() == (1, 0)


def test_simultaneous_sessions_race_for_one_active_slot(tmp_path: Path) -> None:
    ledger = PublicLiveLedger(tmp_path / "budget.sqlite3")
    barrier = Barrier(2)

    def contender(label: str) -> str:
        barrier.wait(timeout=5)
        try:
            ledger.acquire(f"visitor-{label}", f"run-{label}", new_run=True)
            return f"run-{label}"
        except PublicLiveDenied:
            return "busy"

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(contender, ("a", "b")))
    winner = next(item for item in results if item != "busy")
    ledger.release(winner)
    assert results.count("busy") == 1


def test_only_one_active_execution_and_lock_releases_after_failure(tmp_path: Path) -> None:
    clock = FakeClock()
    ledger = PublicLiveLedger(tmp_path / "budget.sqlite3", now=clock)
    with pytest.raises(RuntimeError):
        with ledger.execution("visitor-a", "run-a", new_run=True):
            with pytest.raises(PublicLiveDenied):
                ledger.acquire("visitor-b", "run-b", new_run=True)
            raise RuntimeError("mock failure")
    clock.advance(3)
    with ledger.execution("visitor-b", "run-b", new_run=True):
        ledger.reserve("gemini", "run-b", active_config())


def test_session_cooldown_is_only_for_new_runs_and_shared_throttle(tmp_path: Path) -> None:
    clock = FakeClock()
    ledger = PublicLiveLedger(tmp_path / "budget.sqlite3", now=clock)
    with ledger.execution("visitor-a", "run-a", new_run=True):
        pass
    with ledger.execution("visitor-a", "run-a", new_run=False):
        pass
    clock.advance(3)
    with pytest.raises(PublicLiveDenied, match="wait"):
        ledger.acquire("visitor-a", "run-b", new_run=True)
    clock.advance(57)
    with ledger.execution("visitor-a", "run-b", new_run=True):
        pass


def test_gemini_rolling_window_limits_twelve_starts_per_minute(tmp_path: Path) -> None:
    clock = FakeClock()
    ledger = PublicLiveLedger(tmp_path / "budget.sqlite3", now=clock)
    config = active_config()
    for number in range(12):
        if number:
            clock.advance(3)
        run_id = f"run-{number}"
        with ledger.execution(f"visitor-{number}", run_id, new_run=True):
            ledger.reserve("gemini", run_id, config)
    clock.advance(3)
    with ledger.execution("visitor-final", "run-final", new_run=True):
        with pytest.raises(PublicLiveDenied, match="busy"):
            ledger.reserve("gemini", "run-final", config)
    assert ledger.usage() == (0, 12)


def test_public_meter_rechecks_expiry_before_dispatch(tmp_path: Path) -> None:
    clock = FakeClock()
    ledger = PublicLiveLedger(tmp_path / "budget.sqlite3", now=clock)
    config = active_config()
    current: list[PublicLiveConfig | None] = [config]
    meter = PublicRunMeter(ledger, "visitor", "run", config, lambda: current[0])
    with meter.start(new_run=True):
        meter.reserve_gemini()
        current[0] = public_live_config(
            environ=values(SCOUT_PUBLIC_LIVE_UNTIL="2026-12-14T00:00:00Z"), now=NOW
        )
        with pytest.raises(PublicLiveDenied):
            meter.reserve_gemini()
    assert ledger.usage() == (0, 1)

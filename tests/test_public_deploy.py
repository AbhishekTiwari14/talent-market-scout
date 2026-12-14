"""Credential-free Community Cloud entrypoint regression tests."""

import socket
import sys
from contextlib import contextmanager
from pathlib import Path

import httpx
import pytest
from streamlit.testing.v1 import AppTest

from scout import app_session, demo
from scout.adzuna import Adzuna
from scout.analysis import AnalysisDependencies, AnalysisLimits
from scout.app_session import DEFAULT_POLICY, DEMO, LIVE, AnalysisSession, Phase
from scout.public_live import PublicLiveLedger, public_live_config
from scout.runner import IntakeRunner
from scout.search import SearchDependencies, SearchLimits
from scout.writer import OFFLINE_WRITER

APP = Path(__file__).resolve().parents[1] / "src" / "streamlit_app.py"
_CONNECT = socket.socket.connect
BANGALORE = (
    "https://github.com/AbhishekTiwari14/talent-market-scout/blob/main/samples/clear/brief.md"
)
MANCHESTER = (
    "https://github.com/AbhishekTiwari14/talent-market-scout/blob/main/samples/ambiguous/brief.md"
)


def public_app() -> AppTest:
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    assert not app.exception
    return app


@pytest.fixture(autouse=True)
def no_public_credentials(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    for key in ("ADZUNA_APP_ID", "ADZUNA_APP_KEY", "GOOGLE_API_KEY"):
        monkeypatch.setenv(key, "placeholder-only")
    monkeypatch.setattr(
        app_session,
        "dotenv_values",
        lambda *_args, **_kwargs: pytest.fail("Public execution read .env"),
    )
    if sys.platform == "win32":
        blocked = socket.socket.connect

        def connect(sock: socket.socket, address: object) -> None:
            if (
                sys._getframe(1).f_code is socket.socketpair.__code__
                and isinstance(address, tuple)
                and address[0] == "127.0.0.1"
            ):
                return _CONNECT(sock, address)
            blocked(sock, address)

        monkeypatch.setattr(socket.socket, "connect", connect)


def test_public_entrypoint_starts_without_credentials_and_hides_live_controls() -> None:
    app = public_app()
    text = " ".join([*(item.value for item in app.caption), *(item.value for item in app.info)])
    assert app.title[0].value == "Talent Market Scout"
    assert not app.radio
    assert all("Settings" not in str(item) for item in app.get("popover"))
    assert not app.number_input
    assert "Synthetic demo" in text
    assert "temporarily unavailable" in text
    assert "credential" not in text and ".env" not in text
    assert any("Real-world historical results" in item.value for item in app.caption)
    assert [item.label for item in app.link_button] == [
        "Bangalore historical brief",
        "Manchester historical brief",
    ]
    assert BANGALORE in str(app.link_button[0].proto)
    assert MANCHESTER in str(app.link_button[1].proto)


def test_public_execution_ignores_credentials_and_stale_live_mode(monkeypatch) -> None:
    def forbidden(*_args, **_kwargs):
        pytest.fail("Public execution attempted a live provider path")

    monkeypatch.setattr(app_session, "workflow_runner", forbidden)
    monkeypatch.setattr(app_session, "local_model", forbidden)
    session = AnalysisSession(public=True)
    session.mode = LIVE
    session.begin(demo.COMPENSATION, LIVE, DEFAULT_POLICY)
    assert session.mode == DEMO
    assert session.phase == Phase.COMPLETED
    assert session.brief is not None and session.brief.source.name == "Synthetic fixture"
    assert session.db.exists()


@pytest.mark.parametrize("example_request", demo.EXAMPLES)
def test_each_public_demo_journey_completes(example_request: str) -> None:
    session = AnalysisSession(public=True)
    session.begin(example_request, LIVE, DEFAULT_POLICY)
    if example_request == demo.CLARIFICATION:
        assert session.phase == Phase.WAITING
        thread = session.thread_id
        question = session.pending["question_id"]
        session.answer(question, "Software engineering, Austin")
        assert session.phase == Phase.COMPLETED
        assert session.thread_id == thread
    else:
        assert session.phase == Phase.COMPLETED
    assert session.brief is not None
    assert session.brief.source.name == "Synthetic fixture"


def test_public_invalid_request_is_explained_without_research() -> None:
    session = AnalysisSession(public=True)
    session.begin("Find every AI job in Europe", LIVE, DEFAULT_POLICY)
    assert session.phase == Phase.IDLE
    assert "three fixed synthetic journeys" in session.message
    assert "not researched" in session.message
    assert session.thread_id is None


def test_public_report_evidence_downloads_and_new_analysis() -> None:
    app = public_app()
    request = demo.COMPENSATION
    prefix = f"example-{demo.EXAMPLES.index(request)}-"
    next(item for item in app.button if (item.key or "").startswith(prefix)).click().run()
    app.chat_input[0].set_value(request).run()
    session = app.session_state["analysis"]
    assert not app.exception and session.phase == Phase.COMPLETED
    assert session.brief is not None
    assert session.brief.source.name == "Synthetic fixture"
    assert len(app.get("vega_lite_chart")) >= 2
    assert len(app.get("download_button")) == 2
    assert any(item.value == "Evidence explorer" for item in app.subheader)
    next(item for item in app.button if item.label == "New analysis").click().run()
    assert app.session_state["analysis"].phase == Phase.IDLE


def test_public_app_assets_are_packaged_and_resolved() -> None:
    root = APP.parent / "scout" / "ui"
    assert all(
        (root / name).is_file() for name in ("scout.css", "compass.svg", "orbit.svg", "waves.svg")
    )
    app = public_app()
    assert not app.exception


def test_explicit_host_configuration_exposes_mode_but_does_not_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SCOUT_PUBLIC_LIVE", "true")
    monkeypatch.setenv("SCOUT_PUBLIC_LIVE_UNTIL", "2027-01-01T00:00:00Z")
    monkeypatch.setenv("SCOUT_PUBLIC_ADZUNA_BUDGET", "6")
    monkeypatch.setenv("SCOUT_PUBLIC_GEMINI_BUDGET", "60")
    app = public_app()
    assert len(app.radio) == 1
    assert app.radio[0].options == ["Demo", "Live"]
    assert app.radio[0].value == LIVE
    assert any("external AI and job-search providers" in item.value for item in app.caption)
    assert not app.exception and not app.number_input
    session = app.session_state["analysis"]
    assert session.phase == Phase.IDLE
    assert session.thread_id is None


def test_public_live_resume_requires_the_original_session_ledger_owner(tmp_path: Path) -> None:
    from scout.public_live import PublicLiveDenied, PublicLiveLedger

    ledger = PublicLiveLedger(tmp_path / "budget.sqlite3")
    ledger.acquire("visitor-a", "thread-a", new_run=True)
    ledger.release("thread-a")
    with pytest.raises(PublicLiveDenied):
        ledger.acquire("visitor-b", "thread-a", new_run=False)
    with pytest.raises(PublicLiveDenied):
        ledger.acquire("visitor-a", "invented-thread", new_run=False)


@pytest.mark.parametrize("clarify", [False, True])
def test_mocked_hosted_live_uses_the_compiled_graph_and_one_run_budget(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, clarify: bool
) -> None:
    config_values = {
        "SCOUT_PUBLIC_LIVE": "true",
        "SCOUT_PUBLIC_LIVE_UNTIL": "2027-01-01T00:00:00Z",
        "SCOUT_PUBLIC_ADZUNA_BUDGET": "6",
        "SCOUT_PUBLIC_GEMINI_BUDGET": "60",
        "ADZUNA_APP_ID": "mock-adzuna-id",
        "ADZUNA_APP_KEY": "mock-adzuna-key",
        "GOOGLE_API_KEY": "mock-google-key",
    }
    config = public_live_config(environ=config_values)
    assert config is not None
    ledger = PublicLiveLedger(tmp_path / "shared.sqlite3")
    calls = {"gemini": 0, "adzuna": 0}
    request = "Engineer, Texas" if clarify else "Hire an analyst in Bangalore with SQL skills"
    fixture_request = demo.CLARIFICATION if clarify else demo.COMPENSATION

    def configured_intake(_model, _key, *, before_call):
        def run(prompt: str) -> object:
            before_call()
            calls["gemini"] += 1
            return demo._intake(fixture_request, prompt)

        return run

    @contextmanager
    def workflow(model, saver, policy, *, settings, meter):
        assert settings is config.settings
        assert policy["http_budget"] == policy["page_budget"] == 1
        assert policy["analysis_budget"] == 10 and policy["writer_budget"] == 1

        def handle(_call: httpx.Request) -> httpx.Response:
            calls["adzuna"] += 1
            rows = demo._postings(fixture_request, "Austin" if clarify else "Bangalore")
            return httpx.Response(200, json={"count": len(rows), "results": rows})

        def select(tool, prompt):
            meter.reserve_gemini()
            calls["gemini"] += 1
            return demo._select(tool, prompt)

        def extract(prompt):
            meter.analysis_dispatch()
            calls["gemini"] += 1
            return demo._extract(prompt)

        with httpx.Client(transport=httpx.MockTransport(handle), trust_env=False) as client:
            deps = SearchDependencies(
                Adzuna(client, "mock-id", "mock-key", meter.reserve_adzuna),
                select,
                AnalysisDependencies(extract, AnalysisLimits(concurrency=1)),
                SearchLimits(pages_per_round=1, pages_total=1, http_attempts=1, retries=0),
                provenance="adzuna",
            )
            yield IntakeRunner(model, saver, deps, OFFLINE_WRITER)

    monkeypatch.setattr(app_session, "configured_intake", configured_intake)
    monkeypatch.setattr(app_session, "workflow_runner", workflow)
    session = AnalysisSession(public=True)
    session.begin(
        request,
        LIVE,
        DEFAULT_POLICY,
        hosted_config=config,
        ledger=ledger,
        load_hosted_config=lambda: config,
    )
    if clarify:
        assert session.phase == Phase.WAITING and session.thread_id
        thread_id = session.thread_id
        session.answer(
            session.pending["question_id"],
            "Software engineering, Austin",
            hosted_config=config,
            ledger=ledger,
            load_hosted_config=lambda: config,
        )
        assert session.thread_id == thread_id
    assert session.phase in {Phase.COMPLETED, Phase.PARTIAL}
    assert session.brief is not None
    assert session.brief.source.name == "The Adzuna API"
    assert calls["adzuna"] == 1
    assert 1 <= calls["gemini"] <= 10
    assert ledger.usage() == (1, calls["gemini"])
    assert b"mock-google-key" not in session.db.read_bytes()


def test_concurrent_public_sessions_have_isolated_temporary_checkpoints() -> None:
    first, second = AnalysisSession(public=True), AnalysisSession(public=True)
    assert first.db != second.db
    assert first.db.parent != second.db.parent
    first.begin(demo.CLARIFICATION, DEMO, DEFAULT_POLICY)
    second.begin(demo.CLARIFICATION, DEMO, DEFAULT_POLICY)
    assert first.thread_id != second.thread_id
    assert first.db.exists() and second.db.exists()
    assert first.pending is not None and second.pending is not None
    assert first.pending["question_id"] != second.pending["question_id"]


def test_hosted_live_denied_begin_keeps_idle_and_busy_resume_preserves_pending(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from datetime import UTC, datetime, timedelta

    now = [datetime(2026, 12, 14, tzinfo=UTC)]
    config_values = {
        "SCOUT_PUBLIC_LIVE": "true",
        "SCOUT_PUBLIC_LIVE_UNTIL": "2027-01-01T00:00:00Z",
        "SCOUT_PUBLIC_ADZUNA_BUDGET": "6",
        "SCOUT_PUBLIC_GEMINI_BUDGET": "60",
        "ADZUNA_APP_ID": "mock-adzuna-id",
        "ADZUNA_APP_KEY": "mock-adzuna-key",
        "GOOGLE_API_KEY": "mock-google-key",
    }
    config = public_live_config(environ=config_values, now=now[0])
    assert config is not None
    ledger = PublicLiveLedger(tmp_path / "shared.sqlite3", now=lambda: now[0])

    def configured_intake(_model, _key, *, before_call):
        def run(prompt: str) -> object:
            before_call()
            return demo._intake(demo.CLARIFICATION, prompt)

        return run

    @contextmanager
    def workflow(model, saver, policy, *, settings, meter):
        def handle(_call: httpx.Request) -> httpx.Response:
            rows = demo._postings(demo.CLARIFICATION, "Austin")
            return httpx.Response(200, json={"count": len(rows), "results": rows})

        def select(tool, prompt):
            meter.reserve_gemini()
            return demo._select(tool, prompt)

        def extract(prompt):
            meter.analysis_dispatch()
            return demo._extract(prompt)

        with httpx.Client(transport=httpx.MockTransport(handle), trust_env=False) as client:
            deps = SearchDependencies(
                Adzuna(client, "mock-id", "mock-key", meter.reserve_adzuna),
                select,
                AnalysisDependencies(extract, AnalysisLimits(concurrency=1)),
                SearchLimits(pages_per_round=1, pages_total=1, http_attempts=1, retries=0),
                provenance="adzuna",
            )
            yield IntakeRunner(model, saver, deps, OFFLINE_WRITER)

    monkeypatch.setattr(app_session, "configured_intake", configured_intake)
    monkeypatch.setattr(app_session, "workflow_runner", workflow)

    # Active visitor holds the single execution slot -> second visitor begin is denied cleanly.
    started_calls = 0
    ledger.acquire("other-visitor", "other-run", new_run=True)
    session = AnalysisSession(public=True)
    session.begin(
        "Engineer, Texas",
        LIVE,
        DEFAULT_POLICY,
        hosted_config=config,
        ledger=ledger,
        load_hosted_config=lambda: config,
        on_start=lambda: (_ for _ in ()).throw(AssertionError("Denied run must not start UI")),
    )
    assert started_calls == 0
    assert session.phase == Phase.IDLE
    assert session.thread_id is None
    assert "Another Live request is running" in session.message
    ledger.release("other-run")

    # Advance past 2s shared throttle and start clarification.
    now[0] += timedelta(seconds=3)
    session.begin(
        "Engineer, Texas",
        LIVE,
        DEFAULT_POLICY,
        hosted_config=config,
        ledger=ledger,
        load_hosted_config=lambda: config,
    )
    assert session.phase == Phase.WAITING and session.pending is not None
    qid = session.pending["question_id"]

    # Another visitor cannot steal the thread, and busy lock preserves pending clarification.
    intruder = AnalysisSession(public=True)
    intruder.thread_id = session.thread_id
    intruder.db = session.db
    intruder.phase = Phase.WAITING
    intruder.mode = LIVE
    intruder.pending = session.pending
    intruder.answer(
        qid,
        "Software engineering, Austin",
        hosted_config=config,
        ledger=ledger,
        load_hosted_config=lambda: config,
    )
    assert intruder.phase == Phase.WAITING
    assert "unavailable" in intruder.message

    now[0] += timedelta(seconds=3)
    ledger.acquire("third-visitor", "other-run-2", new_run=True)
    session.answer(
        qid,
        "Software engineering, Austin",
        hosted_config=config,
        ledger=ledger,
        load_hosted_config=lambda: config,
    )
    assert session.phase == Phase.WAITING and session.pending is not None
    assert "Another Live request is running" in session.message
    ledger.release("other-run-2")

    # Original owner resumes within the 60s new-run cooldown without hitting cooldown.
    session.answer(
        qid,
        "Software engineering, Austin",
        hosted_config=config,
        ledger=ledger,
        load_hosted_config=lambda: config,
    )
    assert session.phase == Phase.COMPLETED
    assert session.brief is not None
    assert session.brief.source.name == "The Adzuna API"


def test_hosted_live_provider_failure_sanitizes_output_and_releases_ledger_lock(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from datetime import UTC, datetime, timedelta

    now = [datetime(2026, 12, 14, tzinfo=UTC)]
    config_values = {
        "SCOUT_PUBLIC_LIVE": "true",
        "SCOUT_PUBLIC_LIVE_UNTIL": "2027-01-01T00:00:00Z",
        "SCOUT_PUBLIC_ADZUNA_BUDGET": "6",
        "SCOUT_PUBLIC_GEMINI_BUDGET": "60",
        "ADZUNA_APP_ID": "mock-adzuna-id",
        "ADZUNA_APP_KEY": "mock-adzuna-key",
        "GOOGLE_API_KEY": "mock-google-key",
    }
    config = public_live_config(environ=config_values, now=now[0])
    assert config is not None
    ledger = PublicLiveLedger(tmp_path / "shared.sqlite3", now=lambda: now[0])

    def configured_intake(_model, _key, *, before_call):
        def run(prompt: str) -> object:
            before_call()
            return demo._intake(demo.COMPENSATION, prompt)

        return run

    @contextmanager
    def failing_workflow(model, saver, policy, *, settings, meter):
        def handle(_call: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("https://provider.example/?app_key=mock-adzuna-key")

        def select(tool, prompt):
            meter.reserve_gemini()
            return demo._select(tool, prompt)

        with httpx.Client(transport=httpx.MockTransport(handle), trust_env=False) as client:
            deps = SearchDependencies(
                Adzuna(client, "mock-id", "mock-key", meter.reserve_adzuna),
                select,
                AnalysisDependencies(lambda prompt: demo._extract(prompt), AnalysisLimits(1)),
                SearchLimits(pages_per_round=1, pages_total=1, http_attempts=1, retries=0),
                provenance="adzuna",
            )
            yield IntakeRunner(model, saver, deps, OFFLINE_WRITER)

    monkeypatch.setattr(app_session, "configured_intake", configured_intake)
    monkeypatch.setattr(app_session, "workflow_runner", failing_workflow)

    first = AnalysisSession(public=True)
    first.begin(
        "Data Analyst, Bangalore",
        LIVE,
        DEFAULT_POLICY,
        hosted_config=config,
        ledger=ledger,
        load_hosted_config=lambda: config,
    )
    assert first.phase == Phase.FAILED
    assert "mock-adzuna-key" not in first.message
    assert "provider.example" not in first.message
    assert b"mock-google-key" not in first.db.read_bytes()
    assert b"mock-adzuna-key" not in first.db.read_bytes()

    # Execution lock must be released so a second session can proceed after the short throttle.
    now[0] += timedelta(seconds=3)
    ledger.acquire("visitor-b", "run-b", new_run=True)
    ledger.release("run-b")


def test_public_entrypoint_hides_live_mode_when_shared_budget_is_exhausted(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from scout import app as scout_app

    ledger_path = tmp_path / "shared-budget.sqlite3"
    config_values = {
        "SCOUT_PUBLIC_LIVE": "true",
        "SCOUT_PUBLIC_LIVE_UNTIL": "2027-01-01T00:00:00Z",
        "SCOUT_PUBLIC_ADZUNA_BUDGET": "1",
        "SCOUT_PUBLIC_GEMINI_BUDGET": "60",
        "ADZUNA_APP_ID": "mock-adzuna-id",
        "ADZUNA_APP_KEY": "mock-adzuna-key",
        "GOOGLE_API_KEY": "mock-google-key",
    }
    for key, value in config_values.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(scout_app, "PublicLiveLedger", lambda: PublicLiveLedger(ledger_path))
    config = public_live_config(environ=config_values)
    assert config is not None
    ledger = PublicLiveLedger(ledger_path)
    with ledger.execution("visitor-a", "run-a", new_run=True):
        ledger.reserve("adzuna", "run-a", config)
    assert ledger.remaining(config) == (0, 60)

    app = public_app()
    assert not app.radio
    assert "temporarily unavailable" in " ".join(item.value for item in app.caption)
    assert app.session_state["analysis"].mode == DEMO

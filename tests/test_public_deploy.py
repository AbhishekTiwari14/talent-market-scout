"""Credential-free Community Cloud entrypoint regression tests."""

import socket
import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from scout import app_session, demo
from scout.app_session import DEFAULT_POLICY, DEMO, LIVE, AnalysisSession, Phase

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
    assert "Live" not in text and "credential" not in text and ".env" not in text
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

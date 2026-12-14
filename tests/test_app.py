"""Offline Streamlit and session integration tests."""

import socket
import sys
from contextlib import contextmanager
from pathlib import Path

import httpx
import pytest
from streamlit.testing.v1 import AppTest
from test_brief import facts
from test_metrics import record, sample

from scout import app_session, demo
from scout.analysis import ModelReply
from scout.analysis_cli import read_checkpoint
from scout.app_session import DEFAULT_POLICY, DEMO, LIVE, AnalysisSession, Phase
from scout.brief import MarketBrief
from scout.brief_export import brief_documents, export_brief
from scout.runner import replay_brief

APP = Path(__file__).resolve().parents[1] / "src" / "scout" / "app.py"
_CONNECT = socket.socket.connect


def button(app, label):
    return next(item for item in app.button if item.label == label)


def new_app():
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    assert not app.exception
    return app


def choose(app, request):
    prefix = f"example-{demo.EXAMPLES.index(request)}-"
    next(item for item in app.button if (item.key or "").startswith(prefix)).click().run()
    assert app.chat_input[0].value == request


def generate(app, request):
    choose(app, request)
    app.chat_input[0].set_value(request).run()
    assert not app.exception
    return app.session_state["analysis"]


@pytest.fixture(autouse=True)
def isolate_ui(tmp_path, monkeypatch, forbid_network):
    monkeypatch.setattr(app_session, "CHECKPOINT_ROOT", tmp_path / "ui")
    monkeypatch.setattr(app_session, "dotenv_values", lambda *args, **kwargs: {})
    for name in ("ADZUNA_APP_ID", "ADZUNA_APP_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    if sys.platform == "win32":
        # AppTest's Windows asyncio loop uses a loopback socketpair for its wakeup pipe.
        # Preserve the suite's outbound network guard for every other connect.
        blocked = socket.socket.connect

        def connect(sock, address):
            if sys._getframe(1).f_code is socket.socketpair.__code__ and address[0] == "127.0.0.1":
                return _CONNECT(sock, address)
            return blocked(sock, address)

        monkeypatch.setattr(socket.socket, "connect", connect)


def deny(*args, **kwargs):
    pytest.fail("An interaction unexpectedly opened execution dependencies")


def test_landing_empty_examples_and_live_gate(monkeypatch):
    monkeypatch.setattr(app_session, "demo_runner", deny)
    monkeypatch.setattr(app_session, "workflow_runner", deny)
    app = new_app()
    assert app.title[0].value == "Talent Market Scout"
    assert "GOOGLE_API_KEY" in " ".join(item.value for item in app.caption)
    assert "Synthetic" in app.info[0].value
    app.chat_input[0].set_value("  ").run()
    assert "Enter a hiring request" in app.warning[0].value
    for example in demo.EXAMPLES:
        choose(app, example)
    session = app.session_state["analysis"]
    assert session.phase == Phase.IDLE and session.thread_id is None and not session.db.exists()
    app.radio[0].set_value(LIVE).run()
    choose(app, demo.COMPENSATION)
    app.chat_input[0].set_value(demo.COMPENSATION).run()
    assert "Set the Adzuna and Gemini credentials" in app.warning[0].value
    assert session.phase == Phase.IDLE and not session.db.exists()


def test_complete_dashboard_evidence_download_parity_and_rerun(tmp_path, monkeypatch):
    app = new_app()
    session = generate(app, demo.COMPENSATION)
    assert session.phase == Phase.COMPLETED and session.pending is None
    assert session.details.attempts == 1
    assert "prepare_questions" not in session.details.trace
    brief = session.brief
    assert brief.source.name == "Synthetic fixture"
    assert brief.recommendations.salary.band is not None
    assert "Synthetic" in app.info[0].value
    assert app.metric[0].value == "32"
    assert len(app.get("vega_lite_chart")) >= 2
    assert len(app.get("download_button")) == 2
    assert any("Annual median" in item.value for item in app.text)
    assert any("Comparable pay" in item.value for item in app.markdown)
    assert not any("Contextual comparable pay" in item.value for item in app.markdown)

    json_text, markdown = brief_documents(brief, research_mode="Synthetic demonstration")
    assert MarketBrief.model_validate_json(json_text) == brief
    disk = export_brief(brief, tmp_path / "export", session.thread_id)
    assert (disk / "brief.json").read_bytes() == json_text.encode()
    assert "Research mode · Synthetic demonstration" in markdown
    assert (disk / "brief.md").exists()
    assert "No clarification was needed" in markdown
    assert "Planning assumption" in markdown

    monkeypatch.setattr(app_session, "demo_runner", deny)
    skill = next(fact for fact in brief.insights if fact.label == "PostgreSQL")
    assert skill.support_n == 16 and skill.denominator_n == 32
    assert len(set(brief.evidence_index[skill.support_key])) == 16
    assert len(set(brief.evidence_index[skill.eligible_key])) == 32
    app.selectbox[0].set_value(skill.id).run()
    assert any("16 supporting · 32 eligible" in item.value for item in app.text)
    assert sum("PostgreSQL required" in item.value for item in app.text) == 5
    app.selectbox[0].set_value("disclosure").run()
    assert any("Numerator membership** · 16" in item.value for item in app.markdown)
    assert any("Eligible membership** · 32" in item.value for item in app.markdown)
    app.run().run()
    session.begin(demo.COMPENSATION, DEMO, DEFAULT_POLICY)
    assert session.details.attempts == 1 and not app.exception


def test_partial_analysis_warning_is_visible_near_market_snapshot(monkeypatch):
    app = new_app()
    session = generate(app, demo.COMPENSATION)
    assert session.brief is not None
    from scout import app_results

    original_documents = app_results.brief_documents
    canonical_documents = original_documents(session.brief)
    monkeypatch.setattr(
        app_results,
        "brief_documents",
        lambda _brief, **_kwargs: canonical_documents,
    )
    counts = session.brief.run_notes.counts.model_copy(update={"failed": 1, "unique": 33})
    notes = session.brief.run_notes.model_copy(update={"counts": counts})
    session.brief = session.brief.model_copy(update={"run_notes": notes})
    app.session_state["analysis"] = session
    app.run()
    assert not app.exception
    assert any(
        "Gemini could not assess 1 of 33 unique postings" in warning.value
        for warning in app.warning
    )


def test_pause_resume_reset_and_sessions(monkeypatch):
    left, right = new_app(), new_app()
    a = generate(left, demo.CLARIFICATION)
    b = generate(right, demo.CLARIFICATION)
    assert a.phase == b.phase == Phase.WAITING
    assert a.db != b.db and a.thread_id != b.thread_id
    original_thread = a.thread_id
    question = a.pending["question_id"]
    assert a.details.trace == ("intake", "prepare_questions")
    assert a.details.attempts == 0
    assert any("Which engineering discipline" in item.value for item in left.text)
    assert not any(question in item.value for item in left.text)
    a.answer(b.pending["question_id"], "Software, Austin")
    assert a.pending["question_id"] == question and a.details.attempts == 0
    left.chat_input[0].set_value("   ").run()
    assert "Enter an answer" in left.warning[0].value
    left.chat_input[0].set_value("Software engineering, statewide").run()
    assert a.phase == Phase.COMPLETED and a.thread_id == original_thread
    assert a.details.trace.count("await_answer") == 1
    assert a.brief.geographic_scope == "region"
    assert a.brief.recommendations.salary.band is None
    assert a.brief.run_notes.salary_exclusions
    assert facts(a.brief)["disclosure"].numerator_n == 1
    saved = read_checkpoint(a.db, original_thread)
    body = brief_documents(a.brief)[1]
    for line in (
        "Original request",
        "Which engineering discipline do you mean?",
        "All of Texas or a particular city?",
        "Software engineering, statewide",
        "Analysed 8 ads",
    ):
        assert line in body
    with monkeypatch.context() as patch:
        patch.setattr(app_session, "demo_runner", deny)
        a.answer(question, "different")
        assert read_checkpoint(a.db, original_thread) == saved
    right.run()
    assert b.phase == Phase.WAITING and b.details.attempts == 0
    button(left, "New analysis").click().run()
    assert not left.chat_input[0].value
    fresh = generate(left, demo.SPARSE)
    assert fresh.db == a.db and fresh.thread_id != original_thread
    assert fresh.brief.run_notes.counts.relevant == 4
    assert read_checkpoint(fresh.db, original_thread) == saved
    assert any("Limited evidence" in item.value for item in left.text)
    assert any("No starting salary band" in item.value for item in left.text)


def test_unresolved_keeps_actual_follow_up_and_rejects_old_answer():
    session = AnalysisSession()
    session.begin(demo.CLARIFICATION, DEMO, DEFAULT_POLICY)
    old = session.pending["question_id"]
    session.answer(old, "Software engineering")
    assert session.phase == Phase.WAITING and session.details.attempts == 0
    current = session.pending["question_id"]
    assert current != old
    assert session.pending["questions"] == ["All of Texas or a particular city?"]
    session.answer(old, "Austin")
    assert session.pending["question_id"] == current
    session.answer(current, "Anywhere")
    assert session.phase == Phase.UNRESOLVED
    assert session.details.attempts == 0 and "All of Texas" in session.message


def test_live_policy_checkpoint_is_reused_with_injected_providers(monkeypatch):
    for name in ("ADZUNA_APP_ID", "ADZUNA_APP_KEY", "GOOGLE_API_KEY"):
        monkeypatch.setenv(name, "offline-placeholder")
    policies = []

    @contextmanager
    def run_with_demo(model, saver, policy):
        policies.append(policy)
        with demo.demo_runner(saver, demo.CLARIFICATION) as runner:
            yield runner

    monkeypatch.setattr(app_session, "workflow_runner", run_with_demo)
    app = new_app()
    app.radio[0].set_value(LIVE).run()
    choose(app, demo.CLARIFICATION)
    next(item for item in app.number_input if item.label == "Adzuna HTTP attempt limit").set_value(
        2
    )
    next(item for item in app.number_input if item.label == "Writer call limit").set_value(0)
    assert not policies
    app.chat_input[0].set_value(demo.CLARIFICATION).run()
    assert app.session_state["analysis"].phase == Phase.WAITING
    app.chat_input[0].set_value("Software, Austin").run()
    assert app.session_state["analysis"].phase == Phase.COMPLETED
    assert policies == [{**DEFAULT_POLICY, "http_budget": 2, "writer_budget": 0}] * 2


def test_live_session_rejects_an_out_of_range_attempt_limit(monkeypatch):
    monkeypatch.setattr(app_session, "live_ready", lambda: True)
    monkeypatch.setattr(app_session, "workflow_runner", deny)
    session = AnalysisSession()
    session.begin(demo.COMPENSATION, LIVE, {**DEFAULT_POLICY, "http_budget": 4})
    assert session.phase == Phase.IDLE and not session.db.exists()
    assert "Settings" in session.message


@pytest.mark.parametrize("scenario", ["empty", "partial", "provider_down", "extraction_down"])
def test_dashboard_states_for_empty_and_failures(scenario, monkeypatch):
    postings = demo._postings
    calls = 0

    def replace(request, location):
        nonlocal calls
        calls += 1
        if scenario == "provider_down" or (scenario == "partial" and calls == 2):
            raise httpx.ConnectError(
                "Sensitive provider error https://example.test/?secret=private"
            )
        if scenario == "empty":
            return []
        return postings(request, location)[:2]

    monkeypatch.setattr(demo, "_postings", replace)
    if scenario == "extraction_down":
        monkeypatch.setattr(demo, "_extract", lambda _: ModelReply(None))
    app = new_app()
    session = generate(app, demo.COMPENSATION)
    if scenario.endswith("down"):
        assert session.phase == Phase.FAILED and not session.brief and not app.metric
        assert "Brief unavailable" in [item.value for item in app.header]
        assert "private" not in " ".join(item.value for item in app.text)
    else:
        assert session.phase == (Phase.PARTIAL if scenario == "partial" else Phase.COMPLETED)
        expected = 2 if scenario == "partial" else 0
        assert session.brief.run_notes.counts.relevant == expected
        assert app.metric[0].value == str(expected)
        assert "Limited evidence" in " ".join(item.value for item in app.text)


def test_large_dashboard_is_bounded_and_handles_untrusted_text():
    bad_employer = '[click](javascript:alert(1)) <script>alert("x")</script>'
    state = sample([record(i, employer=bad_employer) for i in range(201)])
    brief = replay_brief(state)[0]
    app = new_app()
    app.session_state["analysis"] = AnalysisSession(phase=Phase.COMPLETED, brief=brief)
    app.run()
    assert not app.exception and app.metric[0].value == "201"
    assert any("first 8 IDs" in item.value for item in app.caption)
    assert any("Exported membership" in item.value for item in app.caption)
    assert any(
        r"\[click\]" in item.value and "&lt;script&gt;" in item.value for item in app.caption
    )
    assert all(not item.proto.allow_html for item in app.markdown)


def test_markdown_historical_unknown_and_failed_analysis_counts(monkeypatch):
    extract = demo._extract

    def partial(prompt):
        reply = extract(prompt)
        reply.payload["rows"] = reply.payload["rows"][:-1]
        return reply

    monkeypatch.setattr(demo, "_extract", partial)
    session = AnalysisSession()
    session.begin(demo.COMPENSATION, DEMO, DEFAULT_POLICY)
    notes = session.brief.run_notes
    assert 0 < notes.counts.analysed < notes.counts.unique
    body = brief_documents(session.brief)[1]
    assert f"Analysed {notes.counts.analysed} ads from {notes.counts.unique} unique ads" in body
    legacy = replay_brief(sample([]))[0]
    assert "Historical clarification details are unavailable" in brief_documents(legacy)[1]


def test_history_is_private_and_reopens_without_execution(monkeypatch):
    app = new_app()
    session = generate(app, demo.COMPENSATION)
    button(app, "New analysis").click().run()
    assert [item.thread_id for item in app.session_state["recent"]] == [session.thread_id]
    assert not new_app().session_state["recent"]
    monkeypatch.setattr(app_session, "demo_runner", deny)
    monkeypatch.setattr(app_session, "workflow_runner", deny)
    app.button(key=f"open-{session.form_id}").click().run()
    assert app.session_state["analysis"].thread_id == session.thread_id
    assert app.metric[0].value == "32"
    assert len(app.session_state["recent"]) == 1


def test_chat_shows_previous_turn_and_current_question():
    app = new_app()
    session = generate(app, demo.CLARIFICATION)
    app.chat_input[0].set_value("Software engineering").run()
    assert session.phase == Phase.WAITING
    assert session.dialogue[0]["answer"] == "Software engineering"
    assert any(item.value == "Software engineering" for item in app.text)
    assert any("Which engineering discipline" in item.value for item in app.text)
    assert session.pending["questions"] == ["All of Texas or a particular city?"]
    button(app, "Software engineering, Austin").click().run()
    assert app.chat_input[0].value == "Software engineering, Austin"
    assert session.phase == Phase.WAITING
    app.chat_input[0].set_value("Austin").run()
    assert session.phase == Phase.COMPLETED
    assert [record["answer"] for record in session.dialogue] == ["Software engineering", "Austin"]


def test_evidence_examples_reflect_the_selected_measure():
    app = new_app()
    session = generate(app, demo.COMPENSATION)
    facts = {fact.id: fact for fact in session.brief.insights}
    disclosure = facts["disclosure"]
    unverified = disclosure.model_copy(update={"label": "Unverified label"})
    assert session.evidence_quotes(unverified) == {}
    disclosed_ids = session.brief.evidence_index[disclosure.numerator_key]
    assert set(session.evidence_quotes(disclosure)) == set(disclosed_ids[:5])
    app.selectbox[0].set_value("disclosure").run()
    assert sum("INR " in item.value and "per year" in item.value for item in app.text) >= 5
    app.selectbox[0].set_value("recency").run()
    assert sum("2026-01-" in item.value and "+00:00" in item.value for item in app.text) == 5


def test_processing_phase_renders_accessible_conversational_research_card():
    app = new_app()
    app.session_state["analysis"] = AnalysisSession(
        phase=Phase.PROCESSING,
        mode=DEMO,
        request=demo.COMPENSATION,
    )
    app.run()
    assert not app.exception
    assert any(item.value == "Researching your hiring request" for item in app.subheader)
    assert any(demo.COMPENSATION in item.value for item in app.text)
    assert any(
        'role="status"' in item.value and 'aria-live="polite"' in item.value for item in app.html
    )
    assert not app.get("orbit")
    assert not any("Who are you hiring for?" in item.value for item in app.header)


def test_app_streams_real_progress_on_start_and_clarification_resume(monkeypatch):
    captured: list[tuple[str, str]] = []
    original_begin = AnalysisSession.begin
    original_answer = AnalysisSession.answer

    def spy_begin(self, request, mode, policy, **kwargs):
        on_start = kwargs.get("on_start")
        on_progress = kwargs.get("on_progress")
        assert on_start is not None and on_progress is not None

        def wrapped_start():
            on_start()

        def wrapped_progress(event):
            captured.append((event.node, event.phase))
            on_progress(event)

        kwargs["on_start"] = wrapped_start
        kwargs["on_progress"] = wrapped_progress
        return original_begin(self, request, mode, policy, **kwargs)

    def spy_answer(self, question_id, answer, **kwargs):
        on_start = kwargs.get("on_start")
        on_progress = kwargs.get("on_progress")
        assert on_start is not None and on_progress is not None

        def wrapped_start():
            on_start()

        def wrapped_progress(event):
            captured.append((f"resume:{event.node}", event.phase))
            on_progress(event)

        kwargs["on_start"] = wrapped_start
        kwargs["on_progress"] = wrapped_progress
        return original_answer(self, question_id, answer, **kwargs)

    monkeypatch.setattr(AnalysisSession, "begin", spy_begin)
    monkeypatch.setattr(AnalysisSession, "answer", spy_answer)

    app = new_app()
    session = generate(app, demo.CLARIFICATION)
    assert session.phase == Phase.WAITING
    assert ("intake", "start") in captured
    assert ("await_answer", "finish") in captured
    assert session.details.attempts == 0

    app.chat_input[0].set_value("Software engineering, Austin").run()
    assert session.phase == Phase.COMPLETED
    assert ("resume:merge_answer", "start") in captured
    assert ("resume:fetch_page", "start") in captured
    assert ("resume:validate_brief", "finish") in captured
    assert not any(item.value == "Researching your hiring request" for item in app.subheader)
    assert len(app.get("download_button")) == 2

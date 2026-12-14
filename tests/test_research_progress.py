"""Offline tests for execution-driven graph progress and conversational status state."""

from __future__ import annotations

import json
import time
from pathlib import Path
from threading import Barrier
from uuid import uuid4

import httpx
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver

from scout import demo
from scout.adzuna import Adzuna
from scout.analysis import AnalysisDependencies, AnalysisLimits, ModelReply
from scout.app_progress import ResearchProgressState
from scout.app_session import DEFAULT_POLICY, DEMO, AnalysisSession, Phase
from scout.runner import IntakeRunner, ProgressEvent
from scout.search import SearchDependencies, SearchLimits
from scout.writer import OFFLINE_WRITER


def _policy(concurrency: int = 1) -> dict[str, int]:
    return {
        "http_budget": 3,
        "pages_per_round": 1,
        "page_budget": 3,
        "retries": 0,
        "analysis_concurrency": concurrency,
        "analysis_budget": 24,
        "writer_budget": 2,
    }


def test_stream_observer_matches_invoke_checkpoint_and_prevents_observer_retries(
    tmp_path: Path,
) -> None:
    db_invoke = tmp_path / "invoke.sqlite"
    db_stream = tmp_path / "stream.sqlite"
    events: list[ProgressEvent] = []
    calls = {"intake": 0, "select": 0, "adzuna": 0, "extract": 0}

    def run_once(db: Path, *, observe: bool) -> tuple[str, dict[str, object]]:
        def intake(prompt: str) -> object:
            calls["intake"] += 1
            return demo._intake(demo.COMPENSATION, prompt)

        def select(tool, prompt):
            calls["select"] += 1
            return demo._select(tool, prompt)

        def extract(prompt):
            calls["extract"] += 1
            return demo._extract(prompt)

        def handle(request: httpx.Request) -> httpx.Response:
            calls["adzuna"] += 1
            rows = demo._postings(demo.COMPENSATION, "Bangalore")
            return httpx.Response(200, json={"count": len(rows), "results": rows})

        def broken_observer(event: ProgressEvent) -> None:
            events.append(event)
            raise RuntimeError("UI slot failure must not restart graph")

        with (
            SqliteSaver.from_conn_string(str(db)) as saver,
            httpx.Client(transport=httpx.MockTransport(handle), trust_env=False) as client,
        ):
            deps = SearchDependencies(
                Adzuna(client, "id", "key", lambda: None),
                select,
                AnalysisDependencies(extract, AnalysisLimits(concurrency=1)),
                SearchLimits(http_attempts=3, retries=0, pages_total=3),
                provenance="synthetic",
            )
            runner = IntakeRunner(intake, saver, deps, OFFLINE_WRITER, clock=lambda: demo.DEMO_DATE)
            tid = str(uuid4())
            runner.start(
                demo.COMPENSATION,
                workflow=_policy(),  # type: ignore[arg-type]
                thread_id=tid,
                on_progress=broken_observer if observe else None,
            )
            return tid, dict(runner.inspect(tid).values)

    _, state_invoke = run_once(db_invoke, observe=False)
    baseline_calls = dict(calls)
    calls.update({"intake": 0, "select": 0, "adzuna": 0, "extract": 0})
    _, state_stream = run_once(db_stream, observe=True)

    assert calls == baseline_calls
    assert state_stream["brief"] == state_invoke["brief"]
    assert state_stream["trace"] == state_invoke["trace"]
    assert state_stream["postings"] == state_invoke["postings"]
    assert state_stream["analysis_rows"] == state_invoke["analysis_rows"]
    assert state_stream["metrics"] == state_invoke["metrics"]
    assert state_stream["status"] == state_invoke["status"]
    starts = [(e.node, e.phase) for e in events if e.phase == "start"]
    assert ("intake", "start") in starts
    assert ("fetch_page", "start") in starts
    assert ("analyse_batch", "start") in starts
    assert ("validate_brief", "start") in starts
    batch_finishes = [e for e in events if e.node == "analyse_batch" and e.phase == "finish"]
    assert len(batch_finishes) == 2
    assert batch_finishes[-1].completed_batches == 2
    assert batch_finishes[-1].batch_total == 2


def test_clarification_interrupt_and_resume_stream_matches_invoke(tmp_path: Path) -> None:
    events: list[ProgressEvent] = []
    with (
        SqliteSaver.from_conn_string(str(tmp_path / "clarify.sqlite")) as saver,
        demo.demo_runner(saver, demo.CLARIFICATION) as runner,
    ):
        tid = runner.start(
            demo.CLARIFICATION,
            workflow=DEFAULT_POLICY,
            on_progress=events.append,
        )
        snap = runner.inspect(tid)
        assert snap.next == ("await_answer",)
        assert events[-1].interrupted is True
        assert events[-1].node == "await_answer"
        qid = snap.values["pending"]["question_id"]
        resume_events: list[ProgressEvent] = []
        runner.resume(tid, qid, "Software engineering, Austin", on_progress=resume_events.append)
        final = runner.inspect(tid).values
        assert final.get("brief")
        assert any(e.node == "merge_answer" and e.phase == "start" for e in resume_events)
        assert any(e.node == "validate_brief" and e.phase == "finish" for e in resume_events)


def test_parallel_batches_and_repeated_search_rounds_produce_truthful_progress() -> None:
    rows_round1 = [
        {
            "id": f"r1-{i:03}",
            "title": "Engineer",
            "description": "Python required.",
            "company": {"display_name": "Org A"},
            "location": {"display_name": "Austin", "area": ["US", "Texas", "Austin"]},
            "created": "2026-01-10T12:00:00+00:00",
        }
        for i in range(25)
    ]
    rows_round2 = [
        {
            "id": f"r2-{i:03}",
            "title": "Software Engineer",
            "description": "Python required.",
            "company": {"display_name": "Org B"},
            "location": {"display_name": "Austin", "area": ["US", "Texas", "Austin"]},
            "created": "2026-01-11T12:00:00+00:00",
        }
        for i in range(30)
    ]

    def intake(_prompt: str) -> object:
        return {
            "role": "Backend Engineer",
            "location": "Austin",
            "country": "US",
            "geographic_scope": "city",
            "geographic_evidence": "Austin",
            "title_variants": ["Software Engineer"],
        }

    def select(tool, prompt: str) -> AIMessage:
        return demo._select(tool, prompt)

    barrier = Barrier(2)

    def extract(prompt: str) -> ModelReply:
        payload = json.loads(prompt[prompt.index("{") :])
        postings = payload["postings"]
        # Force out-of-order completion on round 1's two batches.
        if postings[0]["posting_id"].endswith("r1-000"):
            barrier.wait(timeout=5)
            time.sleep(0.05)
        elif postings[0]["posting_id"].endswith("r1-020"):
            barrier.wait(timeout=5)
        rows = [
            {
                "posting_id": item["posting_id"],
                "role": {
                    "verdict": "match"
                    if item["posting_id"].startswith("adzuna:us:r2")
                    else "unknown",
                    **(
                        {"evidence": {"source": "title", "quote": item["title"]}}
                        if item["posting_id"].startswith("adzuna:us:r2")
                        else {}
                    ),
                },
                "geography": {
                    "verdict": "match",
                    "evidence": {"source": "location", "quote": "Austin"},
                },
                "seniority": {"verdict": "unknown"},
                "work_arrangement": {"verdict": "unknown"},
                "constraints": [],
                "skills": [],
                "salary": None,
            }
            for item in postings
        ]
        return ModelReply({"rows": rows})

    round_calls = 0

    def handle(_request: httpx.Request) -> httpx.Response:
        nonlocal round_calls
        round_calls += 1
        data = rows_round1 if round_calls == 1 else rows_round2
        return httpx.Response(200, json={"count": len(data), "results": data})

    events: list[ProgressEvent] = []
    with (
        InMemorySaver() as saver,
        httpx.Client(transport=httpx.MockTransport(handle), trust_env=False) as client,
    ):
        deps = SearchDependencies(
            Adzuna(client, "id", "key", lambda: None),
            select,
            AnalysisDependencies(extract, AnalysisLimits(concurrency=2)),
            SearchLimits(pages_per_round=1, pages_total=3, http_attempts=3, retries=0),
            provenance="adzuna",
        )
        runner = IntakeRunner(intake, saver, deps, OFFLINE_WRITER, clock=lambda: demo.DEMO_DATE)
        tid = runner.start(
            "Backend Engineer, Austin",
            workflow=_policy(concurrency=2),  # type: ignore[arg-type]
            on_progress=events.append,
        )
        final = runner.inspect(tid).values

    assert final.get("brief")
    fetches = [e for e in events if e.node == "fetch_page" and e.phase == "finish"]
    assert [e.search_round for e in fetches] == [1, 2]
    assert [e.fetched_count for e in fetches] == [25, 30]
    prep_finishes = [e for e in events if e.node == "prepare_analysis" and e.phase == "finish"]
    assert [e.batch_total for e in prep_finishes] == [2, 2]
    batch_finishes = [e for e in events if e.node == "analyse_batch" and e.phase == "finish"]
    assert [e.completed_batches for e in batch_finishes] == [1, 2, 1, 2]


def test_progress_state_never_marks_failed_steps_as_succeeded() -> None:
    state = ResearchProgressState()
    state.apply(ProgressEvent(node="fetch_page", phase="start", task_id="t1"), elapsed_seconds=2)
    assert "Searching for matching job postings" in state.label
    state.apply(
        ProgressEvent(node="fetch_page", phase="finish", task_id="t1", failed=True),
        elapsed_seconds=5,
    )
    assert state.failed is True
    assert state.elapsed_seconds == 5
    assert state.activity == ["! Job search did not complete"]


def test_analysis_session_propagates_on_start_and_on_progress_safely(tmp_path: Path) -> None:
    started = 0
    seen: list[str] = []

    def on_start() -> None:
        nonlocal started
        started += 1
        raise RuntimeError("UI error")

    def on_progress(event: ProgressEvent) -> None:
        seen.append(f"{event.node}:{event.phase}")
        raise RuntimeError("UI error")

    session = AnalysisSession(db=tmp_path / "ui.sqlite")
    session.begin(
        demo.SPARSE,
        DEMO,
        DEFAULT_POLICY,
        on_start=on_start,
        on_progress=on_progress,
    )
    assert started == 1
    assert session.phase == Phase.COMPLETED
    assert "intake:start" in seen
    assert "validate_brief:finish" in seen

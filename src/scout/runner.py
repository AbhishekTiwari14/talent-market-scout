"""Local entry points for starting, inspecting and resuming a checkpointed run."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sqlite3
import sys
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path
from threading import RLock
from typing import cast
from uuid import UUID, uuid4

import httpx
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command, StateSnapshot
from langsmith import tracing_context
from pydantic import ValidationError

from scout.adzuna import Adzuna, ProbeError
from scout.analysis import AnalysisDependencies, AnalysisLimits
from scout.analysis_model import GeminiAnalysis
from scout.brief import MarketBrief, verify_brief
from scout.brief_export import export_brief
from scout.graph import IntakeState, LiveWorkflow, build_graph
from scout.intake import Clarification, IntakeError, IntakeModel, configured_intake
from scout.metrics import MarketMetrics, inspect_metrics
from scout.probe import gemini, measured
from scout.public_live import PublicLiveDenied, PublicRunMeter
from scout.search import SearchDependencies, SearchLimits
from scout.settings import Settings, SettingsError, model_names, runtime_values
from scout.writer import OFFLINE_WRITER, Writer, configured_writer


class IntakeRunner:
    def __init__(
        self,
        model: IntakeModel,
        saver: BaseCheckpointSaver[str],
        search: SearchDependencies | None = None,
        writer: Writer = OFFLINE_WRITER,
        *,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self.graph = build_graph(model, saver, search, writer=writer)
        self._search_enabled = search is not None
        self._search_concurrency = search.analysis.limits.concurrency if search else 1
        self._lock = RLock()
        self._clock = clock

    @staticmethod
    def config(thread_id: str) -> RunnableConfig:
        try:
            uid = UUID(thread_id)
        except ValueError:
            raise IntakeError("Invalid thread ID") from None
        return {"configurable": {"thread_id": str(uid)}}

    def _execution_config(self, thread_id: str) -> RunnableConfig:
        config = self.config(thread_id)
        config["recursion_limit"] = 180
        config["max_concurrency"] = self._search_concurrency
        return config

    def start(
        self,
        request: str,
        *,
        workflow: LiveWorkflow | None = None,
        thread_id: str | None = None,
    ) -> str:
        request = request.strip()
        if not request or len(request) > 4000:
            raise IntakeError("Enter a hiring request between 1 and 4000 characters")
        thread_id = str(uuid4()) if thread_id is None else str(UUID(thread_id))
        initial: IntakeState = {
            "request": request,
            "as_of": self._clock().isoformat(),
            "status": "intake",
            "rounds": 0,
            "history": [],
        }
        if workflow is not None:
            if not self._search_enabled:
                raise IntakeError("Live search access was not configured")
            initial.update({"live_workflow": workflow, "brief_requested": True})
        with tracing_context(enabled=False):
            self.graph.invoke(initial, self._execution_config(thread_id))
        return thread_id

    def inspect(self, thread_id: str) -> StateSnapshot:
        snapshot = self.graph.get_state(self.config(thread_id))
        if not snapshot.values:
            raise IntakeError("Unknown thread ID")
        return snapshot

    def resume(self, thread_id: str, question_id: str, answer: str) -> None:
        try:
            reply = Clarification(question_id=question_id, answer=answer)
        except ValidationError:
            raise IntakeError(
                "Supply a question ID and an answer between 1 and 2000 characters"
            ) from None
        with self._lock:
            snapshot = self.inspect(thread_id)
            pending = snapshot.values.get("pending")
            if snapshot.next != ("await_answer",) or not snapshot.interrupts or not pending:
                raise IntakeError("This run has no pending clarification")
            if reply.question_id != pending["question_id"]:
                raise IntakeError("Stale or wrong-thread question ID")
            if snapshot.values.get("live_workflow") and not self._search_enabled:
                raise IntakeError("Resume this workflow with live search access")
            with tracing_context(enabled=False):
                self.graph.invoke(
                    Command(resume={snapshot.interrupts[0].id: reply.model_dump(mode="json")}),
                    self._execution_config(thread_id),
                )

    def search(self, thread_id: str) -> None:
        with self._lock:
            snapshot = self.inspect(thread_id)
            if snapshot.values.get("summary"):
                return
            if snapshot.values.get("search_requested"):
                raise IntakeError("An interrupted search may have used quota. Start a new run.")
            if snapshot.next or snapshot.values.get("status") != "ready":
                raise IntakeError("Complete clarification before starting a search")
            if not self._search_enabled:
                raise IntakeError("Live search access was not configured")
            with tracing_context(enabled=False):
                self.graph.invoke({"search_requested": True}, self._execution_config(thread_id))

    def brief(self, thread_id: str) -> MarketBrief:
        snapshot = self.inspect(thread_id)
        return completed_brief(cast(IntakeState, snapshot.values))


def read_checkpoint(path: Path, thread_id: str) -> IntakeState:
    """Read an existing checkpoint without setup or journal writes."""
    uri = path.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as connection:
        saver = SqliteSaver(connection)
        saver.is_setup = True
        saved = saver.get_tuple(IntakeRunner.config(thread_id))
        if not saved:
            raise IntakeError("Unknown thread ID")
        return cast(IntakeState, saved.checkpoint["channel_values"])


def completed_brief(state: IntakeState) -> MarketBrief:
    if state.get("brief_error"):
        raise IntakeError(state["brief_error"])
    if not state.get("brief"):
        raise IntakeError("This run has no validated brief. Complete the workflow first.")
    brief = MarketBrief.model_validate_json(state["brief"])
    if "summary" in state or "analysis_summary" in state:
        return verify_brief(state, inspect_metrics(state), brief)
    if "metrics" in state:
        return verify_brief(state, MarketMetrics.model_validate(state["metrics"]), brief)
    if "brief_plan" in state:
        raise IntakeError("Completed brief is missing its checkpoint evidence.")
    return brief


def replay_brief(
    state: IntakeState, writer: Writer = OFFLINE_WRITER
) -> tuple[MarketBrief, list[dict[str, object]]]:
    if state.get("brief") or state.get("brief_error"):
        return completed_brief(state), state.get("writer_calls", [])
    metrics = inspect_metrics(state)
    graph = build_graph(lambda _: None, InMemorySaver(), writer=writer)
    with tracing_context(enabled=False):
        result = graph.invoke(
            {
                **state,
                "brief_replay": True,
                "metrics": metrics.model_dump(mode="json"),
            },
            IntakeRunner.config(str(uuid4())),
        )
    return completed_brief(cast(IntakeState, result)), result.get("writer_calls", [])


@contextmanager
def resume_lock(db: Path) -> Iterator[None]:
    # The checkpointer commits its own writes. A separate transaction covers
    # validation and invocation, and SQLite releases it if the process exits.
    with closing(sqlite3.connect(db.with_suffix(".resume-lock.sqlite"), timeout=0)) as guard:
        try:
            guard.execute("BEGIN IMMEDIATE")
        except sqlite3.OperationalError:
            raise IntakeError(
                "Another resume is in progress or the resume lock is unavailable"
            ) from None
        yield


def gemini_credentials(*, analysis: bool = False) -> tuple[str, str]:
    values = runtime_values()
    key = values.get("GOOGLE_API_KEY", "").strip()
    if not key:
        raise IntakeError("Set GOOGLE_API_KEY in the local environment or .env")
    primary, override = model_names(values)
    return (override if analysis and override else primary), key


def local_model() -> IntakeModel:
    try:
        return configured_intake(*gemini_credentials())
    except IntakeError:
        raise
    except Exception:
        raise IntakeError("Could not initialize the configured Gemini model") from None


def register_commands(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    start = subparsers.add_parser("start", help="interpret a hiring request with Gemini")
    start.add_argument("request")
    for command in ("inspect", "resume", "plan", "summary"):
        parser = subparsers.add_parser(command, help=f"{command.capitalize()} an intake run")
        parser.add_argument("thread_id")
        if command == "resume":
            parser.add_argument("--question-id", required=True)
            parser.add_argument("--answer", required=True)
            parser.add_argument("--live", action="store_true", help="continue a live brief run")
            parser.add_argument("--output-dir", type=Path, default=Path("runs/briefs"))
    search = subparsers.add_parser("search", help="search a validated plan using live providers")
    search.add_argument("thread_id")
    run = subparsers.add_parser("run", help="run live intake through the validated market brief")
    run.add_argument("request")
    run.add_argument("--output-dir", type=Path, default=Path("runs/briefs"))
    run.add_argument("--writer-budget", type=int, choices=range(3), default=2)
    for parser in (search, run):
        parser.add_argument("--live", action="store_true", required=True)
        parser.add_argument("--http-budget", type=int, choices=range(1, 17), default=16)
        parser.add_argument("--pages-per-round", type=int, choices=range(1, 7), default=1)
        parser.add_argument("--page-budget", type=int, choices=range(1, 13), default=12)
        parser.add_argument("--retries", type=int, choices=range(3), default=2)
        parser.add_argument("--analysis-concurrency", type=int, choices=(1, 2), default=1)
        parser.add_argument("--analysis-budget", type=int, choices=range(1, 25), default=24)


@contextmanager
def live_search(
    limits: SearchLimits,
    analysis_limits: AnalysisLimits,
    analysis_budget: int,
    *,
    settings: Settings | None = None,
    meter: PublicRunMeter | None = None,
) -> Iterator[SearchDependencies]:
    settings = settings or Settings.from_env()
    try:
        model = gemini(settings)
        analysis_model = GeminiAnalysis(
            settings.analysis_model,
            settings.google_api_key,
            analysis_budget,
            on_dispatch=meter.analysis_dispatch if meter else None,
        )
    except Exception:
        raise IntakeError("Could not initialize the configured Gemini model") from None

    def select(tool: BaseTool, prompt: str) -> AIMessage:
        if meter is not None:
            try:
                meter.reserve_gemini()
            except PublicLiveDenied:
                raise ProbeError("Hosted Live usage is unavailable") from None
        message = measured("search tool selection", lambda: model.bind_tools([tool]).invoke(prompt))
        if not isinstance(message, AIMessage):
            raise ProbeError("Gemini returned an invalid message")
        return message

    def reserve_adzuna() -> None:
        if meter is not None:
            try:
                meter.reserve_adzuna()
            except PublicLiveDenied:
                raise ProbeError("Hosted Live usage is unavailable") from None

    with httpx.Client(
        timeout=15,
        transport=httpx.HTTPTransport(retries=0),
        trust_env=False,
    ) as client:
        yield SearchDependencies(
            Adzuna(client, settings.adzuna_app_id, settings.adzuna_app_key, reserve_adzuna),
            select,
            AnalysisDependencies(analysis_model, analysis_limits),
            limits,
            provenance="adzuna",
        )


def live_writer(
    budget: int,
    *,
    settings: Settings | None = None,
    meter: PublicRunMeter | None = None,
) -> Writer:
    if not budget:
        return Writer(live=True)
    try:
        credentials = (
            (settings.scout_model, settings.google_api_key)
            if settings is not None
            else gemini_credentials()
        )
        return Writer(
            configured_writer(
                *credentials,
                budget,
                on_dispatch=meter.analysis_dispatch if meter else None,
            ),
            budget,
            live=True,
        )
    except Exception:
        return Writer(budget=budget, live=True)


def workflow_policy(args: argparse.Namespace) -> LiveWorkflow:
    return {
        "http_budget": args.http_budget,
        "pages_per_round": args.pages_per_round,
        "page_budget": args.page_budget,
        "retries": args.retries,
        "analysis_concurrency": args.analysis_concurrency,
        "analysis_budget": args.analysis_budget,
        "writer_budget": args.writer_budget,
    }


@contextmanager
def workflow_runner(
    model: IntakeModel,
    saver: BaseCheckpointSaver[str],
    policy: LiveWorkflow,
    *,
    settings: Settings | None = None,
    meter: PublicRunMeter | None = None,
) -> Iterator[IntakeRunner]:
    limits = SearchLimits(
        pages_per_round=policy["pages_per_round"],
        pages_total=policy["page_budget"],
        http_attempts=policy["http_budget"],
        retries=policy["retries"],
    )
    analysis_limits = AnalysisLimits(concurrency=policy["analysis_concurrency"])
    if settings is None and meter is None:
        provider_context = live_search(limits, analysis_limits, policy["analysis_budget"])
    else:
        provider_context = live_search(
            limits,
            analysis_limits,
            policy["analysis_budget"],
            settings=settings,
            meter=meter,
        )
    writer = (
        live_writer(policy["writer_budget"])
        if settings is None and meter is None
        else live_writer(policy["writer_budget"], settings=settings, meter=meter)
    )
    with provider_context as providers:
        yield IntakeRunner(
            model,
            saver,
            providers,
            writer,
        )


def run_command(args: argparse.Namespace) -> int:
    db = Path(os.environ.get("SCOUT_CHECKPOINT", "runs/intake.sqlite"))
    provider: IntakeModel | None = None

    def invoke(prompt: str) -> object:
        nonlocal provider
        if provider is None:
            provider = local_model()
        return provider(prompt)

    previous = logging.root.manager.disable
    logging.disable(sys.maxsize)
    try:
        db.parent.mkdir(parents=True, exist_ok=True)
        with SqliteSaver.from_conn_string(str(db)) as saver:
            runner = IntakeRunner(invoke, saver)
            if args.command == "run":
                policy = workflow_policy(args)
                with workflow_runner(invoke, saver, policy) as live:
                    thread_id = live.start(args.request, workflow=policy)
            elif args.command == "start":
                thread_id = runner.start(args.request)
            else:
                thread_id = args.thread_id
            if args.command == "resume":
                with resume_lock(db):
                    snapshot = runner.inspect(thread_id)
                    if saved_policy := snapshot.values.get("live_workflow"):
                        if not args.live:
                            raise IntakeError("Resume a live brief workflow with --live")
                        if snapshot.next != ("await_answer",):
                            raise IntakeError("This run has no pending clarification")
                        with workflow_runner(invoke, saver, saved_policy) as live:
                            live.resume(thread_id, args.question_id, args.answer)
                    else:
                        runner.resume(thread_id, args.question_id, args.answer)
            if args.command == "search":
                with resume_lock(db):
                    snapshot = runner.inspect(thread_id)
                    if not snapshot.values.get("summary"):
                        if snapshot.values.get("search_requested"):
                            raise IntakeError(
                                "An interrupted search may have used quota. Start a new run."
                            )
                        if snapshot.next or snapshot.values.get("status") != "ready":
                            raise IntakeError("Complete clarification before starting a search")
                        limits = SearchLimits(
                            pages_per_round=args.pages_per_round,
                            pages_total=args.page_budget,
                            http_attempts=args.http_budget,
                            retries=args.retries,
                        )
                        with live_search(
                            limits,
                            AnalysisLimits(concurrency=args.analysis_concurrency),
                            args.analysis_budget,
                        ) as providers:
                            IntakeRunner(invoke, saver, providers).search(thread_id)
            state = runner.inspect(thread_id).values
            status = (
                "brief ready"
                if state.get("brief")
                else "unavailable"
                if state.get("brief_error")
                else "searched"
                if state.get("summary")
                else state["status"]
            )
            print(f"Thread: {thread_id}\nStatus: {status}")
            print(f"Trace: {' -> '.join(state.get('trace', []))}")
            if pending := state.get("pending"):
                print(f"Question ID: {pending['question_id']}")
                for question in pending["questions"]:
                    print(f"- {question}")
            if args.command in {"run", "resume"} and state.get("live_workflow"):
                if state.get("brief"):
                    directory = export_brief(runner.brief(thread_id), args.output_dir, thread_id)
                    print(f"Brief files: {directory}")
                    return 0
                if error := state.get("brief_error"):
                    raise IntakeError(error)
            if args.command in {"search", "summary"} or (
                args.command == "inspect" and state.get("summary")
            ):
                if summary := state.get("summary"):
                    print(json.dumps(summary, ensure_ascii=True, indent=2))
                    return (
                        2
                        if summary["outcome"] == "unavailable" or summary.get("analysis_error")
                        else 0
                    )
                print("No search summary is available.")
            elif plan := state.get("plan"):
                print(json.dumps(plan, ensure_ascii=True, indent=2))
            elif args.command == "plan":
                print("No validated plan is available.")
            if issue := state.get("issue"):
                print(issue)
            return 2 if state["status"] in {"failed", "unresolved"} else 0
    except (IntakeError, SettingsError, OSError, sqlite3.Error, ValueError) as error:
        message = (
            str(error)
            if isinstance(error, (IntakeError, SettingsError))
            else "Could not access local checkpoint"
        )
        print(message, file=sys.stderr)
        return 2
    finally:
        logging.disable(previous)

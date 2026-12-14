"""Session-owned execution and checkpoint access for the Streamlit app."""

from __future__ import annotations

import os
import sqlite3
import tempfile
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Literal, cast
from uuid import uuid4

from dotenv import dotenv_values
from langgraph.checkpoint.sqlite import SqliteSaver
from pydantic import ValidationError

from scout.analysis import compact
from scout.brief import Insight, MarketBrief, clean
from scout.demo import EXAMPLES, demo_runner
from scout.evidence import Decision
from scout.graph import AnswerRecord, IntakeState, LiveWorkflow, QuestionBatch
from scout.intake import Clarification, IntakeError
from scout.metrics import inspect_metrics
from scout.runner import (
    IntakeRunner,
    completed_brief,
    local_model,
    read_checkpoint,
    resume_lock,
    workflow_runner,
)
from scout.settings import Settings, SettingsError

Mode = Literal["Synthetic demo", "Live providers"]
DEMO: Mode = "Synthetic demo"
LIVE: Mode = "Live providers"
CHECKPOINT_ROOT = Path("runs/ui")
DEFAULT_POLICY: LiveWorkflow = {
    "http_budget": 3,
    "pages_per_round": 1,
    "page_budget": 3,
    "retries": 0,
    "analysis_concurrency": 1,
    "analysis_budget": 24,
    "writer_budget": 2,
}


class Phase(StrEnum):
    IDLE = "Idle"
    PROCESSING = "Processing"
    WAITING = "Waiting for clarification"
    COMPLETED = "Completed"
    UNRESOLVED = "Unresolved"
    PARTIAL = "Partial result"
    FAILED = "Failed"


def live_ready() -> bool:
    try:
        values = dotenv_values(Path(".env"), interpolate=False)
        Settings.from_env(
            {**{name: value for name, value in values.items() if value is not None}, **os.environ}
        )
    except (OSError, UnicodeError, SettingsError):
        return False
    return True


@dataclass(frozen=True)
class RunDetails:
    trace: tuple[str, ...]
    rounds: int
    attempts: int
    selection_calls: int
    extraction_calls: int
    writer_calls: int
    stop: str | None

    @classmethod
    def from_checkpoint(cls, state: IntakeState) -> RunDetails:
        return cls(
            tuple(state.get("trace", ())),
            sum(bool(round_["pages"]) for round_ in state.get("search_history", [])),
            state.get("http_requests", 0),
            state.get("selection_calls", 0),
            sum(len(batch["calls"]) for batch in state.get("analysis_calls", {}).values()),
            sum(call.get("invoked") is True for call in state.get("writer_calls", [])),
            state.get("termination"),
        )


@dataclass
class AnalysisSession:
    db: Path = field(default_factory=lambda: CHECKPOINT_ROOT / f"{uuid4()}.sqlite")
    phase: Phase = Phase.IDLE
    form_id: str = field(default_factory=lambda: uuid4().hex)
    mode: Mode = DEMO
    request: str = ""
    thread_id: str | None = None
    pending: QuestionBatch | None = None
    clarification_round: int = 0
    dialogue: tuple[AnswerRecord, ...] = ()
    brief: MarketBrief | None = None
    details: RunDetails | None = None
    message: str = ""
    public: bool = False
    storage: tempfile.TemporaryDirectory[str] | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if self.public and self.storage is None:
            self.storage = tempfile.TemporaryDirectory(prefix="talent-market-scout-")
            self.db = Path(self.storage.name) / "session.sqlite"

    def fresh(self) -> AnalysisSession:
        """Clear the active context while keeping the session's historical checkpoints."""
        return AnalysisSession(db=self.db, mode=self.mode, public=self.public, storage=self.storage)

    def begin(self, request: str, mode: Mode, policy: LiveWorkflow) -> None:
        if self.phase != Phase.IDLE:
            return
        self.message = ""
        request = request.strip()
        if not request or len(request) > 4000:
            self.message = "Enter a hiring request between 1 and 4,000 characters."
            return
        mode = DEMO if self.public else mode
        if mode == DEMO and request not in EXAMPLES:
            self.message = (
                "This interactive demo covers three fixed synthetic journeys. "
                "Choose an example below; other requests are not researched."
            )
            return
        if mode == LIVE and not live_ready():
            self.message = "Set the Adzuna and Gemini credentials before starting a live analysis."
            return
        if mode == LIVE and not (
            1 <= policy["http_budget"] <= 3
            and 1 <= policy["pages_per_round"] <= 3
            and policy["page_budget"] == 3
            and 0 <= policy["retries"] <= 2
            and policy["analysis_concurrency"] == 1
            and 1 <= policy["analysis_budget"] <= 24
            and 0 <= policy["writer_budget"] <= 2
        ):
            self.message = "Check the provider limits in Settings."
            return
        self.mode, self.request, self.phase = mode, request, Phase.PROCESSING
        self._execute(policy)

    def answer(self, question_id: str, answer: str) -> None:
        if (
            self.phase != Phase.WAITING
            or self.pending is None
            or self.pending["question_id"] != question_id
            or self.thread_id is None
        ):
            return
        self.message = ""
        try:
            reply = Clarification(question_id=question_id, answer=answer)
        except ValidationError:
            self.message = "Enter an answer between 1 and 2,000 characters."
            return
        if self.public:
            self.mode = DEMO
        if self.mode == LIVE and not live_ready():
            self.message = "Restore the provider credentials to continue this analysis."
            return
        self.phase = Phase.PROCESSING
        self.pending = None
        self._execute(DEFAULT_POLICY, reply)

    def _runner(
        self, saver: SqliteSaver, policy: LiveWorkflow
    ) -> AbstractContextManager[IntakeRunner]:
        if self.public or self.mode == DEMO:
            return demo_runner(saver, self.request)
        model = None

        def invoke(prompt: str) -> object:
            nonlocal model
            if model is None:
                model = local_model()
            return model(prompt)

        return workflow_runner(invoke, saver, policy)

    def _execute(self, policy: LiveWorkflow, reply: Clarification | None = None) -> None:
        try:
            self.db.parent.mkdir(parents=True, exist_ok=True)
            with SqliteSaver.from_conn_string(str(self.db)) as saver:
                if reply is None:
                    with self._runner(saver, policy) as runner:
                        self.thread_id = runner.start(self.request, workflow=policy)
                        self._accept(cast(IntakeState, runner.inspect(self.thread_id).values))
                else:
                    assert self.thread_id is not None
                    with resume_lock(self.db):
                        snapshot = IntakeRunner(lambda _: None, saver).inspect(self.thread_id)
                        state = cast(IntakeState, snapshot.values)
                        pending = state.get("pending")
                        if (
                            snapshot.next != ("await_answer",)
                            or not pending
                            or pending["question_id"] != reply.question_id
                        ):
                            raise IntakeError("Stale clarification")
                        with self._runner(saver, state["live_workflow"]) as runner:
                            runner.resume(self.thread_id, reply.question_id, reply.answer)
                            self._accept(cast(IntakeState, runner.inspect(self.thread_id).values))
        except Exception:
            # Provider and database exceptions may carry URLs, payloads or local paths.
            self.phase = Phase.FAILED
            self.message = "The analysis could not continue. Start a new analysis to try again."

    def _accept(self, state: IntakeState) -> None:
        self.dialogue = tuple(state.get("history", []))
        self.details = RunDetails.from_checkpoint(state)
        if pending := state.get("pending"):
            self.phase, self.pending = Phase.WAITING, pending
            self.clarification_round = state.get("rounds", 0) + 1
        elif state.get("status") == "unresolved":
            self.phase, self.message = Phase.UNRESOLVED, state["issue"]
        elif state.get("brief"):
            self.brief = completed_brief(state)
            self.phase = (
                Phase.PARTIAL if self.brief.run_notes.coverage == "partial" else Phase.COMPLETED
            )
        else:
            self.phase = Phase.FAILED
            self.message = {
                "authentication": "Adzuna authentication failed. Check the local credentials.",
                "rate_limited": "Adzuna rate limited this run. Try again after the cooldown.",
                "http_budget": "The HTTP limit was reached before any successful search response.",
            }.get(
                state.get("termination", ""),
                "The workflow could not produce a validated brief. Start a new analysis to retry.",
            )
            if state.get("analysis_summary", {}).get("failed") and not state.get("brief"):
                warnings = state.get("analysis_summary", {}).get("coverage_warnings", [])
                self.message = next(
                    (warning for warning in warnings if warning.startswith("No fetched postings")),
                    "Gemini could not assess enough postings to build a validated brief.",
                )

    def evidence_quotes(self, fact: Insight) -> dict[str, str]:
        """Read only this session's completed checkpoint, with bounded text output."""
        if self.brief is None or self.thread_id is None or fact not in self.brief.insights:
            return {}
        ids = self.brief.evidence_index[fact.numerator_key or fact.support_key]
        try:
            state = read_checkpoint(self.db, self.thread_id)
            if state.get("brief") != self.brief.model_dump_json():
                return {}
            postings = inspect_metrics(state).evidence.postings
            quotes: dict[str, str] = {}
            for posting_id in ids[:5]:
                row = postings.get(posting_id)
                stored = state.get("postings", {}).get(posting_id)
                if not row or row.status != "relevant" or not stored:
                    continue
                span = None
                value = ""
                if fact.section == "skills":
                    span = next(
                        (
                            item.evidence
                            for item in row.skills
                            if fact.id == "skill_evidence" or item.name == fact.label
                        ),
                        None,
                    )
                elif fact.section == "compensation" and row.pay.advertised:
                    value = row.pay.advertised.quote
                elif fact.id.startswith("relevant_geo_") and row.geographic_evidence:
                    span = row.geographic_evidence.evidence
                elif fact.id in ("recency", "date_coverage") and row.created:
                    value = row.created.isoformat()
                elif fact.metric == "employer" or fact.id in (
                    "distinct_employers",
                    "employer_coverage",
                ):
                    value = row.employer or ""
                elif fact.id in ("relevant", "suggested_title"):
                    value = row.title
                    record = state.get("analysis_rows", {}).get(posting_id)
                    if record and record["decision"]:
                        span = Decision.model_validate(record["decision"]).role.evidence
                if span and span.quote in getattr(compact(posting_id, stored), span.source):
                    value = span.quote
                if value:
                    quotes[posting_id] = clean(value)[:200]
            return quotes
        except (IntakeError, OSError, sqlite3.Error, ValueError):
            return {}

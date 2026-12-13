"""Checkpointed intake, clarification and plan preparation."""

from __future__ import annotations

import json
from typing import Literal, TypedDict
from uuid import uuid4

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import interrupt
from pydantic import ValidationError

from scout.analysis import AnalysisDependencies, attach_analysis
from scout.intake import (
    PROMPT,
    Clarification,
    IntakeError,
    IntakeModel,
    Intent,
    make_plan,
    reconcile_arrangement,
    resolve_geography,
)
from scout.metrics import compute_metrics
from scout.search import SearchDependencies, SearchState, attach_search

Status = Literal["intake", "waiting", "ready", "unresolved", "failed"]


class QuestionBatch(TypedDict):
    question_id: str
    questions: list[str]


class AnswerRecord(QuestionBatch):
    answer: str


class IntakeState(SearchState, total=False):
    pending: QuestionBatch | None
    reply: object
    history: list[AnswerRecord]
    rounds: int
    status: Status
    issue: str
    metrics: dict[str, object]


def step(state: IntakeState, node: str) -> list[str]:
    return [*state.get("trace", []), node]


def interpret(model: IntakeModel, state: IntakeState) -> Intent:
    sources = [state["request"], *(item["answer"] for item in state["history"])]
    previous = Intent.model_validate(state["intent"]) if "intent" in state else None
    prompt = PROMPT + json.dumps(
        {
            "request": state["request"],
            "clarifications": state["history"],
            "previous_intent": state.get("intent"),
        }
    )
    feedback = ""
    for _ in range(2):
        output = model(prompt + feedback)
        try:
            intent = Intent.model_validate(output)
        except ValidationError as error:
            fields = ", ".join(".".join(map(str, x["loc"])) or "intent" for x in error.errors())
            feedback = f"\nRepair invalid or missing fields: {fields}. Follow the required schema."
            continue
        if not all(
            any(c.casefold() in source.casefold() for source in sources) for c in intent.constraints
        ):
            feedback = "\nEvery explicit constraint must be a verbatim substring of user input."
            continue
        if previous:
            values = intent.model_dump()
            values["constraints"] = list(
                dict.fromkeys([*previous.constraints, *intent.constraints])
            )
            for field in ("seniority", "work_arrangement", "currency", "window_days", "target"):
                if values[field] is None:
                    values[field] = getattr(previous, field)
            try:
                intent = Intent.model_validate(values)
            except ValidationError:
                feedback = "\nKeep the constraints concise and within the schema bounds."
                continue
        return resolve_geography(reconcile_arrangement(intent, sources[-1], previous), sources)
    raise IntakeError("Gemini returned invalid intake data after one repair attempt")


def build_graph(
    model: IntakeModel,
    saver: BaseCheckpointSaver[str],
    search: SearchDependencies | None = None,
    analysis: AnalysisDependencies | None = None,
) -> CompiledStateGraph[IntakeState, None, IntakeState, IntakeState]:
    def intake(state: IntakeState) -> IntakeState:
        trace = step(state, "intake")
        try:
            intent = interpret(model, state)
        except IntakeError as error:
            return {"status": "failed", "issue": str(error), "trace": trace}
        return {"intent": intent.model_dump(mode="json"), "trace": trace, "issue": ""}

    def route(
        state: IntakeState,
    ) -> Literal["prepare_questions", "prepare_plan", "unresolved", "__end__"]:
        if state["status"] == "failed":
            return "__end__"
        intent = Intent.model_validate(state["intent"])
        if not intent.questions:
            return "prepare_plan"
        return "prepare_questions" if state["rounds"] < 2 else "unresolved"

    def prepare_questions(state: IntakeState) -> IntakeState:
        intent = Intent.model_validate(state["intent"])
        return {
            "pending": {
                "question_id": str(uuid4()),
                "questions": [q.text for q in intent.questions],
            },
            "status": "waiting",
            "rounds": state["rounds"] + 1,
            "trace": step(state, "prepare_questions"),
        }

    def await_answer(state: IntakeState) -> IntakeState:
        reply = interrupt(state["pending"])
        return {"reply": reply, "trace": step(state, "await_answer")}

    def merge_answer(state: IntakeState) -> IntakeState:
        pending = state["pending"]
        try:
            answer = Clarification.model_validate(state["reply"])
            if pending is None or answer.question_id != pending["question_id"]:
                raise IntakeError("Answer does not match the current clarification")
        except (ValidationError, IntakeError):
            return {
                "status": "failed",
                "pending": None,
                "reply": None,
                "issue": "Invalid or stale clarification",
                "trace": step(state, "merge_answer"),
            }
        return {
            "history": [*state["history"], {**pending, "answer": answer.answer}],
            "pending": None,
            "reply": None,
            "status": "intake",
            "trace": step(state, "merge_answer"),
        }

    def after_merge(state: IntakeState) -> Literal["intake", "__end__"]:
        return "__end__" if state["status"] == "failed" else "intake"

    def prepare_plan(state: IntakeState) -> IntakeState:
        plan = make_plan(Intent.model_validate(state["intent"]))
        return {
            "plan": plan.model_dump(mode="json"),
            "status": "ready",
            "trace": step(state, "prepare_plan"),
        }

    def unresolved(state: IntakeState) -> IntakeState:
        intent = Intent.model_validate(state["intent"])
        remaining = "; ".join(question.text for question in intent.questions)
        role = intent.role or "Payroll Specialist"
        place = intent.location if intent.geographic_scope != "unresolved" else None
        example = f"{role}, {place or 'Dublin, Ireland'}"
        return {
            "status": "unresolved",
            "issue": f'Still unresolved: {remaining} Start a new run, for example: "{example}".',
            "trace": step(state, "unresolved"),
        }

    graph = StateGraph(IntakeState)
    graph.add_node("intake", intake)
    graph.add_node("prepare_questions", prepare_questions)
    graph.add_node("await_answer", await_answer)
    graph.add_node("merge_answer", merge_answer)
    graph.add_node("prepare_plan", prepare_plan)
    graph.add_node("unresolved", unresolved)

    def market_metrics(state: IntakeState) -> IntakeState:
        return {
            "metrics": compute_metrics(state).model_dump(mode="json"),
            "trace": step(state, "compute_metrics"),
        }

    graph.add_node("compute_metrics", market_metrics)
    graph.add_edge("compute_metrics", END)

    def entry(state: IntakeState) -> Literal["intake", "prepare_search", "prepare_analysis"]:
        if state.get("analysis_requested"):
            return "prepare_analysis"
        return "prepare_search" if state.get("search_requested") else "intake"

    attach_search(graph, search)
    attach_analysis(graph, search.analysis if search else analysis)
    graph.add_conditional_edges(START, entry)
    graph.add_conditional_edges("intake", route)
    graph.add_edge("prepare_questions", "await_answer")
    graph.add_edge("await_answer", "merge_answer")
    graph.add_conditional_edges("merge_answer", after_merge)
    graph.add_edge("prepare_plan", END)
    graph.add_edge("unresolved", END)
    return graph.compile(checkpointer=saver)

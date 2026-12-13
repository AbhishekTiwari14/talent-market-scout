"""Search nodes for the checkpointed Scout graph."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, NotRequired, TypedDict

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import BaseTool
from langgraph.graph import StateGraph
from pydantic import ValidationError

from scout.adzuna import (
    Adzuna,
    Posting,
    ProbeError,
    ProviderError,
    SearchArgs,
    SearchResult,
    search_tool,
)
from scout.analysis import ANALYSIS_ERROR, AnalysisDependencies, AnalysisState, analysis_summary
from scout.intake import SearchPlan
from scout.postings import StoredPosting, add_page, normalized, safe_url

if TYPE_CHECKING:
    from scout.graph import IntakeState


@dataclass(frozen=True)
class SearchLimits:
    pages_per_round: int = 1
    pages_total: int = 12
    http_attempts: int = 16
    retries: int = 2
    page_size: int = 50

    def __post_init__(self) -> None:
        if not (
            1 <= self.pages_per_round <= 6
            and 1 <= self.pages_total <= 12
            and 1 <= self.http_attempts <= 16
            and 0 <= self.retries <= 2
            and 1 <= self.page_size <= 50
        ):
            raise ValueError("Invalid search budgets")


Selector = Callable[[BaseTool, str], AIMessage]


@dataclass(frozen=True)
class SearchDependencies:
    adapter: Adzuna
    select: Selector
    analysis: AnalysisDependencies
    limits: SearchLimits = SearchLimits()
    provenance: Literal["adzuna", "synthetic", "unknown"] = "unknown"


class ActiveQuery(TypedDict):
    titles: list[str]
    country: str
    location: str | None
    geographic_scope: str
    max_days_old: int
    change: str


class PendingCall(TypedDict):
    id: str
    name: str
    args: dict[str, object]


class PageOutcome(TypedDict):
    page: int
    status: int | None
    provider_total: int | None
    raw: int
    duplicates: int
    unique_added: int
    relevant_cumulative: int
    attempts: int
    latency_ms: int | None
    outcome: str
    page_size: NotRequired[int]
    rejected_rows: NotRequired[int]


class SearchRound(TypedDict):
    number: int
    change: str
    call: PendingCall
    signature: str
    pages: list[PageOutcome]


class SearchState(AnalysisState, total=False):
    request: str
    intent: dict[str, object]
    search_requested: bool
    source_provenance: Literal["adzuna", "synthetic", "unknown"]
    active_query: ActiveQuery
    pending_call: PendingCall | None
    search_history: list[SearchRound]
    attempted: list[str]
    search_round: int
    page_number: int
    pages_completed: int
    http_requests: int
    selection_calls: int
    page_rows: list[dict[str, object]]
    next_search_step: Literal["next_page", "broaden", "summarize_search"]
    termination: str
    warnings: list[str]
    summary: dict[str, object]


def _trace(state: SearchState, node: str) -> list[str]:
    return [*state.get("trace", []), node]


def signature(country: str, title: str, location: str | None, scope: str, days: int | None) -> str:
    return json.dumps([country, normalized(title), normalized(location or ""), scope, days])


def _query(plan: SearchPlan, titles: list[str], window: int, change: str) -> ActiveQuery:
    return {
        "titles": titles,
        "country": plan.country.lower(),
        "location": plan.location,
        "geographic_scope": plan.geographic_scope or "city",
        "max_days_old": window,
        "change": change,
    }


def _unused(state: SearchState, query: ActiveQuery) -> list[str]:
    return [
        title
        for title in query["titles"]
        if signature(
            query["country"],
            title,
            query["location"],
            query["geographic_scope"],
            query["max_days_old"],
        )
        not in state["attempted"]
    ]


def expansion(state: SearchState) -> ActiveQuery | None:
    plan = SearchPlan.model_validate(state["plan"])
    variant = _query(plan, plan.title_variants, plan.window_days, "equivalent title")
    variant["titles"] = _unused(state, variant) if "equivalent_title" in plan.broadening else []
    wider = _query(plan, [plan.role], 60, "date window widened to 60 days")
    window_allowed = (
        "window_up_to_60_days" in plan.broadening and not plan.constraints and plan.window_days < 60
    )
    candidates = [variant, wider] if state["search_round"] == 1 else [wider, variant]
    return next(
        (
            query
            for query in candidates
            if (
                query["titles"] and (query is variant or (window_allowed and _unused(state, query)))
            )
        ),
        None,
    )


def checked_call(
    message: AIMessage,
    tool: BaseTool,
    active: ActiveQuery,
    attempted: list[str],
) -> tuple[PendingCall, str]:
    if message.invalid_tool_calls or len(message.tool_calls) != 1:
        raise ProbeError("Emit exactly one search_adzuna tool call")
    call = message.tool_calls[0]
    call_id = call.get("id")
    if call["name"] != tool.name or not call_id:
        raise ProbeError("Emit the search_adzuna tool with a call ID")
    try:
        args = SearchArgs.model_validate(call["args"])
    except ValidationError:
        raise ProbeError(
            "Use the required country, title, location, scope and date fields"
        ) from None
    if not {"geographic_scope", "max_days_old"} <= call["args"].keys():
        raise ProbeError("Supply the scope and max_days_old explicitly")
    if args.title.casefold() not in {title.casefold() for title in active["titles"]}:
        raise ProbeError("Use one of the allowed titles")
    if (
        args.country != active["country"]
        or args.geographic_scope != active["geographic_scope"]
        or (args.location or "").casefold() != (active["location"] or "").casefold()
    ):
        raise ProbeError("Keep the allowed country, location and scope")
    if args.max_days_old != active["max_days_old"]:
        raise ProbeError("Keep the allowed date window")
    key = signature(
        args.country, args.title, args.location, args.geographic_scope, args.max_days_old
    )
    if key in attempted:
        raise ProbeError("Do not repeat a previously attempted query")
    return {"id": call_id, "name": tool.name, "args": args.model_dump(mode="json")}, key


def _selection_context(state: SearchState) -> str:
    outcomes = []
    for query in state["search_history"]:
        pages = query["pages"]
        outcomes.append(
            {
                "signature": query["signature"],
                "raw": sum(page["raw"] for page in pages),
                "duplicates": sum(page["duplicates"] for page in pages),
                "relevant_cumulative": pages[-1]["relevant_cumulative"] if pages else 0,
            }
        )
    return (
        "Emit exactly one bound search tool call. Copy the permitted country, location, "
        "geographic_scope and max_days_old exactly. Select a title from titles. For country "
        "scope supply null location. Other constraints remain for local screening.\n"
        + json.dumps(
            {
                "hiring_intent": state.get("intent"),
                "plan_constraints": state["plan"].get("constraints"),
                "permitted": state["active_query"],
                "previous": outcomes,
            }
        )
    )


def attach_search(
    graph: StateGraph[IntakeState, None, IntakeState, IntakeState], deps: SearchDependencies | None
) -> None:
    def prepare_search(state: SearchState) -> SearchState:
        plan = SearchPlan.model_validate(state["plan"])
        active = _query(plan, [plan.role], plan.window_days, "canonical title and original window")
        trace = _trace(state, "prepare_search")
        if deps is None:
            return {"termination": "search_unavailable", "trace": trace}
        try:
            SearchArgs.model_validate(
                {key: value for key, value in active.items() if key not in ("titles", "change")}
                | {"title": plan.role}
            )
        except ValidationError:
            return {"termination": "unsupported_search_scope", "trace": trace}
        return {
            "source_provenance": deps.provenance,
            "active_query": active,
            "search_round": 1,
            "page_number": 1,
            "search_history": [],
            "attempted": [],
            "postings": {},
            "http_requests": 0,
            "selection_calls": 0,
            "pages_completed": 0,
            "termination": "",
            "warnings": [],
            "trace": trace,
        }

    def choose_tool(state: SearchState) -> SearchState:
        assert deps is not None
        tool = search_tool(deps.adapter)
        prompt = _selection_context(state)
        calls = state["selection_calls"]
        trace = _trace(state, "choose_tool")
        detail = ""
        for _ in range(2):
            calls += 1
            try:
                message = deps.select(tool, prompt + detail)
            except ProbeError:
                return {"termination": "model_error", "selection_calls": calls, "trace": trace}
            try:
                call, key = checked_call(message, tool, state["active_query"], state["attempted"])
            except ProbeError as error:
                detail = f"\nRepair: {error}."
                continue
            entry: SearchRound = {
                "number": state["search_round"],
                "change": state["active_query"]["change"],
                "call": call,
                "signature": key,
                "pages": [],
            }
            return {
                "pending_call": call,
                "attempted": [*state["attempted"], key],
                "search_history": [*state["search_history"], entry],
                "selection_calls": calls,
                "trace": trace,
            }
        return {
            "termination": "tool_validation_failed",
            "selection_calls": calls,
            "trace": trace,
            "warnings": [*state["warnings"], detail.strip()],
        }

    def fetch_page(state: SearchState) -> SearchState:
        assert deps is not None
        pending = state["pending_call"]
        assert pending is not None
        before = deps.adapter.requests
        already = state["http_requests"]

        def reserve() -> None:
            if already + deps.adapter.requests - before >= deps.limits.http_attempts:
                raise ProviderError("http_budget", "Search HTTP request budget exhausted")

        tool = search_tool(
            deps.adapter,
            page=state["page_number"],
            size=deps.limits.page_size,
            retries=deps.limits.retries,
            reserve_attempt=reserve,
        )
        outcome: PageOutcome = {
            "page": state["page_number"],
            "status": None,
            "provider_total": None,
            "raw": 0,
            "duplicates": 0,
            "unique_added": 0,
            "relevant_cumulative": _relevant(state),
            "attempts": 0,
            "latency_ms": None,
            "outcome": "success",
            "page_size": deps.limits.page_size,
        }
        warnings = list(state["warnings"])
        rows: list[dict[str, object]] = []
        termination = ""
        try:
            response = tool.invoke({**pending, "type": "tool_call"})
            if not isinstance(response, ToolMessage) or not isinstance(
                response.artifact, SearchResult
            ):
                raise ProviderError("invalid_tool_result", "Search tool returned an invalid result")
            result = response.artifact
            outcome["status"] = result.status
            outcome["latency_ms"] = result.latency_ms
            outcome["raw"] = len(result.page.results) + result.rejected_rows
            outcome["provider_total"] = result.page.count
            if result.rejected_rows:
                outcome["rejected_rows"] = result.rejected_rows
                warnings.append(
                    f"Adzuna page {state['page_number']} rejected "
                    f"{result.rejected_rows} invalid posting rows."
                )
            rows = [
                row.model_copy(update={"redirect_url": safe_url(row.redirect_url)}).model_dump(
                    mode="json"
                )
                for row in result.page.results
            ]
            if result.retries:
                warnings.append("Recovered transport retries: " + ", ".join(result.retries))
        except ProviderError as error:
            termination = error.reason
            outcome["status"] = error.status
            outcome["outcome"] = error.reason
            warnings.append(str(error))
        except ProbeError:
            termination = "http_budget"
            outcome["outcome"] = termination
            warnings.append("External Adzuna request budget exhausted")
        attempts = deps.adapter.requests - before
        outcome["attempts"] = attempts
        history: list[SearchRound] = [
            *state["search_history"][:-1],
            {
                **state["search_history"][-1],
                "pages": [*_last_round(state)["pages"], outcome],
            },
        ]
        return {
            "page_rows": rows,
            "http_requests": already + attempts,
            "termination": termination,
            "search_history": history,
            "warnings": warnings,
            "pages_completed": state["pages_completed"] + int(not termination),
            "trace": _trace(state, "fetch_page"),
        }

    def deduplicate(state: SearchState) -> SearchState:
        postings, new, duplicates = add_page(
            {key: StoredPosting.model_validate(row) for key, row in state["postings"].items()},
            [Posting.model_validate(row) for row in state["page_rows"]],
            state["active_query"]["country"],
            state["search_round"],
            state["page_number"],
            set(state.get("analysis_rows", {})),
        )
        return {
            "postings": {key: row.model_dump(mode="json") for key, row in postings.items()},
            "new_ids": new,
            "page_rows": [],
            "search_history": _update_page(state, duplicates=duplicates, unique_added=len(new)),
            "trace": _trace(state, "deduplicate"),
        }

    def evaluate(state: SearchState) -> SearchState:
        assert deps is not None
        plan = SearchPlan.model_validate(state["plan"])
        count = _relevant(state)
        page = _last_round(state)["pages"][-1]
        more_pages = (
            state["page_number"] < deps.limits.pages_per_round
            and page["raw"] >= deps.limits.page_size
            and (page["provider_total"] or 0) > state["page_number"] * deps.limits.page_size
        )
        broader = expansion(state) if state["search_round"] < 3 else None
        termination = ""
        next_step: Literal["next_page", "broaden", "summarize_search"] = "summarize_search"
        if count >= plan.target:
            termination = "target_reached"
        elif state["analysis_summary"]["failed"]:
            termination = "analysis_incomplete"
        elif not more_pages and broader is None:
            termination = "round_limit" if state["search_round"] >= 3 else "scope_exhausted"
        elif state["http_requests"] >= deps.limits.http_attempts:
            termination = "http_budget"
        elif state["pages_completed"] >= deps.limits.pages_total:
            termination = "page_budget"
        else:
            next_step = "next_page" if more_pages else "broaden"
        return {
            "next_search_step": next_step,
            "termination": termination,
            "search_history": _update_page(state, relevant_cumulative=count),
            "trace": _trace(state, "evaluate_relevance"),
        }

    def next_page(state: SearchState) -> SearchState:
        return {"page_number": state["page_number"] + 1, "trace": _trace(state, "next_page")}

    def broaden(state: SearchState) -> SearchState:
        query = expansion(state)
        assert query is not None
        return {
            "active_query": query,
            "pending_call": None,
            "search_round": state["search_round"] + 1,
            "page_number": 1,
            "trace": _trace(state, "broaden"),
        }

    def summarize(state: SearchState) -> SearchState:
        plan = SearchPlan.model_validate(state["plan"])
        rounds = state.get("search_history", [])
        pages = [page for query in rounds for page in query["pages"]]
        success = sum(page["outcome"] == "success" for page in pages)
        raw = sum(page["raw"] for page in pages)
        relevant = _relevant(state)
        reason = state["termination"]
        incomplete = reason not in {"target_reached", "scope_exhausted", "round_limit"}
        if incomplete:
            outcome = "partial" if success else "unavailable"
        elif raw == 0:
            outcome = "zero_results"
        else:
            outcome = "target_met" if relevant >= plan.target else "shortfall"
        analysis = state.get("analysis_summary") or analysis_summary(state)
        warnings = [
            "Sampled postings only. Provider totals are query estimates and must not be added.",
            *analysis["coverage_warnings"],
            *state.get("warnings", []),
        ]
        conflicts = sum(
            bool(item["salary_conflict"]) for item in state.get("postings", {}).values()
        )
        if conflicts:
            warnings.append(f"{conflicts} unique postings contain conflicting salary observations.")
        summary: dict[str, object] = {
            "request": state["request"],
            "original_plan": state["plan"],
            "final_query": rounds[-1]["call"]["args"] if rounds else None,
            "rounds": rounds,
            "raw": raw,
            "rejected_rows": sum(page.get("rejected_rows", 0) for page in pages),
            "duplicates": sum(page["duplicates"] for page in pages),
            **analysis,
            "target": plan.target,
            "outcome": outcome,
            "termination": reason,
            "assumptions": plan.assumptions,
            "warnings": warnings,
            "http_requests": state.get("http_requests", 0),
            "selection_calls": state.get("selection_calls", 0),
        }
        if analysis["unique"] and not analysis["analysed"]:
            summary["analysis_error"] = ANALYSIS_ERROR
        return {
            "summary": summary,
            "pending_call": None,
            "search_requested": False,
            "trace": _trace(state, "summarize_search"),
        }

    def after_prepare(state: SearchState) -> Literal["choose_tool", "summarize_search"]:
        return "summarize_search" if state["termination"] else "choose_tool"

    def after_choice(state: SearchState) -> Literal["fetch_page", "summarize_search"]:
        return "summarize_search" if state["termination"] else "fetch_page"

    def after_fetch(state: SearchState) -> Literal["deduplicate", "summarize_search"]:
        return "summarize_search" if state["termination"] else "deduplicate"

    def after_eval(state: SearchState) -> Literal["next_page", "broaden", "summarize_search"]:
        return state["next_search_step"]

    graph.add_node("prepare_search", prepare_search)
    graph.add_node("choose_tool", choose_tool)
    graph.add_node("fetch_page", fetch_page)
    graph.add_node("deduplicate", deduplicate)
    graph.add_node("evaluate_relevance", evaluate)
    graph.add_node("next_page", next_page)
    graph.add_node("broaden", broaden)
    graph.add_node("summarize_search", summarize)
    graph.add_conditional_edges("prepare_search", after_prepare)
    graph.add_conditional_edges("choose_tool", after_choice)
    graph.add_conditional_edges("fetch_page", after_fetch)
    graph.add_edge("deduplicate", "prepare_analysis")
    graph.add_conditional_edges("evaluate_relevance", after_eval)
    graph.add_edge("next_page", "fetch_page")
    graph.add_edge("broaden", "choose_tool")
    graph.add_edge("summarize_search", "compute_metrics")


def _relevant(state: SearchState) -> int:
    return sum(
        row["status"] in {"validated", "partial"}
        and row["decision"] is not None
        and row["decision"]["relevance"] == "relevant"
        for row in state.get("analysis_rows", {}).values()
    )


def _last_round(state: SearchState) -> SearchRound:
    return state["search_history"][-1]


def _update_page(
    state: SearchState,
    *,
    duplicates: int | None = None,
    unique_added: int | None = None,
    relevant_cumulative: int | None = None,
) -> list[SearchRound]:
    last = _last_round(state)
    page = last["pages"][-1].copy()
    if duplicates is not None:
        page["duplicates"] = duplicates
    if unique_added is not None:
        page["unique_added"] = unique_added
    if relevant_cumulative is not None:
        page["relevant_cumulative"] = relevant_cumulative
    return [*state["search_history"][:-1], {**last, "pages": [*last["pages"][:-1], page]}]

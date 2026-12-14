"""Pure presentation state for live conversational research progress."""

from __future__ import annotations

from dataclasses import dataclass, field

from scout.runner import ProgressEvent

STAGE_LABELS: dict[str, str] = {
    "intake": "Understanding your hiring requirements…",
    "prepare_questions": "Identifying details to clarify…",
    "merge_answer": "Reviewing your clarification…",
    "prepare_plan": "Planning the market search…",
    "prepare_search": "Preparing the market search…",
    "choose_tool": "Preparing the job search…",
    "fetch_page": "Searching for matching job postings…",
    "deduplicate": "Removing duplicate listings…",
    "prepare_analysis": "Preparing job postings for analysis…",
    "analyse_batch": "Analysing job requirements and skills…",
    "validate_analysis": "Verifying skills and salary evidence…",
    "evaluate_relevance": "Checking which postings match your role…",
    "next_page": "Expanding the search for relevant postings…",
    "broaden": "Expanding the search for relevant postings…",
    "summarize_search": "Summarising the available market evidence…",
    "compute_metrics": "Calculating hiring and compensation insights…",
    "generate_brief": "Preparing your market brief…",
    "validate_brief": "Checking your report for accuracy…",
}

_DEFAULT_DETAIL = "Gathering and validating market evidence for your brief."
_ACTIVITY_TITLES: dict[str, tuple[str, str]] = {
    "intake": ("Understood hiring requirements", "Could not interpret hiring requirements"),
    "prepare_questions": (
        "Identified clarification questions",
        "Could not prepare clarification questions",
    ),
    "merge_answer": ("Reviewed your clarification", "Could not apply clarification"),
    "prepare_plan": ("Planned market search", "Could not prepare search plan"),
    "choose_tool": ("Prepared search query", "Could not prepare search query"),
    "fetch_page": ("Searched matching job postings", "Job search did not complete"),
    "deduplicate": ("Removed duplicate listings", "Deduplication did not complete"),
    "prepare_analysis": ("Prepared postings for analysis", "Analysis preparation did not complete"),
    "analyse_batch": ("Analysed job requirements and skills", "Batch analysis did not complete"),
    "validate_analysis": (
        "Verified skills and salary evidence",
        "Evidence verification did not complete",
    ),
    "evaluate_relevance": ("Checked role relevance", "Relevance check did not complete"),
    "next_page": ("Moved to next results page", "Could not advance results page"),
    "broaden": ("Expanded search scope", "Could not expand search scope"),
    "summarize_search": ("Summarised market evidence", "Search summary unavailable"),
    "compute_metrics": ("Calculated market insights", "Metrics calculation did not complete"),
    "generate_brief": ("Prepared market brief", "Market brief preparation stopped"),
    "validate_brief": ("Checked report accuracy", "Report validation did not complete"),
}


def format_elapsed(seconds: int) -> str:
    """Format elapsed seconds cleanly for display."""
    clamped = max(0, seconds)
    if clamped < 60:
        return f"{clamped}s"
    minutes, rem = divmod(clamped, 60)
    return f"{minutes}m {rem:02d}s"


def _stage_detail(event: ProgressEvent) -> str:
    if event.node == "fetch_page" and event.search_round and event.search_round > 1:
        return f"Running search round {event.search_round} within your approved scope."
    if event.node in {"prepare_analysis", "analyse_batch"}:
        if event.batch_total and event.batch_total > 1:
            completed = event.completed_batches or 0
            if event.phase == "finish" and completed >= event.batch_total:
                base = f"Completed {completed} of {event.batch_total} analysis batches"
            else:
                active = min(completed + 1, event.batch_total)
                base = f"Processing batch {active} of {event.batch_total}"
            if event.unique_total is not None:
                return f"{base} ({event.unique_total} unique postings)."
            return f"{base}."
        if event.batch_size:
            noun = "posting" if event.batch_size == 1 else "postings"
            return f"Reviewing {event.batch_size} {noun} for skills, role fit, and pay."
        if event.unique_total is not None:
            noun = "posting" if event.unique_total == 1 else "postings"
            return f"Preparing {event.unique_total} unique {noun} for analysis."
    if event.node in {
        "validate_analysis",
        "evaluate_relevance",
        "summarize_search",
        "compute_metrics",
        "generate_brief",
        "validate_brief",
    }:
        if event.relevant_total is not None and event.unique_total is not None:
            return (
                f"{event.relevant_total} matching of {event.unique_total} unique postings reviewed."
            )
        if event.unique_total is not None:
            noun = "posting" if event.unique_total == 1 else "postings"
            return f"{event.unique_total} unique {noun} collected."
    return _DEFAULT_DETAIL


def _activity_line(event: ProgressEvent) -> str | None:
    if event.node not in _ACTIVITY_TITLES:
        return None
    ok_label, fail_label = _ACTIVITY_TITLES[event.node]
    prefix = "!" if event.failed else "✓"
    label = fail_label if event.failed else ok_label
    parts: list[str] = []
    if (
        event.node in {"choose_tool", "fetch_page"}
        and event.search_round
        and event.search_round > 1
    ):
        parts.append(f"round {event.search_round}")
    if not event.failed:
        if event.node == "fetch_page" and event.fetched_count is not None:
            noun = "posting" if event.fetched_count == 1 else "postings"
            parts.append(f"{event.fetched_count} {noun}")
        elif event.node == "deduplicate" and event.unique_total is not None:
            parts.append(f"{event.unique_total} unique")
        elif event.node == "prepare_analysis" and event.batch_total:
            noun = "batch" if event.batch_total == 1 else "batches"
            parts.append(f"{event.batch_total} {noun}")
        elif event.node == "analyse_batch":
            if event.batch_total and event.batch_total > 1 and event.batch_index is not None:
                parts.append(f"batch {event.batch_index} of {event.batch_total}")
            if event.batch_size is not None:
                noun = "posting" if event.batch_size == 1 else "postings"
                parts.append(f"{event.batch_size} {noun}")
        elif event.node == "validate_analysis" and event.relevant_total is not None:
            parts.append(f"{event.relevant_total} matching")
    suffix = f" ({', '.join(parts)})" if parts else ""
    return f"{prefix} {label}{suffix}"


@dataclass
class ResearchProgressState:
    """Mutable view model updated synchronously as graph tasks start and finish."""

    label: str = "Understanding your hiring requirements…"
    detail: str = _DEFAULT_DETAIL
    elapsed_seconds: int = 0
    activity: list[str] = field(default_factory=list)
    failed: bool = False

    def apply(self, event: ProgressEvent, *, elapsed_seconds: int) -> None:
        self.elapsed_seconds = max(0, elapsed_seconds)
        if event.phase == "start":
            self.label = STAGE_LABELS.get(event.node, "Researching your hiring request…")
            self.detail = _stage_detail(event)
            self.failed = False
            return
        if event.interrupted:
            self.label = "Clarification needed before searching…"
            self.detail = "Preparing follow-up questions."
            return
        if event.failed:
            self.failed = True
        elif event.node in {
            "deduplicate",
            "prepare_analysis",
            "analyse_batch",
            "validate_analysis",
        }:
            self.detail = _stage_detail(event)
        if line := _activity_line(event):
            self.activity.append(line)

"""Verify the Phase 8 submission exports without loading credentials or calling providers."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
from datetime import datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Literal
from uuid import UUID

from scout.analysis_cli import replay_provenance
from scout.brief import MarketBrief
from scout.brief_export import render_markdown
from scout.intake import IntakeError
from scout.metrics import RECENT_DAYS, Confidence, confidence
from scout.runner import completed_brief, read_checkpoint, replay_brief

Sample = Literal["clear", "ambiguous"]
Profile = Literal["p8", "historical", "manchester"]
MARKETS: dict[Sample, tuple[str, str, str, str, str, str | None]] = {
    "clear": (
        "Data Analyst, London, United Kingdom, salary in GBP",
        "Data Analyst",
        "London",
        "GB",
        "GBP",
        None,
    ),
    "ambiguous": (
        "Engineer, Texas",
        "Software Engineer",
        "Austin",
        "US",
        "USD",
        "Software Engineer, Austin, Texas, USA",
    ),
}
HISTORICAL_MARKETS: dict[Sample, tuple[str, str, str, str, str, str | None]] = {
    "clear": ("Data Analyst, Bangalore", "Data Analyst", "Bangalore", "IN", "INR", None),
    "ambiguous": (
        "Engineer, Texas",
        "Software Engineer",
        "Austin",
        "US",
        "USD",
        "Software Engineer, Austin, Texas",
    ),
}
HISTORICAL_TIMES: dict[Sample, datetime] = {
    "clear": datetime.fromisoformat("2026-12-12T16:29:55.742419+00:00"),
    "ambiguous": datetime.fromisoformat("2026-12-12T16:30:24.579876+00:00"),
}
HISTORICAL_QUESTION_ID = "5ac60985-7f4e-420d-9521-d7530fd656e0"
HISTORICAL_QUESTIONS = (
    "What specific engineering discipline or role title are you looking for?",
    "Should the search cover the entire area you named or a specific city?",
)
MANCHESTER_REQUEST = "Engineer, Manchester, United Kingdom"
MANCHESTER_ANSWER = "Software Engineer, Manchester, United Kingdom. Report salaries in GBP."
MANCHESTER_QUESTION_ID = "4c81b635-76a9-4961-ab77-a9aaa32026d5"
MANCHESTER_QUESTIONS = (
    "Could you specify the engineering discipline "
    "(e.g., Software, Mechanical, Civil) for the role?",
)
MANCHESTER_TIME = datetime.fromisoformat("2026-12-13T13:14:39.805284+00:00")
MANCHESTER_EXPORT_SHA256 = {
    "brief.json": "57c8bbe39114eeb7f76102579647cfa3b482fce5867f164ca645b7b79211684e",
    "brief.md": "1b063d1b4653795f5a51b5abba4d1d65e434d21f09e770a2b17bc874a7bdccc0",
}
_LOW_CAPS = {
    "material source conflict",
    "conflicting compensation evidence",
    "one comparable salary",
    "fewer than five comparable salaries",
    "inadequate comparable search evidence",
}
_MEDIUM_CAPS = {
    "partial or incomplete analysis",
    "truncated snippets",
    "contextually inferred currency",
}
_PRIVATE = re.compile(
    r"(?i)\b(?:[a-z]:[\\/]|file:///)|/(?:home|Users|mnt)/|"
    r"\b(?:app_id|app_key|api_key|access_token|google_api_key|authorization)\s*[=:]|"
    r"\b(?:AIza[\w-]{30,}|gh[pousr]_[\w-]{30,}|github_pat_[\w-]{20,})|"
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----"
)
_URL = re.compile(r"(?i)(?:[a-z][a-z0-9+.-]*://|www\.)[^\s]+")
_RAW_FIELDS = {"description", "redirect_url", "salary_is_predicted", "pay_observations"}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _unique_object[T](pairs: list[tuple[str, T]]) -> dict[str, T]:
    result = dict(pairs)
    _require(len(result) == len(pairs), "Duplicate JSON key")
    _require(not _RAW_FIELDS & result.keys(), "Raw provider fields are prohibited")
    return result


def _public_text(raw: str, source_url: str | None = None) -> None:
    text = raw.replace("\\\\", "\\")
    if source_url:
        text = text.replace(source_url, "")
    _require(not (_PRIVATE.search(text) or _URL.search(text)), "Private content or unexpected URL")


def _check_confidence(record: Confidence, support: int) -> None:
    medium = tuple(cap for cap in record.caps if cap in _MEDIUM_CAPS)
    low = tuple(cap for cap in record.caps if cap in _LOW_CAPS)
    expected = confidence(
        support, record.usable_n, record.applicable_n, medium_caps=medium, low_caps=low
    )
    _require(expected.model_dump() == record.model_dump(), "Inconsistent confidence")


def _check_findings(brief: MarketBrief, currency: str) -> None:
    facts = {fact.id: fact for fact in brief.insights}
    evidence = {key: set(ids) for key, ids in brief.evidence_index.items()}

    def members(key: str, field: Literal["support", "eligible", "usable", "numerator"]) -> set[str]:
        fact = facts[key]
        ref = {
            "support": fact.support_key,
            "eligible": fact.eligible_key,
            "usable": fact.usable_key,
            "numerator": fact.numerator_key,
        }[field]
        if ref is None:
            raise ValueError(f"{key} lacks {field} evidence")
        return evidence[ref]

    relevant = members("relevant", "support")
    dated = members("date_coverage", "numerator")
    employers = members("employer_coverage", "numerator")
    employer_count = facts["distinct_employers"].value
    skills = members("skill_evidence", "numerator")
    _require(members("recency", "eligible") == dated, "Recency denominator disagrees with dates")
    _require(members("distinct_employers", "support") == employers, "Employer coverage mismatch")
    _require(
        employer_count is not None
        and employer_count == int(employer_count)
        and int(bool(employers)) <= employer_count <= len(employers),
        "Distinct employer count disagrees with coverage",
    )
    geography = [
        members(f"relevant_geo_{category}", "support")
        for category in ("local", "multi_location", "eligible_remote", "unresolved")
    ]
    _require(
        set().union(*geography) == relevant and sum(map(len, geography)) == len(relevant),
        "Geographic categories must partition the relevant postings",
    )
    observed_employers: set[str] = set()
    for fact in brief.insights:
        _check_confidence(fact.confidence, fact.support_n)
        if fact.id not in {"relevant", "recency"}:
            _require(members(fact.id, "eligible") == relevant, "Fact denominator is out of scope")
        if fact.metric == "skill":
            support = members(fact.id, "support")
            _require(
                support == members(fact.id, "numerator") and support <= skills,
                "Skill count disagrees with coverage",
            )
        if fact.metric == "employer":
            support = members(fact.id, "support")
            _require(
                bool(support) and support <= employers and support.isdisjoint(observed_employers),
                "Employer counts overlap or exceed coverage",
            )
            observed_employers.update(support)

    _check_confidence(brief.outlook.confidence, len(dated & employers))
    _require(
        brief.outlook.confidence.usable_n == len(dated & employers)
        and brief.outlook.confidence.applicable_n == len(relevant),
        "Outlook confidence disagrees with date and employer coverage",
    )
    _require(
        not brief.outlook.reason.startswith("Insufficient evidence")
        or (brief.outlook.label == "Competitive" and brief.outlook.confidence.level == "Low"),
        "Insufficient evidence requires a low-confidence outlook",
    )
    disclosed = members("advertised_pay", "support")
    strict = members("strict_comparable", "support")
    contextual = members("contextual_comparable", "support")
    _require(
        strict <= contextual <= disclosed <= relevant
        and disclosed == members("disclosure", "numerator"),
        "Comparable pay must be backed by disclosed pay",
    )
    salary = brief.recommendations.salary
    _require(salary.currency == currency, "Unexpected pay currency")
    for basis, ids in (("strict", strict), ("contextual", contextual)):
        _require(
            members(f"{basis}_coverage", "numerator") == ids, "Comparable pay coverage mismatch"
        )
        stats = tuple(
            suffix
            for suffix in ("observation", "p25", "median", "p75")
            if f"{basis}_{suffix}" in facts
        )
        expected = ("p25", "median", "p75") if len(ids) > 1 else ("observation",) if ids else ()
        _require(stats == expected, "Salary statistics disagree with comparable sample size")
        prior = Decimal(0)
        for suffix in stats:
            fact = facts[f"{basis}_{suffix}"]
            _require(
                fact.value is not None
                and 0 < fact.value
                and prior <= fact.value
                and fact.unit == f"{currency}/year"
                and members(fact.id, "support") == ids,
                "Salary statistic or quartile order is inconsistent",
            )
            if fact.value is not None:
                prior = fact.value
    next_action = (
        "Use the observed middle 50% as a starting range. Confirm level and pay basis."
        if salary.band
        else "Collect local ranges with explicit currency, pay period and seniority."
    )
    _require(salary.next_action == next_action, "Salary recommendation contradicts its band")


def validate_sample(directory: Path, market: Sample, profile: Profile = "p8") -> MarketBrief:
    answer: str | None
    if profile == "manchester":
        _require(market == "ambiguous", "The Manchester profile is only valid for ambiguous")
        request, role, city, country, currency, answer = (
            MANCHESTER_REQUEST,
            "Software Engineer",
            "Manchester",
            "GB",
            "GBP",
            MANCHESTER_ANSWER,
        )
    else:
        markets = HISTORICAL_MARKETS if profile == "historical" else MARKETS
        request, role, city, country, currency, answer = markets[market]
    raw = (directory / "brief.json").read_text(encoding="utf-8")
    questions = (directory / "questions.json").read_text(encoding="utf-8")
    markdown = (directory / "brief.md").read_text(encoding="utf-8")
    json.loads(raw, object_pairs_hook=_unique_object)
    brief = MarketBrief.model_validate_json(raw)
    _require(brief.source.name == "The Adzuna API", "The sample must attribute Adzuna")
    _public_text(raw, brief.source.url)
    _public_text(questions)
    _require(markdown == render_markdown(brief), "Markdown differs from canonical rendering")
    notes = brief.run_notes
    _require(
        notes.original_request == request
        and brief.role.casefold() == role.casefold()
        and brief.country == country
        and brief.geographic_scope == notes.geographic_scope == "city"
        and bool(
            brief.location and brief.location.split(",")[0].strip().casefold() == city.casefold()
        ),
        "Unexpected request or market scope",
    )
    history = [entry.model_dump(mode="json") for entry in notes.clarifications]
    _require(
        json.loads(questions, object_pairs_hook=_unique_object) == history,
        "Question history mismatch",
    )
    _require(
        (not history and notes.clarification_status == "none_needed")
        if answer is None
        else (
            len(notes.clarifications) == 1
            and notes.clarifications[0].answer == answer
            and bool(notes.clarifications[0].questions)
            and all(question.strip() for question in notes.clarifications[0].questions)
            and str(UUID(notes.clarifications[0].question_id))
            == notes.clarifications[0].question_id
        ),
        "Unexpected clarification route",
    )
    if profile == "historical":
        _require(
            brief.reporting_period.as_of == HISTORICAL_TIMES[market]
            and notes.generation_mode == "offline",
            "Unexpected historical reference time or generation mode",
        )
        if market == "ambiguous":
            entry = notes.clarifications[0]
            _require(
                entry.question_id == HISTORICAL_QUESTION_ID
                and entry.questions == HISTORICAL_QUESTIONS,
                "Historical questions differ from the pinned clarification",
            )
    if profile == "manchester":
        entry = notes.clarifications[0]
        _require(
            entry.question_id == MANCHESTER_QUESTION_ID
            and entry.questions == MANCHESTER_QUESTIONS
            and brief.reporting_period.as_of == MANCHESTER_TIME
            and brief.reporting_period.requested_days == 30
            and notes.generation_mode == "gemini"
            and brief.recommendations.salary.currency == "GBP",
            "Manchester run provenance differs from the pinned research",
        )
        query = notes.queries[0]
        page = query.pages[0]
        _require(
            (query.title, query.location, query.country, query.geographic_scope, query.window_days)
            == ("Software Engineer", "Manchester", "gb", "city", 30)
            and (page.provider_total, page.fetched, page.duplicates, page.outcome)
            == (186, 50, 1, "success")
            and (
                notes.counts.fetched,
                notes.counts.unique,
                notes.counts.relevant,
                notes.counts.uncertain,
                notes.counts.irrelevant,
                notes.counts.failed,
                notes.counts.partial,
            )
            == (50, 49, 45, 1, 3, 0, 20),
            "Manchester search accounting differs from the pinned research",
        )
        for name, expected in MANCHESTER_EXPORT_SHA256.items():
            digest = hashlib.sha256((directory / name).read_bytes().replace(b"\r\n", b"\n"))
            _require(digest.hexdigest() == expected, "Manchester export digest differs from review")
    pages = [page for query in notes.queries for page in query.pages]
    successful = [page for page in pages if page.outcome == "success"]
    _require(
        1 <= len(pages) <= 3
        and bool(successful)
        and all(
            query.country.lower() == country.lower()
            and query.geographic_scope == "city"
            and query.location == brief.location
            for query in notes.queries
        )
        and len({query.number for query in notes.queries}) == len(notes.queries)
        and all(
            len({page.page for page in query.pages}) == len(query.pages) for query in notes.queries
        ),
        "Invalid live query scope or pages",
    )
    counts = notes.counts
    _require(
        counts.fetched == sum(page.fetched for page in successful)
        and counts.rejected == sum(page.rejected for page in pages)
        and counts.duplicate == sum(page.duplicates for page in successful)
        and counts.unique
        == sum(page.fetched - page.rejected - page.duplicates for page in successful)
        and all(page.rejected + page.duplicates <= page.fetched for page in pages),
        "Run counts disagree with page accounting",
    )
    ids = {key for group in brief.evidence_index.values() for key in group}
    _require(
        bool(ids) and all(re.fullmatch(rf"adzuna:{country.lower()}:[\w-]+", key) for key in ids),
        "Unexpected posting identifiers",
    )
    as_of = brief.reporting_period.as_of
    _require(
        as_of is not None and notes.recency_cutoff == as_of - timedelta(days=RECENT_DAYS),
        "Recency cutoff differs from the frozen search time",
    )
    _check_findings(brief, currency)
    return brief


def verify_checkpoint(brief: MarketBrief, path: Path, thread: str, profile: Profile = "p8") -> None:
    state = read_checkpoint(path, thread)
    if profile == "historical":
        _require(
            state.get("source_provenance") in (None, "adzuna")
            and bool(
                state.get("postings") and state.get("analysis_rows") and state.get("search_history")
            ),
            "Checkpoint lacks historical search and analysis evidence",
        )
    else:
        _require(state.get("source_provenance") == "adzuna", "Checkpoint lacks Adzuna provenance")
    metadata = replay_provenance(state)
    _require(
        metadata.get("history")
        == [entry.model_dump(mode="json") for entry in brief.run_notes.clarifications],
        "Checkpoint clarification differs from export",
    )
    if profile == "historical":
        replayed, calls = replay_brief({**state, **metadata})
        _require(
            not calls and replayed.source.name == "The Adzuna API",
            "Historical replay lacks corroborated Adzuna provenance",
        )
    else:
        replayed = completed_brief(state)
    _require(replayed == brief, "Sample differs from checkpoint replay")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, default=Path("samples"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--clear-checkpoint", type=Path)
    parser.add_argument("--ambiguous-checkpoint", type=Path)
    parser.add_argument("--clear-thread")
    parser.add_argument("--ambiguous-thread")
    parser.add_argument("--clear-profile", choices=("p8", "historical"), default="p8")
    parser.add_argument(
        "--ambiguous-profile", choices=("p8", "historical", "manchester"), default="p8"
    )
    args = parser.parse_args()
    if args.checkpoint and (args.clear_checkpoint or args.ambiguous_checkpoint):
        parser.error("Use a shared checkpoint or market-specific checkpoints.")
    for market in MARKETS:
        path = args.checkpoint or getattr(args, f"{market}_checkpoint")
        thread = getattr(args, f"{market}_thread")
        profile = getattr(args, f"{market}_profile")
        if bool(path) != bool(thread):
            parser.error(f"Specify the checkpoint and thread ID for {market} together.")
        try:
            brief = validate_sample(args.samples / market, market, profile)
            if path:
                verify_checkpoint(brief, path, thread, profile)
        except (IntakeError, ValueError, OSError, sqlite3.Error):
            print(f"{market}: sample validation failed. Inspect the files locally for details.")
            return 1
        print(
            f"{market} ({profile}): public checks passed"
            + (", including checkpoint replay" if thread else "")
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

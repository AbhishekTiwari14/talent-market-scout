"""Deterministic, evidence-indexed market metrics for a completed sample."""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import TYPE_CHECKING, Annotated, Literal, NamedTuple

from pydantic import AwareDatetime, Field, model_validator

from scout.adzuna import SearchArgs
from scout.analysis import ANALYSIS_ERROR, compact, make_scope
from scout.compensation import MARKET_CURRENCIES, PayEvidence, compensation, percentile
from scout.evidence import (
    AnalysisScope,
    Assessment,
    Decision,
    PostingInput,
    Skill,
    multi_location_evidence,
)
from scout.intake import IntakeError, Schema, SearchPlan
from scout.postings import Origin, StoredPosting, matches, normalized, safe_url

if TYPE_CHECKING:
    from scout.graph import IntakeState

HIGH_N, HIGH_COVERAGE = 30, Decimal("0.8")
MEDIUM_N, MEDIUM_COVERAGE = 10, Decimal("0.5")
MIN_BAND = 5
RECENT_DAYS, OUTLOOK_WINDOW = 7, 30
HARD_RECENCY, HARD_EMPLOYERS = Decimal("0.5"), 10
FAVOURABLE_RECENCY, FAVOURABLE_EMPLOYERS = Decimal("0.15"), 4
SAMPLE = "Observed advertisements can cover multiple vacancies or overlap across queries."
SNIPPETS = "Description snippets are partial. An unmentioned skill has unknown status."
PROXY = "Demand-pressure proxy from ads. Candidate supply and time-to-hire are unmeasured."
PAY = "Advertised comparable pay only. Coverage and currency affect the observed distribution."
INFERRED = "Includes contextual currency inference from explicit work and pay scope."
UNKNOWN = {"", "unknown", "confidential", "undisclosed", "n a", "na", "not disclosed"}
_LEGAL = re.compile(r"\s+(?:incorporated|inc|corporation|corp|ltd|limited|llc|llp|pvt ltd)$")
_SENIORITY = re.compile(
    r"\b(?:senior|sr|junior|jr|lead|principal|staff|intern|entry level|director|manager)\b"
)
_LEVELS = {"sr": "senior", "jr": "junior"}
Count = Annotated[int, Field(ge=0)]
ConfidenceLevel = Literal["Low", "Medium", "High"]
GeographicClass = Literal["local", "multi_location", "eligible_remote", "unresolved", "mismatch"]
DateStatus = Literal["valid", "missing", "malformed", "future"]
PostingStatus = Literal["relevant", "irrelevant", "uncertain", "failed"]


class Confidence(Schema):
    level: ConfidenceLevel
    usable_n: Count
    applicable_n: Count
    explanation: str
    caps: tuple[str, ...] = ()


class MarketFact(Schema):
    id: str
    metric: str
    label: str
    value: Decimal | None
    unit: str
    support_key: str
    eligible_key: str
    support_n: Count
    denominator_n: Count
    numerator_n: Count | None = None
    numerator_key: str | None = None
    numeric_denominator_fact: str | None = None
    usable_key: str
    applicable_key: str
    confidence: Confidence
    caveats: tuple[str, ...] = ()
    source_keys: tuple[str, ...] = ()


class PostingEvidence(Schema):
    status: PostingStatus
    partial: bool
    conflicting_source: bool
    reasons: tuple[str, ...]
    title: str
    title_compatible: bool
    employer: str | None
    created: AwareDatetime | None
    date_status: DateStatus
    malformed_date: str | None = None
    geography: GeographicClass
    geographic_evidence: Assessment | None
    skills: tuple[Skill, ...]
    pay: PayEvidence
    origins: tuple[Origin, ...]


class PageEvidence(Schema):
    page: Annotated[int, Field(gt=0)]
    provider_total: Count | None
    raw: Count
    duplicates: Count
    outcome: str
    page_size: Annotated[int, Field(ge=1, le=50)] | None = None
    rejected_rows: Count = 0

    @model_validator(mode="after")
    def valid_counts(self) -> PageEvidence:
        if self.duplicates + self.rejected_rows > self.raw:
            raise ValueError("Duplicates and rejected rows exceed fetched postings")
        return self


class QueryEvidence(Schema):
    number: Annotated[int, Field(gt=0)]
    change: str
    args: SearchArgs
    pages: tuple[PageEvidence, ...]


class MarketEvidence(Schema):
    plan: SearchPlan
    as_of: AwareDatetime | None
    postings: dict[str, PostingEvidence]
    queries: tuple[QueryEvidence, ...]
    termination: str | None
    search_outcome: str | None
    warnings: tuple[str, ...] = ()

    @model_validator(mode="after")
    def consistent(self) -> MarketEvidence:
        if len({query.number for query in self.queries}) != len(self.queries):
            raise ValueError("Duplicate query numbers")
        for query in self.queries:
            if len({page.page for page in query.pages}) != len(query.pages):
                raise ValueError("Duplicate page numbers in query")
        successful = [
            page for query in self.queries for page in query.pages if page.outcome == "success"
        ]
        if successful and sum(
            page.raw - page.duplicates - page.rejected_rows for page in successful
        ) != len(self.postings):
            raise ValueError("Fetched rows less duplicates must match the unique posting pool")
        if self.search_outcome == "unavailable" and successful:
            raise ValueError("An unavailable search cannot have a successful page")
        scope = make_scope(self.plan)
        for row in self.postings.values():
            if row.geography == "multi_location":
                assessment = row.geographic_evidence
                if (
                    not assessment
                    or not assessment.evidence
                    or multi_location_evidence(assessment, assessment.evidence.quote, scope)
                    != assessment.evidence
                ):
                    raise ValueError(
                        "Multi-location classification requires its work-location span"
                    )
            if row.date_status == "malformed" and (
                row.malformed_date is None
                or _date(row.malformed_date, self.as_of)[1] != "malformed"
            ):
                raise ValueError("Malformed date evidence must preserve the unparseable input")
            if row.created is None:
                if row.date_status not in {"missing", "malformed"}:
                    raise ValueError("Valid and future dates require a timestamp")
            elif _date(row.created, self.as_of)[1] != row.date_status:
                raise ValueError("Date classification disagrees with the frozen clock")
            if row.status != "relevant" and row.pay.annual_amount is not None:
                raise ValueError("Excluded postings cannot contribute comparable compensation")
            if len({skill.name.casefold() for skill in row.skills}) != len(row.skills):
                raise ValueError("Canonical skills must be unique within each posting")
        return self


class CompensationView(Schema):
    currency: str | None
    period: Literal["year"] = "year"
    comparable_count_fact: str
    coverage_fact: str
    statistics: tuple[str, ...]
    band: tuple[Decimal, Decimal] | None = None
    reason: str


class CompensationResult(Schema):
    relevant_count_fact: str = "relevant"
    disclosure_count_fact: str = "advertised_pay"
    disclosure_rate_fact: str = "disclosure"
    strict: CompensationView
    contextual: CompensationView


class TitleSuggestion(Schema):
    title: str
    origin: Literal["observed", "canonical"]
    reason: str
    fact_id: str | None = None


class Outlook(Schema):
    label: Literal["Favourable", "Competitive", "Hard to fill"]
    reason: str
    facts: tuple[str, ...]
    confidence: Confidence
    limitations: tuple[str, ...]


class Findings(Schema):
    facts: dict[str, MarketFact]
    evidence_index: dict[str, tuple[str, ...]]
    compensation: CompensationResult
    employers: tuple[str, ...]
    skills: tuple[str, ...]
    titles: tuple[str, ...]
    suggested_title: TitleSuggestion
    search_completeness: Literal["complete", "capped", "partial", "unavailable", "unknown"]
    target_achieved: bool
    recency_cutoff: AwareDatetime | None
    outlook: Outlook | None
    retryable_error: str | None = None
    limitations: tuple[str, ...]


class MarketMetrics(Schema):
    schema_version: Literal["5.1"] = "5.1"
    source: Literal["The Adzuna API"] = "The Adzuna API"
    source_url: Literal["https://www.adzuna.co.uk/"] = "https://www.adzuna.co.uk/"
    evidence: MarketEvidence
    findings: Findings

    @model_validator(mode="after")
    def supported_findings(self) -> MarketMetrics:
        # Recalculate on import to detect fabricated IDs, numerators, statistics or decisions.
        if self.findings != _derive(self.evidence):
            raise ValueError("Market findings do not match their source evidence")
        return self


def confidence(
    support_n: int,
    usable_n: int,
    applicable_n: int,
    *,
    medium_caps: tuple[str, ...] = (),
    low_caps: tuple[str, ...] = (),
) -> Confidence:
    coverage = Decimal(usable_n) / applicable_n if applicable_n else Decimal(0)
    level: ConfidenceLevel = "Low"
    if support_n >= HIGH_N and coverage >= HIGH_COVERAGE:
        level = "High"
    elif support_n >= MEDIUM_N and coverage >= MEDIUM_COVERAGE:
        level = "Medium"
    if low_caps:
        level = "Low"
    elif medium_caps and level == "High":
        level = "Medium"
    caps = (*medium_caps, *low_caps)
    coverage_text = f"{usable_n}/{applicable_n}" if applicable_n else "unavailable"
    explanation = f"{support_n} supporting postings. Usable evidence coverage {coverage_text}."
    if caps:
        explanation += f" Confidence limits apply for {', '.join(caps)}."
    return Confidence(
        level=level,
        usable_n=usable_n,
        applicable_n=applicable_n,
        explanation=explanation,
        caps=caps,
    )


def _date(
    value: datetime | str | None, as_of: datetime | None
) -> tuple[datetime | None, DateStatus]:
    if value is None:
        return None, "missing"
    try:
        timestamp = value if isinstance(value, datetime) else datetime.fromisoformat(value)
        timestamp = timestamp.replace(tzinfo=UTC) if timestamp.tzinfo is None else timestamp
        timestamp = timestamp.astimezone(UTC)
    except (ValueError, OverflowError):
        return None, "malformed"
    return timestamp, "future" if as_of and timestamp > as_of else "valid"


def _geography(
    decision: Decision | None, scope: AnalysisScope, description: str
) -> tuple[GeographicClass, Assessment | None]:
    if not decision or decision.geography.verdict == "unknown":
        return "unresolved", decision.geography if decision else None
    assessment = decision.geography
    if decision.geography.verdict == "mismatch":
        return "mismatch", assessment
    evidence = assessment.evidence
    if not evidence:
        return "unresolved", assessment
    if decision.remote_eligible:
        city = (scope.location or "").partition(",")[0]
        if scope.geographic_scope == "city" and matches(city, evidence.quote):
            return "local", assessment
        return "eligible_remote", assessment
    if spread := multi_location_evidence(assessment, description, scope):
        return "multi_location", Assessment(verdict="match", evidence=spread)
    return ("local" if scope.geographic_scope != "country" else "unresolved"), assessment


def _check_spans(decision: Decision, source: PostingInput) -> None:
    assessments = [
        decision.role,
        decision.geography,
        decision.seniority,
        decision.work_arrangement,
        *decision.constraints,
    ]
    spans = [a.evidence for a in assessments if a.evidence]
    spans.extend(skill.evidence for skill in decision.skills)
    if any(
        not span.quote.strip() or span.quote not in getattr(source, span.source) for span in spans
    ):
        raise ValueError("Analysis evidence span is absent from the stored posting")
    if decision.salary and decision.salary.quote not in source.description:
        raise ValueError("Salary evidence span is absent from the stored posting")


def _title_matches(title: str, plan: SearchPlan, decision: Decision) -> bool:
    if not any(matches(candidate, title) for candidate in (plan.role, *plan.title_variants)):
        return False
    if not plan.seniority:
        return True
    target = normalized(plan.seniority)
    target = _LEVELS.get(target, target)
    levels = {_LEVELS.get(word, word) for word in _SENIORITY.findall(normalized(title))}
    return decision.seniority.verdict == "match" and (
        (not levels or target in levels) and (matches(target, title) or target in levels)
    )


def _reporting_currency(evidence: MarketEvidence) -> str | None:
    return evidence.plan.currency or MARKET_CURRENCIES.get(evidence.plan.country)


def _observations(state: IntakeState) -> MarketEvidence:
    plan = SearchPlan.model_validate(state["plan"])
    scope = make_scope(plan)
    as_of = _date(state.get("as_of"), None)[0]
    postings = state.get("postings", {})
    rows = state.get("analysis_rows", {})
    if rows.keys() - postings.keys():
        raise ValueError("Analysis rows must reference stored postings")
    evidence = {}
    for key, stored in sorted(postings.items()):
        item = StoredPosting.model_validate(stored)
        row = rows.get(key)
        decision = None
        source = compact(key, stored)
        if row and row["status"] in {"validated", "partial"}:
            decision = Decision.model_validate(row["decision"])
            if decision.posting_id != key:
                raise ValueError("Analysis decision references another posting")
            _check_spans(decision, source)
        post = item.posting
        date, date_status = _date(post.created, as_of)
        title = " ".join(post.title.split())
        raw_employer = post.company.display_name if post.company else None
        employer = " ".join(raw_employer.split()) if raw_employer else None
        origins = [
            origin.model_copy(update={"url": safe_url(origin.url)}) for origin in item.origins
        ]
        geography, geographic_evidence = _geography(decision, scope, source.description)
        evidence[key] = PostingEvidence(
            status=decision.relevance if decision else "failed",
            partial=bool(row and row["status"] == "partial"),
            conflicting_source=bool(row and row["status"] == "conflict")
            or item.analysis_source_changed,
            reasons=tuple(
                sorted(
                    set(
                        (row["issues"] if row else ["analysis_missing"])
                        + (decision.reasons if decision else [])
                    )
                )
            ),
            title=title,
            title_compatible=bool(decision and _title_matches(title, plan, decision)),
            employer=employer if employer and normalized(employer) not in UNKNOWN else None,
            created=date,
            date_status=date_status,
            malformed_date=post.created
            if date_status == "malformed" and isinstance(post.created, str)
            else None,
            geography=geography,
            geographic_evidence=geographic_evidence,
            skills=tuple(sorted(decision.skills, key=lambda skill: skill.name)) if decision else (),
            pay=compensation(item, decision, plan.currency or MARKET_CURRENCIES.get(plan.country)),
            origins=tuple(sorted(origins, key=lambda origin: origin.model_dump_json())),
        )
    return MarketEvidence(
        plan=plan,
        as_of=as_of,
        postings=evidence,
        queries=tuple(
            QueryEvidence(
                number=query["number"],
                change=query["change"],
                args=SearchArgs.model_validate(query["call"]["args"]),
                pages=tuple(
                    PageEvidence(
                        page=page["page"],
                        provider_total=page.get("provider_total"),
                        raw=page["raw"],
                        duplicates=page["duplicates"],
                        outcome=page["outcome"],
                        page_size=page.get("page_size"),
                        rejected_rows=page.get("rejected_rows", 0),
                    )
                    for page in sorted(query["pages"], key=lambda page: page["page"])
                ),
            )
            for query in sorted(state.get("search_history", []), key=lambda query: query["number"])
        ),
        termination=state.get("termination") or None,
        search_outcome=str(state["summary"]["outcome"]) if state.get("summary") else None,
        warnings=tuple(sorted(set(state.get("warnings", [])))),
    )


def compute_metrics(state: IntakeState) -> MarketMetrics:
    """Compute final metrics from checkpointed evidence without external dependencies."""
    evidence = _observations(state)
    return MarketMetrics(evidence=evidence, findings=_derive(evidence))


def inspect_metrics(state: IntakeState) -> MarketMetrics:
    if state.get("search_requested") or not ("summary" in state or "analysis_summary" in state):
        raise IntakeError("This thread has no completed search or standalone posting analysis")
    result = compute_metrics(state)
    cached = state.get("metrics")
    # Findings from v5.0 used different coverage, pay and geography rules.
    # Rebuild from the retained posting decisions and source text in memory.
    if cached is None or cached.get("schema_version") == "5.0":
        return result
    if MarketMetrics.model_validate(cached) != result:
        raise ValueError("Cached metrics do not match the checkpoint evidence")
    return result


def _completeness(
    evidence: MarketEvidence,
) -> Literal["complete", "capped", "partial", "unavailable", "unknown"]:
    if evidence.search_outcome == "unavailable":
        return "unavailable"
    if not evidence.queries:
        return "unknown"
    incomplete = False
    capped = False
    provider_ids: dict[int, set[tuple[str, str]]] = defaultdict(set)
    for posting in evidence.postings.values():
        for origin in posting.origins:
            provider_ids[origin.round].add((origin.country, origin.provider_id))
    for query in evidence.queries:
        pages = query.pages
        if not pages or any(page.outcome != "success" or page.rejected_rows for page in pages):
            return "partial"
        totals = {page.provider_total for page in pages}
        fetched = sum(page.raw for page in pages)
        total = next(iter(totals)) if len(totals) == 1 else None
        if (
            total is None
            or fetched > total
            or [page.page for page in pages] != list(range(1, len(pages) + 1))
            or any(page.page_size and page.raw > page.page_size for page in pages)
            or any(page.page_size and page.raw != page.page_size for page in pages[:-1])
            or (len(pages) > 1 and not pages[-1].raw and fetched == total)
        ):
            incomplete = True
        elif fetched < total:
            capped = True
        elif len(provider_ids[query.number]) != total:
            incomplete = True
    if evidence.termination == "tool_validation_failed":
        return "partial"
    return "unknown" if incomplete else "capped" if capped else "complete"


class _Facts:
    def __init__(self, partial: bool, conflicting: bool) -> None:
        self.index: dict[str, tuple[str, ...]] = {}
        self.facts: dict[str, MarketFact] = {}
        self.partial = partial
        self.conflicting = conflicting

    def key(self, ids: set[str]) -> str:
        items = tuple(sorted(ids))
        key = hashlib.sha256(json.dumps(items).encode()).hexdigest()
        self.index[key] = items
        return key

    def add(
        self,
        id_: str,
        label: str,
        support: set[str],
        eligible: set[str],
        *,
        metric: str | None = None,
        unit: str = "postings",
        value: Decimal | int | None = None,
        rate: set[str] | None = None,
        usable: set[str] | None = None,
        medium: tuple[str, ...] = (),
        low: tuple[str, ...] = (),
        caveats: tuple[str, ...] = (),
        applicable: set[str] | None = None,
        sources: tuple[str, ...] = (),
        numeric_denominator_fact: str | None = None,
    ) -> str:
        used = eligible if usable is None else usable
        assessed = eligible if applicable is None else applicable
        if (
            not support <= eligible
            or not used <= assessed
            or (rate is not None and not rate <= eligible)
        ):
            raise ValueError("Fact evidence must be a subset of eligible postings")
        if id_ in self.facts:
            raise ValueError("Duplicate market fact ID")
        if self.partial:
            medium = (*medium, "partial or incomplete analysis")
        if self.conflicting:
            low = (*low, "material source conflict")
        numerator = len(rate) if rate is not None else None
        if rate is not None:
            denominator: Decimal | int | None = len(eligible)
            if numeric_denominator_fact:
                denominator = self.facts[numeric_denominator_fact].value
            unit = "target share" if numeric_denominator_fact else "share"
            value = Decimal(numerator or 0) / denominator if denominator else None
        elif value is None and unit == "postings":
            value = len(support)
        self.facts[id_] = MarketFact(
            id=id_,
            metric=metric or id_,
            label=label,
            value=Decimal(value) if value is not None else None,
            unit=unit,
            support_key=self.key(support),
            eligible_key=self.key(eligible),
            support_n=len(support),
            denominator_n=len(eligible),
            numerator_n=numerator,
            numerator_key=self.key(rate) if rate is not None else None,
            numeric_denominator_fact=numeric_denominator_fact,
            usable_key=self.key(used),
            applicable_key=self.key(assessed),
            confidence=confidence(
                len(support), len(used), len(assessed), medium_caps=medium, low_caps=low
            ),
            caveats=caveats,
            source_keys=sources,
        )
        return id_

    def rank(
        self,
        prefix: str,
        groups: dict[str, set[str]],
        labels: dict[str, set[str]],
        relevant: set[str],
        usable: set[str],
        *,
        shares: bool = False,
        caveats: tuple[str, ...] = (),
    ) -> tuple[str, ...]:
        return tuple(
            self.add(
                f"{prefix}:{hashlib.sha256(key.encode()).hexdigest()[:16]}",
                min(labels[key], key=lambda title: (len(title), title.casefold(), title)),
                groups[key],
                relevant,
                metric=prefix,
                usable=usable,
                rate=groups[key] if shares else None,
                medium=("truncated snippets",) if shares else (),
                caveats=caveats,
            )
            for key in sorted(groups, key=lambda key: (-len(groups[key]), key))
        )


def _outlook(
    evidence: MarketEvidence,
    completeness: str,
    facts: _Facts,
    covered: set[str],
    relevant: set[str],
    recent: set[str],
    dated: set[str],
    employers: int,
    employer_ids: set[str],
    limitations: tuple[str, ...],
    all_failed: bool,
) -> Outlook | None:
    if completeness == "unavailable" or all_failed:
        return None
    support = ("relevant", "recency", "date_coverage", "employer_coverage", "distinct_employers")
    comparable = (
        evidence.as_of is not None
        and evidence.plan.window_days == OUTLOOK_WINDOW
        and bool(evidence.queries)
        and all(query.args.max_days_old == OUTLOOK_WINDOW for query in evidence.queries)
        and completeness == "complete"
    )
    adequate = (
        len(relevant) >= HIGH_N
        and len(dated) >= len(relevant) * HIGH_COVERAGE
        and len(employer_ids) >= len(relevant) * HIGH_COVERAGE
    )
    label: Literal["Favourable", "Competitive", "Hard to fill"] = "Competitive"
    if not (comparable and adequate):
        reason = (
            "Insufficient evidence to assess competition "
            f"({len(relevant)} relevant, {len(dated)} dated, {employers} employers, "
            f"search coverage {completeness})."
        )
        decision = confidence(
            len(covered),
            len(covered),
            len(relevant),
            low_caps=("inadequate comparable search evidence",),
        )
    else:
        share = Decimal(len(recent)) / len(dated)
        if share >= HARD_RECENCY and employers >= HARD_EMPLOYERS:
            label = "Hard to fill"
        elif share <= FAVOURABLE_RECENCY and employers <= FAVOURABLE_EMPLOYERS:
            label = "Favourable"
        reason = (
            f"{len(recent)} of {len(dated)} dated ads were posted in the last seven days "
            f"and {employers} distinct employers advertised in the observed sample."
        )
        decision = confidence(
            len(covered),
            len(covered),
            len(relevant),
            medium_caps=("partial or incomplete analysis",) if facts.partial else (),
            low_caps=("material source conflict",) if facts.conflicting else (),
        )
    return Outlook(
        label=label,
        reason=reason,
        facts=support,
        confidence=decision,
        limitations=(PROXY, *limitations),
    )


def _compensation(
    evidence: MarketEvidence, facts: _Facts, relevant: set[str]
) -> CompensationResult:
    currency = _reporting_currency(evidence)
    pay = {key: evidence.postings[key].pay for key in relevant}
    disclosed = {key for key, row in pay.items() if row.advertised is not None}
    context = {key for key, row in pay.items() if row.annual_amount is not None}
    strict = {key for key in context if pay[key].strict_verified and not pay[key].inferred_currency}
    if not strict <= context <= disclosed <= relevant or any(
        pay[key].effective_currency != currency for key in context
    ):
        raise ValueError("Comparable compensation must be disclosed in the reporting currency")
    caveats = (PAY,)
    facts.add("advertised_pay", "Explicit pay disclosure", disclosed, relevant, caveats=caveats)
    facts.add(
        "disclosure",
        "Explicit pay disclosure rate",
        relevant,
        relevant,
        rate=disclosed,
        caveats=caveats,
    )

    def view(name: str, ids: set[str]) -> CompensationView:
        inference = bool(ids - strict)
        caveats = (PAY, INFERRED) if inference else (PAY,)
        exclusions = {reason for key in disclosed for reason in pay[key].exclusions}
        if name == "strict" and context - strict:
            exclusions.add("contextual currency is excluded from strict pay")
        ambiguity = tuple(sorted(exclusions))
        currency_cap = ("contextually inferred currency",) if inference else ()
        conflict_cap = (
            ("conflicting compensation evidence",)
            if {"conflicting_currency", "conflicting_compensation"} & exclusions
            else ()
        )
        coverage = facts.add(
            f"{name}_coverage",
            f"{name.title()} comparable pay coverage",
            relevant,
            relevant,
            rate=ids,
            medium=currency_cap,
            low=conflict_cap,
            caveats=(*caveats, *ambiguity),
        )
        count = facts.add(
            f"{name}_comparable",
            f"{name.title()} comparable pay",
            ids,
            relevant,
            usable=ids,
            medium=currency_cap,
            low=conflict_cap,
            caveats=(*caveats, *ambiguity),
        )
        values = [value for key in sorted(ids) if (value := pay[key].annual_amount) is not None]
        stats: list[str] = []
        band = None
        if not values:
            reason = (
                "No relevant posting supplied verified advertised pay."
                if not disclosed
                else "No comparable advertised pay in the reporting currency."
            )
            if ambiguity:
                reason += f" Exclusions include {', '.join(ambiguity).replace('_', ' ')}."
        elif len(values) == 1:
            stats.append(
                facts.add(
                    f"{name}_observation",
                    "Single annual pay observation",
                    ids,
                    relevant,
                    unit=f"{currency}/year",
                    value=values[0],
                    usable=ids,
                    medium=currency_cap,
                    low=("one comparable salary", *conflict_cap),
                    caveats=caveats,
                )
            )
            reason = "One comparable observation. A salary band requires at least five."
        else:
            quantiles = tuple(percentile(values, Decimal(p)) for p in ("0.25", "0.50", "0.75"))
            for label, value in zip(("P25", "Median", "P75"), quantiles, strict=True):
                stats.append(
                    facts.add(
                        f"{name}_{label.lower()}",
                        label,
                        ids,
                        relevant,
                        unit=f"{currency}/year",
                        value=value,
                        usable=ids,
                        caveats=caveats,
                        medium=currency_cap,
                        low=("fewer than five comparable salaries", *conflict_cap)
                        if len(values) < MIN_BAND
                        else conflict_cap,
                    )
                )
            if len(values) < MIN_BAND:
                reason = "Descriptive quartiles. A salary band requires at least five."
            elif inference:
                reason = (
                    "These quartiles include inferred currency. See the strict view for a band."
                )
            else:
                band = (quantiles[0], quantiles[2])
                reason = "Observed P25–P75 starting band, subject to comparability and coverage."
        return CompensationView(
            currency=currency,
            comparable_count_fact=count,
            coverage_fact=coverage,
            statistics=tuple(stats),
            band=band,
            reason=reason,
        )

    return CompensationResult(strict=view("strict", strict), contextual=view("contextual", context))


def _page_facts(evidence: MarketEvidence, facts: _Facts, ids: set[str]) -> None:
    pages = [
        page for query in evidence.queries for page in query.pages if page.outcome == "success"
    ]
    origin_pairs = {
        (origin.round, origin.page, key)
        for key, record in evidence.postings.items()
        for origin in record.origins
    }
    sources = tuple(
        f"query:{query.number}:page:{page.page}"
        for query in evidence.queries
        for page in query.pages
        if page.outcome == "success"
    )
    available = bool(evidence.queries or evidence.search_outcome)
    for field, label in (("raw", "Raw fetched"), ("duplicates", "Duplicate results")):
        values = [page.raw if field == "raw" else page.duplicates for page in pages]
        support = {
            key
            for round_, page_no, key in origin_pairs
            if any(
                query.number == round_
                and any(
                    page.page == page_no
                    and page.outcome == "success"
                    and (field == "raw" or page.duplicates > 0)
                    for page in query.pages
                )
                for query in evidence.queries
            )
        }
        facts.add(
            field,
            label,
            support,
            ids,
            unit="provider rows",
            value=sum(values) if available else None,
            sources=sources,
            caveats=(SAMPLE, "Page logs provide the row counts and duplicate totals."),
        )
    for query in evidence.queries:
        for page in query.pages:
            if page.outcome != "success":
                continue
            support = {
                key
                for round_, page_no, key in origin_pairs
                if (round_, page_no) == (query.number, page.page)
            }
            facts.add(
                f"provider_total:{query.number}:{page.page}",
                "Provider-reported query matches",
                support,
                support,
                metric="provider_total",
                unit="provider estimate",
                value=page.provider_total,
                low=("provider estimate",),
                sources=(f"query:{query.number}:page:{page.page}",),
                caveats=(SAMPLE,),
            )


def _geographic_facts(evidence: MarketEvidence, facts: _Facts, relevant: set[str]) -> None:
    postings = evidence.postings
    ids = set(postings)
    geo_usable = {key for key in ids if postings[key].geography != "unresolved"}
    for category in ("local", "multi_location", "eligible_remote", "unresolved", "mismatch"):
        keys = {key for key in ids if postings[key].geography == category}
        facts.add(
            f"geo_{category}",
            f"Geography: {category.replace('_', ' ')}",
            keys,
            ids,
            usable=geo_usable,
            caveats=("Geographic assessment across all unique ads.",),
        )
        facts.add(
            f"relevant_geo_{category}",
            f"Verified relevant geography: {category.replace('_', ' ')}",
            keys & relevant,
            relevant,
            usable=geo_usable & relevant,
        )


def _date_facts(
    evidence: MarketEvidence, facts: _Facts, relevant: set[str]
) -> tuple[datetime | None, set[str], set[str]]:
    postings = evidence.postings
    dated = {
        key
        for key in relevant
        if postings[key].date_status == "valid" and postings[key].created is not None
    }
    cutoff = evidence.as_of - timedelta(days=RECENT_DAYS) if evidence.as_of else None
    recent = {
        key
        for key in dated
        if cutoff and (date := postings[key].created) is not None and cutoff <= date
    }
    facts.add("date_coverage", "Valid posting date coverage", relevant, relevant, rate=dated)
    for status in ("missing", "malformed", "future"):
        keys = {key for key in relevant if postings[key].date_status == status}
        facts.add(f"dates_{status}", f"{status.title()} posting dates", keys, relevant)
    facts.add(
        "recency",
        "Share posted in the last seven days",
        dated if cutoff else set(),
        dated if cutoff else set(),
        rate=recent,
        applicable=relevant,
        caveats=("Inclusive seven-day UTC cutoff. Missing, malformed and future dates excluded.",),
    )
    ages = [
        Decimal(delta.days)
        + (Decimal(delta.seconds) + Decimal(delta.microseconds) / 1000000) / 86400
        for key in sorted(dated)
        if evidence.as_of
        and (created := postings[key].created)
        and (delta := evidence.as_of - created) >= timedelta(0)
    ]
    if ages:
        for label, value in (
            ("youngest", min(ages)),
            ("median", percentile(ages, Decimal("0.5"))),
            ("oldest", max(ages)),
        ):
            facts.add(
                f"age_{label}",
                f"{label.title()} posting age",
                dated,
                relevant,
                unit="days",
                value=value,
                usable=dated,
            )

    return cutoff, dated, recent


class _Rankings(NamedTuple):
    employers: tuple[str, ...]
    employer_postings: set[str]
    skills: tuple[str, ...]
    titles: tuple[str, ...]
    suggestion: TitleSuggestion


def _rankings(evidence: MarketEvidence, facts: _Facts, relevant: set[str]) -> _Rankings:
    postings = evidence.postings
    employers: dict[str, set[str]] = defaultdict(set)
    employer_names: dict[str, set[str]] = defaultdict(set)
    skills: dict[str, set[str]] = defaultdict(set)
    skill_names: dict[str, set[str]] = defaultdict(set)
    titles: dict[str, set[str]] = defaultdict(set)
    title_names: dict[str, set[str]] = defaultdict(set)
    employer_ids: set[str] = set()
    skill_ids: set[str] = set()
    compatible_titles: dict[str, set[str]] = defaultdict(set)
    for key in sorted(relevant):
        row = postings[key]
        if row.employer:
            name = normalized(row.employer)
            name = _LEGAL.sub("", name) or name
            employers[name].add(key)
            employer_names[name].add(row.employer)
            employer_ids.add(key)
        if row.skills:
            skill_ids.add(key)
        for skill in row.skills:
            token = skill.name.casefold()
            skills[token].add(key)
            skill_names[token].add(skill.name)
        key_title = normalized(row.title)
        if key_title:
            titles[key_title].add(key)
            title_names[key_title].add(row.title)
            if row.title_compatible:
                compatible_titles[key_title].add(key)

    facts.add(
        "distinct_employers",
        "Distinct known hiring employers",
        employer_ids,
        relevant,
        unit="employers",
        value=len(employers),
        usable=employer_ids,
    )
    facts.add("employer_coverage", "Known employer coverage", relevant, relevant, rate=employer_ids)
    facts.add("unknown_employer", "Unknown employers", relevant - employer_ids, relevant)
    facts.add(
        "skill_evidence",
        "Postings with usable skill evidence",
        relevant,
        relevant,
        rate=skill_ids,
        medium=("truncated snippets",),
        caveats=(SNIPPETS,),
    )
    facts.add(
        "skill_evidence_count",
        "Postings with usable skill evidence",
        skill_ids,
        relevant,
        usable=skill_ids,
        medium=("truncated snippets",),
        caveats=(SNIPPETS,),
    )

    employer_fact_ids = facts.rank("employer", employers, employer_names, relevant, employer_ids)
    skill_fact_ids = facts.rank(
        "skill", skills, skill_names, relevant, skill_ids, shares=True, caveats=(SNIPPETS,)
    )
    usable_titles = set().union(*titles.values()) if titles else set()
    title_fact_ids = facts.rank("title", titles, title_names, relevant, usable_titles)
    if compatible_titles:
        title_key = min(compatible_titles, key=lambda key: (-len(compatible_titles[key]), key))
        sample_titles = {postings[key].title for key in compatible_titles[title_key]}
        title = min(sample_titles, key=lambda label: (len(label), label.casefold(), label))
        fact_id = facts.add(
            "suggested_title",
            title,
            compatible_titles[title_key],
            relevant,
            usable=usable_titles,
            caveats=("Most frequent observed title compatible with the role and seniority.",),
        )
        suggested = TitleSuggestion(
            title=title, origin="observed", fact_id=fact_id, reason=facts.facts[fact_id].caveats[0]
        )
    else:
        suggested = TitleSuggestion(
            title=evidence.plan.role,
            origin="canonical",
            reason="Compatible title evidence is insufficient.",
        )

    return _Rankings(employer_fact_ids, employer_ids, skill_fact_ids, title_fact_ids, suggested)


def _derive(evidence: MarketEvidence) -> Findings:
    postings = evidence.postings
    ids = set(postings)
    statuses = {
        status: {key for key, row in postings.items() if row.status == status}
        for status in ("relevant", "uncertain", "irrelevant", "failed")
    }
    relevant = statuses["relevant"]
    completeness = _completeness(evidence)
    all_failed = bool(ids and ids == statuses["failed"])
    retryable_error = None
    if all_failed:
        retryable_error = ANALYSIS_ERROR
    elif completeness == "unavailable":
        retryable_error = "No successful provider response. Retry the search."
    achieved = len(relevant) >= evidence.plan.target
    limits = [SAMPLE, *evidence.warnings]
    if completeness != "complete":
        limits.append(f"Search completeness is {completeness}.")
    if not achieved:
        limits.append(f"Verified sample fell short of the {evidence.plan.target}-posting target.")
    if any(query.change != "original" for query in evidence.queries[1:]):
        limits.append("Search broadened across title or time-window queries.")
    if evidence.as_of is None:
        limits.append("The original frozen UTC reference time is unavailable.")
    facts = _Facts(
        bool(statuses["failed"])
        or any(row.partial for row in postings.values())
        or completeness in {"capped", "partial", "unavailable", "unknown"},
        any(row.conflicting_source for row in postings.values()),
    )
    _page_facts(evidence, facts, ids)
    facts.add("unique", "Unique postings", ids, ids)
    facts.add("analysed", "Successfully analysed", ids - statuses["failed"], ids)
    for status, keys in statuses.items():
        facts.add(status, f"{status.title()} postings", keys, ids)
    facts.add(
        "target",
        "Requested posting target",
        relevant,
        ids,
        unit="target postings",
        value=evidence.plan.target,
        caveats=tuple(limits),
    )
    facts.add(
        "target_achievement",
        "Achieved share of requested sample target",
        relevant,
        ids,
        rate=relevant,
        numeric_denominator_fact="target",
        caveats=tuple(limits),
    )

    _geographic_facts(evidence, facts, relevant)
    cutoff, dated, recent = _date_facts(evidence, facts, relevant)
    ranked = _rankings(evidence, facts, relevant)
    limitations = tuple(limits)
    return Findings(
        facts=facts.facts,
        evidence_index=facts.index,
        compensation=_compensation(evidence, facts, relevant),
        employers=ranked.employers,
        skills=ranked.skills,
        titles=ranked.titles,
        suggested_title=ranked.suggestion,
        search_completeness=completeness,
        target_achieved=achieved,
        limitations=limitations,
        recency_cutoff=cutoff,
        outlook=_outlook(
            evidence,
            completeness,
            facts,
            dated & ranked.employer_postings,
            relevant,
            recent,
            dated,
            len(ranked.employers),
            ranked.employer_postings,
            limitations,
            all_failed,
        ),
        retryable_error=retryable_error,
    )

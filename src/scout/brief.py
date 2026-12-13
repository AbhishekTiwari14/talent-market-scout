"""Typed, evidence-linked market brief and narrative selection."""

from __future__ import annotations

import hashlib
import json
import re
from decimal import Decimal
from itertools import permutations
from typing import TYPE_CHECKING, Annotated, Literal
from urllib.parse import urlsplit

from pydantic import AwareDatetime, ConfigDict, Field, model_validator

from scout.intake import IntakeError, Schema
from scout.metrics import MIN_BAND, Confidence, Count, MarketFact, MarketMetrics, Outlook

if TYPE_CHECKING:
    from scout.graph import IntakeState

Mode = Literal["offline", "gemini", "fallback"]
_URL = re.compile(r"(?i)(?:[a-z][a-z0-9+.-]*://|www\.|(?:mailto|javascript|data|file):)\S+")
_SECRET = re.compile(
    r"(?i)\b(?:app_id|app_key|api_key|google_api_key|access_token|token|authorization)"
    r"\s*[=:]\s*(?:bearer\s+)?[^\s,;]+|\bAIza[\w-]{30,}"
)


def clean(text: str) -> str:
    """Retain display text while dropping URLs, secret assignments and control characters."""
    text = _SECRET.sub("[redacted]", _URL.sub("[link omitted]", text))
    return "".join(char if char.isprintable() or char in "\n\t" else " " for char in text)


class BriefSchema(Schema):
    model_config = ConfigDict(strict=True, frozen=True)


class NarrativePlan(BriefSchema):
    emphasis: Annotated[tuple[str, ...], Field(min_length=1, max_length=2)]
    skills: Annotated[tuple[str, ...], Field(max_length=3)]
    salary_action: Literal["use_observed_band", "benchmark_pay"]
    skills_action: Literal["emphasize_skills", "validate_requirements"]


class BriefConfidence(Confidence, BriefSchema):
    pass


class BriefOutlook(Outlook, BriefSchema):
    confidence: BriefConfidence


class Insight(MarketFact, BriefSchema):
    section: Literal["demand", "compensation", "skills"]
    confidence: BriefConfidence

    @model_validator(mode="after")
    def allowed_fact(self) -> Insight:
        if self.section == "demand":
            allowed = self.id in (*DEMAND, "suggested_title") or bool(
                re.fullmatch(r"employer:[0-9a-f]{16}", self.id) and self.metric == "employer"
            )
        elif self.section == "skills":
            allowed = self.id == "skill_evidence" or bool(
                re.fullmatch(r"skill:[0-9a-f]{16}", self.id) and self.metric == "skill"
            )
        else:
            allowed = self.id in {"disclosure", "advertised_pay"} or bool(
                re.fullmatch(
                    r"(?:strict|contextual)_(?:coverage|comparable|observation|p25|median|p75)",
                    self.id,
                )
            )
        if not allowed or self.numeric_denominator_fact is not None:
            raise ValueError("Unknown brief fact")
        return self

    def evidence_keys(self) -> tuple[str, ...]:
        return (
            self.support_key,
            self.eligible_key,
            self.usable_key,
            self.applicable_key,
            *((self.numerator_key,) if self.numerator_key is not None else ()),
        )


class ClarificationNote(BriefSchema):
    question_id: str
    questions: tuple[str, ...]
    answer: str


class QueryPage(BriefSchema):
    page: Count
    provider_total: Count | None
    fetched: Count
    rejected: Count
    duplicates: Count
    outcome: str


class QueryNote(BriefSchema):
    number: Count
    change: str
    title: str
    location: str | None
    country: str
    geographic_scope: str
    window_days: Count | None
    pages: tuple[QueryPage, ...]


class RunCounts(BriefSchema):
    target: Count
    fetched: Count | None
    rejected: Count | None
    duplicate: Count | None
    unique: Count
    analysed: Count
    relevant: Count
    uncertain: Count
    irrelevant: Count
    failed: Count
    partial: Count

    @model_validator(mode="after")
    def consistent(self) -> RunCounts:
        if (
            self.relevant + self.uncertain + self.irrelevant != self.analysed
            or self.analysed + self.failed != self.unique
            or self.partial > self.analysed
        ):
            raise ValueError("Run counts disagree with analysis coverage")
        return self


class RunNotes(BriefSchema):
    original_request: str | None
    clarification_status: Literal["unavailable", "none_needed", "answered"]
    clarifications: tuple[ClarificationNote, ...]
    assumptions: tuple[str, ...]
    title_variants: tuple[str, ...]
    constraints: tuple[str, ...]
    geographic_scope: Literal["city", "region", "country"] | None
    window_days: Count
    queries: tuple[QueryNote, ...]
    termination: str | None
    search_outcome: str | None
    coverage: Literal["complete", "capped", "partial", "unknown"]
    counts: RunCounts
    salary_exclusions: dict[str, tuple[str, ...]]
    recency_cutoff: AwareDatetime | None
    generation_mode: Mode
    fallback_reason: Literal["invalid_selection", "writer_unavailable", "writer_budget"] | None

    @model_validator(mode="after")
    def check_status(self) -> RunNotes:
        if bool(self.clarifications) != (self.clarification_status == "answered"):
            raise ValueError("Clarification status disagrees with its history")
        if bool(self.fallback_reason) != (self.generation_mode == "fallback"):
            raise ValueError("Fallback must have a sanitized reason")
        return self


class SalaryBand(BriefSchema):
    low: Annotated[Decimal, Field(gt=0)]
    high: Annotated[Decimal, Field(gt=0)]
    facts: tuple[Literal["strict_p25"], Literal["strict_p75"]]


class SalaryRecommendation(BriefSchema):
    band: SalaryBand | None
    currency: str | None
    period: Literal["year"]
    reason: str
    next_action: str


class Recommendations(BriefSchema):
    title: str
    title_origin: Literal["observed", "canonical"]
    title_reason: str
    title_fact: Literal["suggested_title"] | None
    salary: SalaryRecommendation
    skills: tuple[str, ...]
    skills_guidance: str


class ReportingPeriod(BriefSchema):
    as_of: AwareDatetime | None
    requested_days: Count
    executed_windows: tuple[Count, ...]


class Attribution(BriefSchema):
    name: Literal["The Adzuna API", "Synthetic fixture", "Source unverified"]
    url: Literal["https://www.adzuna.co.uk/"] | None

    @model_validator(mode="after")
    def check_source(self) -> Attribution:
        if (self.name == "The Adzuna API") != (self.url is not None):
            raise ValueError("Attribution name and link disagree")
        return self


class MarketBrief(BriefSchema):
    schema_version: Literal["1.0"]
    source: Attribution
    role: str
    location: str | None
    country: str
    geographic_scope: Literal["city", "region", "country"] | None
    reporting_period: ReportingPeriod
    executive_summary: Annotated[tuple[str, ...], Field(min_length=2, max_length=3)]
    insights: tuple[Insight, ...]
    recommendations: Recommendations
    outlook: BriefOutlook
    run_notes: RunNotes
    limitations: tuple[str, ...]
    evidence_index: dict[str, tuple[str, ...]]

    @model_validator(mode="after")
    def integrity(self) -> MarketBrief:
        if any(not _one_sentence(sentence) for sentence in self.executive_summary):
            raise ValueError("Each executive summary item must be one sentence")
        facts = {item.id: item for item in self.insights}
        required = {
            *DEMAND,
            "advertised_pay",
            "disclosure",
            "strict_comparable",
            "strict_coverage",
            "contextual_comparable",
            "contextual_coverage",
            "skill_evidence",
        }
        if len(facts) != len(self.insights) or not required <= facts.keys():
            raise ValueError("Brief insight identifiers must be unique and include demand")
        known = set(self.evidence_index.get(facts["relevant"].eligible_key, ()))
        used = {key for item in self.insights for key in item.evidence_keys()}
        if used != self.evidence_index.keys():
            raise ValueError("Missing or unused evidence references")
        for key, ids in self.evidence_index.items():
            if (
                tuple(sorted(set(ids))) != ids
                or not set(ids) <= known
                or hashlib.sha256(json.dumps(ids).encode()).hexdigest() != key
            ):
                raise ValueError("Invalid evidence membership")
        pages = {
            f"query:{query.number}:page:{page.page}"
            for query in self.run_notes.queries
            for page in query.pages
        }
        for fact in self.insights:
            support, eligible, usable, applicable = (
                self.evidence_index[key] for key in fact.evidence_keys()[:4]
            )
            if not (
                set(support) <= set(eligible)
                and set(usable) <= set(applicable)
                and len(support) == fact.support_n
                and len(eligible) == fact.denominator_n
                and len(usable) == fact.confidence.usable_n
                and len(applicable) == fact.confidence.applicable_n
                and set(fact.source_keys) <= pages
            ):
                raise ValueError("Insight counts disagree with their evidence")
            if fact.unit == "postings" and fact.value != fact.support_n:
                raise ValueError("Posting count disagrees with supporting evidence")
            if fact.unit == "share":
                numerator = self.evidence_index.get(fact.numerator_key or "", ())
                if (
                    fact.numerator_key is None
                    or fact.numerator_n != len(numerator)
                    or not set(numerator) <= set(eligible)
                    or fact.value != (Decimal(len(numerator)) / len(eligible) if eligible else None)
                ):
                    raise ValueError("Rate disagrees with its numerator or denominator")
            elif fact.numerator_key is not None or fact.numerator_n is not None:
                raise ValueError("Unexpected rate numerator")
        rec = self.recommendations
        if not self.outlook.facts or not set(self.outlook.facts) <= facts.keys():
            raise ValueError("Outlook references unavailable evidence")
        if (
            len(set(rec.skills)) != len(rec.skills)
            or len(rec.skills) > 3
            or any(key not in facts or facts[key].metric != "skill" for key in rec.skills)
        ):
            raise ValueError("Skill recommendations require verified skill facts")
        if rec.title_origin == "observed":
            title = facts.get(rec.title_fact or "")
            if not title or title.label != rec.title:
                raise ValueError("Observed title requires supporting evidence")
        elif rec.title_fact is not None or rec.title != self.role:
            raise ValueError("Canonical title must match the requested role")
        if band := rec.salary.band:
            low, high = (facts.get(key) for key in band.facts)
            if (
                not rec.salary.currency
                or not low
                or not high
                or low.support_n < MIN_BAND
                or low.support_key != high.support_key
                or low.value != band.low
                or high.value != band.high
                or band.low > band.high
                or low.unit != high.unit
                or low.unit != f"{rec.salary.currency}/year"
            ):
                raise ValueError("Salary band requires comparable strict quartiles")
        relevant = set(self.evidence_index[facts["relevant"].support_key])
        counts = self.run_notes.counts
        if len(known) != counts.unique or len(relevant) != counts.relevant:
            raise ValueError("Run counts disagree with demand evidence")
        if any(not set(ids) <= relevant for ids in self.run_notes.salary_exclusions.values()):
            raise ValueError("Salary exclusions must reference relevant postings")
        return self


DEMAND = (
    "relevant",
    "recency",
    "date_coverage",
    "distinct_employers",
    "employer_coverage",
    "relevant_geo_local",
    "relevant_geo_multi_location",
    "relevant_geo_eligible_remote",
    "relevant_geo_unresolved",
)


def eligible_emphases(metrics: MarketMetrics) -> tuple[str, ...]:
    facts = metrics.findings.facts
    keys = ("recency", "distinct_employers", "disclosure", "strict_median", "skill_evidence")
    return tuple(key for key in keys if key in facts and facts[key].value is not None) or (
        "relevant",
    )


def default_plan(metrics: MarketMetrics) -> NarrativePlan:
    findings = metrics.findings
    return NarrativePlan(
        emphasis=eligible_emphases(metrics)[:1],
        skills=findings.skills[:3],
        salary_action="use_observed_band" if findings.compensation.strict.band else "benchmark_pay",
        skills_action="emphasize_skills" if findings.skills else "validate_requirements",
    )


def check_plan(plan: NarrativePlan, metrics: MarketMetrics) -> None:
    fallback = default_plan(metrics)
    if (
        len(set(plan.emphasis)) != len(plan.emphasis)
        or not set(plan.emphasis) <= set(eligible_emphases(metrics))
        or len(set(plan.skills)) != len(plan.skills)
        or not set(plan.skills) <= set(metrics.findings.skills[:5])
        or plan.salary_action != fallback.salary_action
        or bool(plan.skills) != (plan.skills_action == "emphasize_skills")
    ):
        raise ValueError("Unsupported or duplicate narrative selection")


def display_value(fact: MarketFact) -> str:
    if fact.value is None:
        return "Unavailable"
    if fact.unit == "share":
        return f"{fact.numerator_n}/{fact.denominator_n} ({percentage(fact.value)})"
    if fact.unit.endswith("/year"):
        currency = fact.unit.split("/")[0]
        return money(fact.value, currency)
    return f"{fact.value:,}"


def money(value: Decimal, currency: str) -> str:
    return f"{'₹' if currency == 'INR' else currency + ' '}{value:,.0f}"


_ABBREVIATION = re.compile(
    r"(?i)\b(?:e\.g|i\.e|vs|etc|mr|mrs|ms|dr|prof|jr|sr|inc|ltd|st)\."
    r"|\b(?:[A-Z]\.){2,}|\b[A-Z]\.(?=\s+[A-Z][a-z])"
)
_SENTENCE_BREAK = re.compile(r"[.!?][\"??')\]]*\s+")


def _one_sentence(sentence: str) -> bool:
    if not sentence or sentence[-1] not in ".!?" or "\n" in sentence or "\r" in sentence:
        return False
    body = _ABBREVIATION.sub(lambda match: match[0].replace(".", ""), sentence[:-1])
    return bool(body.strip()) and not _SENTENCE_BREAK.search(body)


def _summary_label(value: str) -> str:
    value = " ".join(clean(value).split()).rstrip(" .!?")
    return _SENTENCE_BREAK.sub(", ", value)


def percentage(value: Decimal) -> str:
    if value in (0, 1):
        return f"{value:.0%}"
    rounded = f"{value:.1%}"
    if rounded == "0.0%":
        return "<0.1%"
    if rounded == "100.0%":
        return ">99.9%"
    return rounded.replace(".0%", "%")


def quantity(count: int, singular: str, plural: str | None = None) -> str:
    return f"{count:,} {singular if count == 1 else plural or singular + 's'}"


def _summary(metrics: MarketMetrics, plan: NarrativePlan) -> tuple[str, ...]:
    findings, scope = metrics.findings, metrics.evidence.plan
    facts = findings.facts
    count = facts["relevant"].support_n
    market = f"{_summary_label(scope.role)} in {_summary_label(scope.location or scope.country)}"
    if not count:
        result = (
            "returned zero postings"
            if metrics.evidence.search_outcome == "zero_results"
            else ("verified zero relevant postings")
        )
        return (
            f"The search for {market} {result}.",
            "Try nearby locations or closely related titles to collect usable hiring evidence.",
        )

    unique = facts["unique"].support_n
    employers = int(facts["distinct_employers"].value or 0)
    recent = facts["recency"]
    scope_hint = "In the capped sample for" if findings.search_completeness == "capped" else "For"
    demand = (
        f"{scope_hint} {market}, {count:,} of {quantity(unique, 'ad')} reviewed matched the search"
    )
    breadth = f" across {quantity(employers, 'known employer')}" if employers else ""
    activity = (
        f"{quantity(recent.numerator_n, 'ad')} posted in the last week"
        if recent.numerator_n
        else ""
    )
    if activity and plan.emphasis[0] == "recency":
        demand += f"{breadth}, including {activity}."
    elif activity:
        demand += f"{breadth}, with {activity}."
    else:
        demand += breadth + "."

    skills = [facts[key] for key in plan.skills[:2]]
    if len(skills) == 2 and skills[0].support_n == skills[1].support_n:
        names = " and ".join(_summary_label(fact.label) for fact in skills)
        skills_line = f"{names} each appeared in {quantity(skills[0].support_n, 'ad')}."
    elif skills:
        skills_line = (
            "Observed skills included "
            + " and ".join(
                f"{_summary_label(fact.label)} ({quantity(fact.support_n, 'ad')})"
                for fact in skills
            )
            + "."
        )
    elif findings.search_completeness == "capped":
        skills_line = "The search reached its collection limit, so the counts describe a sample."
    elif not findings.skills:
        skills_line = "The available snippets supplied no verified skills."
    else:
        skills_line = "Confirm the essential skills with the hiring team."

    disclosed = facts["disclosure"].numerator_n or 0
    strict = facts["strict_comparable"].support_n
    if "strict_median" in plan.emphasis and strict > 1 and "strict_median" in facts:
        median = facts["strict_median"]
        pay = (
            f"The median annual pay was {display_value(median)} across "
            f"{quantity(strict, 'comparable ad')}."
        )
    elif not disclosed:
        pay = "The sample contained no verified pay disclosures."
    elif not strict:
        unknown = sum(
            "unknown_currency" in row.pay.exclusions
            for row in metrics.evidence.postings.values()
            if row.status == "relevant" and row.pay.advertised is not None
        )
        detail = (
            "currency was unverified"
            if unknown == disclosed
            else "the pay could not be compared reliably"
        )
        pay = f"Pay was disclosed in {quantity(disclosed, 'ad')}, but {detail}."
    else:
        comparable = quantity(strict, "strictly comparable annual figure")
        pay = f"{quantity(disclosed, 'ad')} disclosed pay, with {comparable}."

    secondary = (
        (pay, skills_line)
        if plan.emphasis[0] in ("disclosure", "strict_median")
        else (skills_line, pay)
    )
    return (demand, *secondary)


def _attribution(state: IntakeState, metrics: MarketMetrics, *, legacy: bool) -> Attribution:
    evidence = metrics.evidence
    provider = Attribution(name=metrics.source, url=metrics.source_url)
    synthetic = Attribution(name="Synthetic fixture", url=None)
    if legacy:
        return (
            provider
            if evidence.queries
            or any(
                row.origins and key.startswith("adzuna:") for key, row in evidence.postings.items()
            )
            else synthetic
        )
    provenance = state.get("source_provenance")
    if provenance == "synthetic":
        return synthetic
    if provenance == "adzuna":
        return provider
    # Older provider checkpoints predate the marker. Retained provider-owned
    # posting URLs supply corroboration beyond the shape of a query or ID.
    hosts = {
        "www.adzuna.com",
        "www.adzuna.in",
        "www.adzuna.co.uk",
        "adzuna.com",
        "adzuna.in",
        "adzuna.co.uk",
    }
    if provenance is None and any(
        urlsplit(origin.url).hostname in hosts
        for row in evidence.postings.values()
        for origin in row.origins
        if origin.url
    ):
        return provider
    return Attribution(name="Source unverified", url=None)


def _legacy_summary(metrics: MarketMetrics, plan: NarrativePlan) -> tuple[str, ...]:
    facts = metrics.findings.facts
    count = int(facts["relevant"].value or 0)
    if metrics.evidence.search_outcome == "zero_results":
        first = "The successful search returned zero postings within the executed scope."
    elif not count:
        first = "The review verified zero relevant postings within the available sample."
    else:
        first = (
            f"The sample contains {count} verified relevant "
            f"{'advertisement' if count == 1 else 'advertisements'}."
        )

    def sentence(key: str) -> str:
        fact = facts[key]
        if key == "relevant":
            return "Evidence is insufficient to assess hiring competition."
        if key == "strict_median":
            assert fact.value is not None
            return (
                f"The annual median is {display_value(fact)} across {fact.support_n} "
                "strictly comparable observations."
            )
        subjects = {
            "recency": "dated ads were posted in the last seven days",
            "disclosure": "relevant ads explicitly disclosed pay",
            "skill_evidence": "relevant ads yielded verified skill mentions",
        }
        if key in subjects:
            return f"{fact.numerator_n} of {fact.denominator_n} {subjects[key]}."
        return f"The relevant ads represent {display_value(fact)} distinct known employers."

    return (first, *(sentence(key) for key in plan.emphasis))


def build_brief(
    state: IntakeState,
    metrics: MarketMetrics,
    plan: NarrativePlan,
    mode: Mode,
    reason: Literal["invalid_selection", "writer_unavailable", "writer_budget"] | None = None,
    *,
    legacy: bool = False,
) -> MarketBrief:
    findings, evidence = metrics.findings, metrics.evidence
    outlook = findings.outlook
    if outlook is None or findings.retryable_error or findings.search_completeness == "unavailable":
        raise IntakeError(findings.retryable_error or "Market evidence is unavailable.")
    check_plan(plan, metrics)
    strict, contextual = findings.compensation.strict, findings.compensation.contextual
    salary = None
    if plan.salary_action == "use_observed_band" and strict.band:
        salary = SalaryBand(
            low=strict.band[0], high=strict.band[1], facts=("strict_p25", "strict_p75")
        )
    suggested = findings.suggested_title
    groups = {
        "demand": (
            *DEMAND,
            *findings.employers[:5],
            *((suggested.fact_id,) if suggested.fact_id else ()),
        ),
        "compensation": (
            "advertised_pay",
            "disclosure",
            strict.comparable_count_fact,
            strict.coverage_fact,
            *strict.statistics,
            contextual.comparable_count_fact,
            contextual.coverage_fact,
            *contextual.statistics,
        ),
        "skills": ("skill_evidence", *findings.skills[:5]),
    }
    insights = []
    evidence_index: dict[str, tuple[str, ...]] = {}
    for section, keys in groups.items():
        for key in keys:
            fact = findings.facts[key]
            insight = Insight.model_validate(
                {
                    **fact.model_dump(),
                    "section": section,
                    "label": clean(fact.label),
                    "caveats": tuple(map(clean, fact.caveats)),
                }
            )
            insights.append(insight)
            evidence_index.update(
                (ref, findings.evidence_index[ref]) for ref in insight.evidence_keys()
            )
    search_plan = evidence.plan
    history = state.get("history")
    queries = tuple(
        QueryNote(
            number=query.number,
            change=clean(query.change),
            title=clean(query.args.title),
            location=clean(query.args.location) if query.args.location else None,
            country=query.args.country,
            geographic_scope=query.args.geographic_scope,
            window_days=query.args.max_days_old,
            pages=tuple(
                QueryPage(
                    page=page.page,
                    provider_total=page.provider_total,
                    fetched=page.raw,
                    rejected=page.rejected_rows,
                    duplicates=page.duplicates,
                    outcome=clean(page.outcome),
                )
                for page in query.pages
            ),
        )
        for query in evidence.queries
    )
    limitations = list(map(clean, findings.limitations))
    if not findings.skills:
        limitations.append("No skills were verified in the available posting snippets.")
    partial = sum(row.partial for row in evidence.postings.values())
    if partial:
        analyses = quantity(partial, "posting analysis", "posting analyses")
        limitations.append(
            f"{partial} posting analyses had incomplete fields."
            if legacy
            else f"{analyses} had incomplete fields."
        )
    exclusions: dict[str, list[str]] = {}
    for key, row in evidence.postings.items():
        if row.status == "relevant":
            for exclusion in row.pay.exclusions:
                exclusions.setdefault(exclusion, []).append(key)

    def count(key: str) -> int:
        return findings.facts[key].support_n

    fetched = findings.facts["raw"].value
    duplicate = findings.facts["duplicates"].value
    return MarketBrief(
        schema_version="1.0",
        source=_attribution(state, metrics, legacy=legacy),
        role=clean(search_plan.role),
        location=clean(search_plan.location) if search_plan.location else None,
        country=search_plan.country,
        geographic_scope=search_plan.geographic_scope,
        reporting_period=ReportingPeriod(
            as_of=evidence.as_of,
            requested_days=search_plan.window_days,
            executed_windows=tuple(dict.fromkeys(q.window_days for q in queries if q.window_days)),
        ),
        executive_summary=_legacy_summary(metrics, plan) if legacy else _summary(metrics, plan),
        insights=tuple(insights),
        recommendations=Recommendations(
            title=clean(suggested.title),
            title_origin=suggested.origin,
            title_reason=clean(suggested.reason),
            title_fact="suggested_title" if suggested.fact_id else None,
            salary=SalaryRecommendation(
                band=salary,
                currency=strict.currency,
                period=strict.period,
                reason=strict.reason,
                next_action=(
                    "Use the observed middle 50% as a starting range. Confirm level and pay basis."
                    if salary
                    else "Collect local ranges with explicit currency, pay period and seniority."
                ),
            ),
            skills=plan.skills,
            skills_guidance=(
                "Emphasize these observed skills where they match the role. "
                "Confirm must-haves with the hiring team."
                if plan.skills
                else "Confirm essential tasks with the hiring team before defining required skills."
            ),
        ),
        outlook=BriefOutlook.model_validate(
            {**outlook.model_dump(), "limitations": tuple(map(clean, outlook.limitations))}
        ),
        run_notes=RunNotes(
            original_request=clean(state["request"]) if "request" in state else None,
            clarification_status="unavailable"
            if history is None
            else "answered"
            if history
            else "none_needed",
            clarifications=tuple(
                ClarificationNote(
                    question_id=row["question_id"],
                    questions=tuple(map(clean, row["questions"])),
                    answer=clean(row["answer"]),
                )
                for row in history or ()
            ),
            assumptions=tuple(map(clean, search_plan.assumptions)),
            title_variants=tuple(map(clean, search_plan.title_variants)),
            constraints=tuple(map(clean, search_plan.constraints)),
            geographic_scope=search_plan.geographic_scope,
            window_days=search_plan.window_days,
            queries=queries,
            termination=clean(evidence.termination) if evidence.termination else None,
            search_outcome=clean(evidence.search_outcome) if evidence.search_outcome else None,
            coverage=findings.search_completeness,
            counts=RunCounts(
                target=search_plan.target,
                fetched=int(fetched) if fetched is not None else None,
                rejected=sum(page.rejected for query in queries for page in query.pages)
                if queries
                else None,
                duplicate=int(duplicate) if duplicate is not None else None,
                unique=count("unique"),
                analysed=count("analysed"),
                relevant=count("relevant"),
                uncertain=count("uncertain"),
                irrelevant=count("irrelevant"),
                failed=count("failed"),
                partial=partial,
            ),
            salary_exclusions={key: tuple(sorted(ids)) for key, ids in sorted(exclusions.items())},
            recency_cutoff=findings.recency_cutoff,
            generation_mode=mode,
            fallback_reason=reason,
        ),
        limitations=tuple(dict.fromkeys(limitations)),
        evidence_index=evidence_index,
    )


def verify_brief(state: IntakeState, metrics: MarketMetrics, brief: MarketBrief) -> MarketBrief:
    """Compare the completed projection to independently retained checkpoint inputs."""
    mode, reason = brief.run_notes.generation_mode, brief.run_notes.fallback_reason
    plans: tuple[NarrativePlan, ...]
    if saved := state.get("brief_plan"):
        plans = (NarrativePlan.model_validate_json(saved),)
        legacy = False
    else:
        # P6 persisted the chosen skills but not the emphasis. Its small,
        # bounded catalogue allows all legal historical summaries to be checked.
        default = default_plan(metrics)
        skills = brief.recommendations.skills
        base = default.model_copy(
            update={
                "skills": skills,
                "skills_action": "emphasize_skills" if skills else "validate_requirements",
            }
        )
        keys = eligible_emphases(metrics)
        plans = tuple(
            base.model_copy(update={"emphasis": emphasis})
            for size in (1, 2)
            for emphasis in permutations(keys, size)
        )
        if mode != "gemini":
            plans = (default,)
        legacy = True
    for plan in plans:
        if build_brief(state, metrics, plan, mode, reason, legacy=legacy) == brief:
            return brief
    raise IntakeError(
        "Completed brief disagrees with the checkpoint evidence or narrative selection."
    )

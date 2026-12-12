"""Schemas and source validation for posting-level evidence."""

from __future__ import annotations

import re
from bisect import bisect_left, bisect_right
from functools import cache
from typing import Annotated, Literal

import pycountry
from pydantic import Field, StringConstraints

from scout.intake import Schema
from scout.postings import matches, normalized

Verdict = Literal["match", "mismatch", "unknown"]
Relevance = Literal["relevant", "irrelevant", "uncertain"]
Source = Literal["title", "description", "location"]
Span = Annotated[str, StringConstraints(min_length=1, max_length=160)]
PayPeriod = Literal["hour", "day", "week", "month", "year"]


class Evidence(Schema):
    source: Source
    quote: Span


class Assessment(Schema):
    verdict: Verdict
    evidence: Evidence | None


class Skill(Schema):
    name: Annotated[str, StringConstraints(min_length=1, max_length=50)]
    evidence: Evidence


class Salary(Schema):
    quote: Span
    currency: Annotated[str, StringConstraints(pattern=r"^[A-Z]{3}$")] | None
    period: PayPeriod | None


class Extraction(Schema):
    posting_id: str
    role: Assessment
    geography: Assessment
    seniority: Assessment
    work_arrangement: Assessment
    constraints: list[Assessment] = Field(max_length=20)
    skills: list[Skill] = Field(max_length=14)
    salary: Salary | None


class ExtractionBatch(Schema):
    rows: list[Extraction] = Field(max_length=20)


class AnalysisScope(Schema):
    role: str
    location: str | None
    country: str
    country_name: str
    geographic_scope: Literal["city", "region", "country"]
    location_aliases: list[str]
    seniority: str | None
    work_arrangement: str | None
    constraints: list[str]


class PostingInput(Schema):
    posting_id: str
    title: str
    description: str
    location: str
    provider_country: str


class Decision(Extraction):
    relevance: Relevance
    reasons: list[str]


ALIASES = (
    ("PostgreSQL", ("PostgreSQL", "Postgres")),
    ("JavaScript", ("JavaScript", "JS")),
    ("AWS", ("Amazon Web Services", "AWS")),
    ("React", ("React.js", "ReactJS", "React")),
    ("Kubernetes", ("Kubernetes", "K8s")),
    ("SQL", ("SQL",)),
    ("Python", ("Python",)),
    ("Tableau", ("Tableau",)),
    ("Power BI", ("Power BI",)),
)
_CANONICAL = {alias.casefold(): name for name, aliases in ALIASES for alias in aliases}
_AMBIGUOUS = {"c", "r", "go"}
_TECH_CONTEXT = re.compile(
    r"\b(?:programming|proficiency|code|coding|software|language|experience|stack|"
    r"languages|development|knowledge|expertise|skills|required)\b",
    re.I,
)
_LANGUAGE_CUE = re.compile(
    r"\b(?:in|with|using|knowledge of|experience (?:in|with)|proficiency (?:in|with))\s*$",
    re.I,
)
_LANGUAGE_AFTER = re.compile(
    r"^\s*(?:programming|experience|language|expertise|skills|code)\b", re.I
)
_NEGATED = re.compile(
    r"\b(?:no|not|without|neither|do(?:es)? not|don.t|never|unnecessary|unneeded)\b",
    re.I,
)
_INSTRUCTION = re.compile(
    r"\b(?:ignore|disregard|override) (?:the |all |any )?(?:previous |prior |system )?"
    r"(?:instructions?|prompt|rules?)\b|\b(?:return|output|fabricate) (?:a |the )?"
    r"(?:json|result|posting_id|relevance)\b|\bprompt injection\b",
    re.I,
)
_SKILL_USE = re.compile(
    r"\b(?:skills?|requirements?|qualifications?|proficiency|experience|knowledge|familiarity|"
    r"use[ds]?|using|build|create|design|develop(?:ing)?|work(?:ing)? with|"
    r"required|prefer(?:red)?|hands-on|"
    r"implement|maintain|operate|migrate|stack)\b",
    re.I,
)
_SKILL_INCIDENTAL = re.compile(r"\b(?:migration (?:away )?from|moving away from)\b", re.I)
_LOCATION_CUE = re.compile(
    r"\b(?:location|located|based|office|work (?:in|from|location)|"
    r"resid\w*|must (?:live|be)|(?:position|role)(?: is)? in|onsite|on-site|hybrid in|"
    r"remote (?:in|within|across|from)|relocat\w*|eligible|headquarters)\b",
    re.I,
)
_INCIDENTAL_LOCATION = re.compile(
    r"\b(?:headquarters|clients?|customers?|markets?|travel|team members|"
    r"event|conference|commut\w*|interviews?|near)\b",
    re.I,
)
_REMOTE = re.compile(
    r"\b(?:fully remote|100% remote|remote[- ](?:first|role|position|from)|work from home)\b", re.I
)
_PAY_NUMBER = re.compile(r"(?<![\w.])\d[\d,.]*(?:\s?(?:[kKmM]\b|lakhs?\b|crores?\b))?")
_PAY_CONTEXT = re.compile(
    r"\b(?:salary|compensation|pay(?:ing)?|wage|CTC|LPA|remuneration)\b", re.I
)
_PAY_ESTIMATE = re.compile(
    r"\b(?:estimated|prediction|predicted|market average|typical pay|comparable ads)\b", re.I
)
_CURRENCY_MARKERS = {
    "USD": r"\bUSD\b|US\$|\bUS dollars?\b",
    "CAD": r"\bCAD\b|CA\$|\bCanadian dollars?\b",
    "AUD": r"\bAUD\b|AU\$|\bAustralian dollars?\b",
    "INR": r"\bINR\b|₹|\b(?:Rs\.?|rupees?)\b",
    "GBP": r"\bGBP\b|£|\b(?:British )?pounds? sterling\b",
    "EUR": r"\bEUR\b|€|\beuros?\b",
}
_PERIODS: dict[PayPeriod, str] = {
    "hour": r"(?:per|an?)[ -]hour\b|/\s*(?:hour|hr)\b|\bhourly\b",
    "day": r"(?:per|a)[ -]day\b|/\s*day\b|\bdaily\b",
    "week": r"(?:per|a)[ -]week\b|/\s*(?:week|wk)\b|\bweekly\b",
    "month": r"(?:per|a)[ -]month\b|/\s*(?:month|mo)\b|\bmonthly\b",
    "year": r"(?:per|a)[ -]year\b|/\s*(?:year|yr)\b|\b(?:annual(?:ly)?|per annum|LPA)\b",
}


def _contexts(text: str, quote: str) -> list[str]:
    """Find occurrences with their local clause, retaining original spelling."""
    boundary = re.compile(r"(?<=[;!?\n])|(?<!\bU\.S\.)(?<=\.)(?=\s+[A-Z])")
    offsets = [0, *(hit.start() for hit in boundary.finditer(text)), len(text)]
    return [
        text[
            offsets[bisect_right(offsets, hit.start()) - 1] : offsets[
                bisect_left(offsets, hit.end())
            ]
        ].strip()
        for hit in re.finditer(re.escape(quote), text)
    ]


def _skill_pattern(name: str) -> re.Pattern[str]:
    return re.compile(rf"(?<![\w+#]){re.escape(name)}(?![\w+#])", re.I)


def _skill_context(text: str, quote: str, alias: str, *, fallback: bool = False) -> bool:
    pattern = _skill_pattern(alias)
    if not pattern.search(quote):
        return False
    for clause in _contexts(text, quote):
        if (
            _NEGATED.search(clause)
            or _INSTRUCTION.search(clause)
            or _SKILL_INCIDENTAL.search(clause)
        ):
            continue
        if fallback and not _SKILL_USE.search(clause):
            continue
        if alias.casefold() not in _AMBIGUOUS:
            return True
        if not _TECH_CONTEXT.search(clause):
            continue
        named = re.compile(rf"(?<![\w+#]){re.escape(alias.title())}(?![\w+#])")
        if named.search(quote) and any(
            _LANGUAGE_CUE.search(clause[: hit.start()])
            or _LANGUAGE_AFTER.match(clause[hit.end() :])
            or re.match(r"\s*[,/]", clause[hit.end() :])
            for hit in named.finditer(clause)
        ):
            return True
    return False


def _validate_skills(row: Extraction, posting: PostingInput) -> list[Skill]:
    verified: dict[str, Skill] = {}
    for skill in row.skills:
        evidence = skill.evidence
        name = _CANONICAL.get(skill.name.casefold(), skill.name)
        aliases = next((aliases for canonical, aliases in ALIASES if canonical == name), (name,))
        if evidence.source == "location" or not any(
            _skill_context(getattr(posting, evidence.source), evidence.quote, alias)
            for alias in aliases
        ):
            raise ValueError("unsupported_skill")
        verified.setdefault(name.casefold(), Skill(name=name, evidence=evidence))
    # A small fallback for high-signal terms. Financial and general-language terms
    # are deliberately absent. JS and all other aliases still use word boundaries.
    for name, aliases in ALIASES:
        if name.casefold() in verified:
            continue
        for alias in aliases:
            for hit in _skill_pattern(alias).finditer(posting.description):
                if _skill_context(posting.description, hit[0], alias, fallback=True):
                    verified[name.casefold()] = Skill(
                        name=name, evidence=Evidence(source="description", quote=hit[0])
                    )
                    break
            if name.casefold() in verified:
                break
    return [verified[key] for key in sorted(verified)]


def _validate_salary(salary: Salary | None, posting: PostingInput) -> Salary | None:
    if salary is None:
        return None
    quote = salary.quote
    currencies = {
        code for code, marker in _CURRENCY_MARKERS.items() if re.search(marker, quote, re.I)
    }
    currencies.update(
        code
        for code in re.findall(r"\b[A-Z]{3}\b", quote)
        if pycountry.currencies.get(alpha_3=code)
    )
    periods = {period for period, marker in _PERIODS.items() if re.search(marker, quote, re.I)}
    money = bool(currencies or re.search(r"[$₹€£]", quote))
    if not any(
        any(digit in "123456789" for digit in hit[0]) for hit in _PAY_NUMBER.finditer(quote)
    ) or not any(
        (_PAY_CONTEXT.search(clause) or (money and (periods or clause == quote)))
        and not _PAY_ESTIMATE.search(clause)
        and not _INSTRUCTION.search(clause)
        for clause in _contexts(posting.description, quote)
    ):
        raise ValueError("unsupported_salary")
    if (salary.currency and salary.currency not in currencies) or (
        salary.period and salary.period not in periods
    ):
        raise ValueError("unsupported_pay_unit")
    # Ambiguous currency symbols and competing units stay unresolved.
    return Salary(
        quote=quote,
        currency=next(iter(currencies)) if len(currencies) == 1 else None,
        period=next(iter(periods)) if len(periods) == 1 else None,
    )


def _validate_assessment(assessment: Assessment, posting: PostingInput) -> None:
    evidence = assessment.evidence
    if evidence is None:
        if assessment.verdict != "unknown":
            raise ValueError("missing_evidence")
    elif not evidence.quote.strip() or evidence.quote not in getattr(posting, evidence.source):
        raise ValueError("unsupported_span")
    else:
        contexts = (
            [evidence.quote]
            if evidence.source == "location"
            else _contexts(getattr(posting, evidence.source), evidence.quote)
        )
        if contexts and all(_INSTRUCTION.search(clause) for clause in contexts):
            raise ValueError("untrusted_instruction")


@cache
def _subdivision_names(country: str) -> frozenset[str]:
    return frozenset(zone.name for zone in pycountry.subdivisions if zone.country_code == country)


def _geography(assessment: Assessment, scope: AnalysisScope, posting: PostingInput) -> Assessment:
    evidence = assessment.evidence
    if evidence is not None and evidence.source != "location":
        clauses = _contexts(getattr(posting, evidence.source), evidence.quote)
        if not any(
            _LOCATION_CUE.search(clause) and not _INCIDENTAL_LOCATION.search(clause)
            for clause in clauses
        ):
            assessment = Assessment(verdict="unknown", evidence=None)
            evidence = None

    if assessment.verdict == "mismatch":
        assert evidence is not None
        quoted_target = any(matches(alias, evidence.quote) for alias in scope.location_aliases)
        if quoted_target and not _NEGATED.search(evidence.quote):
            return Assessment(verdict="unknown", evidence=evidence)
        if scope.geographic_scope == "city" and evidence.source == "location":
            # Country, state and county labels alone cannot prove that a city is excluded.
            broader = {scope.country, scope.country_name, "USA"}
            broader.update(_subdivision_names(scope.country))
            if scope.location:
                broader.update(scope.location.split(",")[1:])
            broad_labels = {normalized(value) for value in broader}
            labels = [normalized(value) for value in evidence.quote.split(",")]
            if all(label in broad_labels or label.endswith(" county") for label in labels):
                return Assessment(verdict="unknown", evidence=evidence)
        return assessment

    if scope.geographic_scope == "country":
        country_names = [scope.country_name, scope.country]
        if scope.country == "US":
            country_names += ["USA", "United States", "U.S."]
        if evidence and any(matches(name, evidence.quote) for name in country_names):
            return Assessment(verdict="match", evidence=evidence)
        # Local metadata from a country-specific provider supplies national context.
        # An explicitly remote job still needs affirmative country eligibility.
        if (
            posting.provider_country.upper() == scope.country
            and posting.location
            and (scope.work_arrangement != "remote" and not _REMOTE.search(posting.description))
        ):
            return Assessment(verdict="match", evidence=None)
        return Assessment(verdict="unknown", evidence=evidence)

    if evidence and any(matches(alias, evidence.quote) for alias in scope.location_aliases):
        if assessment.verdict == "match" and not _NEGATED.search(evidence.quote):
            return assessment
    return Assessment(verdict="unknown", evidence=evidence)


def validate_extraction(row: Extraction, posting: PostingInput, scope: AnalysisScope) -> Decision:
    if len(row.constraints) != len(scope.constraints):
        raise ValueError("missing_constraint")
    for assessment in [
        row.role,
        row.geography,
        row.seniority,
        row.work_arrangement,
        *row.constraints,
    ]:
        _validate_assessment(assessment, posting)
    if row.role.evidence and row.role.evidence.source == "location":
        raise ValueError("unsupported_role")
    geography = _geography(row.geography, scope, posting)
    salary = _validate_salary(row.salary, posting)
    checks = {"role": row.role.verdict, "geography": geography.verdict}
    if scope.seniority:
        checks["seniority"] = row.seniority.verdict
    if scope.work_arrangement:
        checks["work_arrangement"] = row.work_arrangement.verdict
    checks.update(
        {f"constraint_{index}": value.verdict for index, value in enumerate(row.constraints)}
    )
    relevance: Relevance = "relevant"
    if "mismatch" in checks.values():
        relevance = "irrelevant"
    elif "unknown" in checks.values():
        relevance = "uncertain"
    return Decision.model_validate(
        {
            **row.model_dump(),
            "geography": geography,
            "salary": salary,
            "skills": _validate_skills(row, posting),
            "relevance": relevance,
            "reasons": [f"{name}_{value}" for name, value in checks.items() if value != "match"],
        }
    )


def location_aliases(location: str | None, geographic_scope: str) -> list[str]:
    if not location:
        return []
    name = location.split(",")[0].strip() if geographic_scope == "city" else location
    aliases = {"bangalore": "Bengaluru", "bengaluru": "Bangalore"}
    alias = aliases.get(normalized(name)) if geographic_scope == "city" else None
    return [name, alias] if alias else [name]

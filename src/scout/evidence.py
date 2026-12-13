"""Schemas and source validation for posting-level evidence."""

from __future__ import annotations

import re
from bisect import bisect_left, bisect_right
from functools import cache
from typing import Annotated, Literal

import pycountry
from pydantic import Field, StringConstraints, ValidationError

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
    evidence: Evidence | None = None


class Skill(Schema):
    name: Annotated[str, StringConstraints(min_length=1, max_length=50)]
    evidence: Evidence


class Salary(Schema):
    quote: Span
    currency: Annotated[str, StringConstraints(pattern=r"^[A-Z]{3}$")] | None
    period: PayPeriod | None


def _unknown() -> Assessment:
    return Assessment(verdict="unknown")


class ExtractionCore(Schema):
    posting_id: str
    role: Assessment
    geography: Assessment = Field(default_factory=_unknown)
    seniority: Assessment = Field(default_factory=_unknown)
    work_arrangement: Assessment = Field(default_factory=_unknown)
    constraints: list[Assessment] = Field(default_factory=list, max_length=20)
    skills: list[Skill] = Field(default_factory=list, max_length=14)


class Extraction(ExtractionCore):
    salary: Salary | None = None


class ModelExtraction(ExtractionCore):
    salary_quote: Span | None = None


class ExtractionBatch(Schema):
    rows: list[ModelExtraction] = Field(max_length=20)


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
    remote_eligible: bool = False
    salary_comparable: bool = False
    field_issues: list[str] = Field(default_factory=list)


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
    ("SAP", ("SAP",)),
    ("Databricks", ("Databricks",)),
    ("TypeScript", ("TypeScript",)),
    ("Node.js", ("Node.js", "NodeJS")),
)
_CANONICAL = {alias.casefold(): name for name, aliases in ALIASES for alias in aliases}
_AMBIGUOUS = {"c", "r", "go", "js", "sap"}
_C_COMPOUND = re.compile(r"(?<![\w+#])C\s*[/,]\s*C\+\+(?![\w+#])")
_ROLE_IDENTIFICATION = re.compile(
    r"\b(?:we(?: are|['’]re)|now) (?:looking for|seeking|hiring) an? "
    r"(?P<role>[^.!?;\n]{1,65}?)"
    r"(?=\s+(?:with|to|who|for)\b|[.!?;\n]|$)",
    re.I,
)
_PRIMARY_FOCUS = re.compile(r"\b(?:is|will be) primarily focused on\b[^.!?;\n]{1,120}", re.I)
_STANDARD_CODE = re.compile(
    r"(?<![\w-])(?:\d[A-Z] [A-Z]{2,5}|\d[A-Z]-[A-Z][a-z]{2,}|"
    r"\d[A-Z]{2,4}\d{0,3})(?![\w-])"
)
_STANDARD_CONTEXT = re.compile(
    r"\b(?:standards?|protocol\w*|specifications?|certification|focus areas?|key skills)\b", re.I
)
_TECHNIQUE = re.compile(
    r"\b(?!hands-on\b)[a-z]+-[a-z]+ (?:software |systems )?"
    r"(?:development|implementation|design|analysis)\b",
    re.I,
)
_REQUIREMENT_CONTEXT = re.compile(r"\b(?:requirements?|key skills|focus areas?|experience)\b", re.I)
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
    r"\b(?:no|not(?! only\b)|without|neither|never|unnecessary|unneeded|"
    r"(?:do|does|is|are)n['’]t)\b",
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
    r"implement|maintain|operate|migrat\w*|stack|understanding|develop\w*|"
    r"job details|focus areas?|validate|identify|troubleshoot|"
    r"hands[- ]on|degree|certif\w*|expertise)\b",
    re.I,
)
_SKILL_INCIDENTAL = re.compile(r"\b(?:migration (?:away )?from|moving away from)\b", re.I)
_INCIDENTAL_SKILL_CONTEXT = re.compile(
    r"\b(?:conference|webinar|our (?:customers|clients|products)|"
    r"(?:customers|clients) (?:use|using)|built by others|"
    r"primary focus of (?:the |our )?[^.;]{1,70}\b(?:group|company|organization|organisation))\b",
    re.I,
)
_LOCATION_CUE = re.compile(
    r"\b(?:location|located|based|office|work (?:in|from|location)|"
    r"resid\w*|must (?:live|be)|(?:position|role)(?: is)? in|onsite|on-site|hybrid in|"
    r"remote (?:in|within|across|from)|relocat\w*|eligible|headquarters)\b",
    re.I,
)
_INCIDENTAL_LOCATION = re.compile(
    r"\b(?:headquarters|clients?|customers?|markets?|travel|team members|"
    r"event|conference|commut\w*|interviews?|near|area served|service area)\b",
    re.I,
)
_REMOTE = re.compile(
    r"\b(?:fully remote|100% remote|remote[- ](?:first|role|position|from|within|in|across)|"
    r"(?:work[ -])?location:\s*remote|work from home|this (?:role|job) is remote)\b",
    re.I,
)
_HYBRID = re.compile(
    r"\b(?:hybrid (?:role|job|position|in|schedule|work mode)|"
    r"(?:this (?:role|job) is|work (?:mode|type):)\s*hybrid)\b",
    re.I,
)
_REMOTE_LOCATION = re.compile(
    r"\b(?:remote (?:from|within|in|across)|work from|remote work (?:from|within|in))\s+"
    r"(?:anywhere (?:in|within)\s+)?(?P<place>(?:(?:[A-Za-z]\.){2,3}|[^.!?;\n]){1,110})",
    re.I,
)
_RESTRICTION = re.compile(
    r"\b(?:except|excluding|excludes?|ineligible|not eligible|not (?:available|open)|"
    r"must (?:live|reside|be (?:based|located|a resident))|residents? only|"
    r"(?:eligible|authorized) to work in|only (?:in|within)|outside)\b",
    re.I,
)
_DIRECT_LOCATION = re.compile(
    r"\b(?:(?:work[ -])?locations?\s*:\s*|(?:work\s+)?(?:on[ -]?site|hybrid)\s+in\s+|"
    r"(?:work|position|role) (?:is )?(?:located|based) in\s+)"
    r"(?P<place>[^.!?;\n]{1,110}?)"
    r"(?=[.!?;\n]|$|\s+(?:employment type|job type|work type|duration|"
    r"location|experience|shift|job description)\s*:?)",
    re.I,
)
_LOCATION_FIELD = re.compile(r"\b(?:work[ -])?locations?\s*:\s*", re.I)
_LOCATION_FIELD_END = re.compile(
    r"[.!?;\r\n]|\s+(?:employment type|job type|work type|duration|"
    r"job overview|job description|responsibilities|requirements|experience|"
    r"shift|schedule|compensation|salary|benefits|start date|location)\s*:"
    r"|\s+(?:what you(?:['’]ll| will) do|about us|about the (?:role|company)|"
    r"your responsibilities|who you are)\b",
    re.I,
)
_LOCATION_CHOICE = re.compile(r"\s+(?:or|and)\s+|\s*[/|]\s*", re.I)
_NON_WORK_LOCATION = re.compile(
    r"\b(?:offices?|headquarters|clients?|customers?|area served|service area|"
    r"interviews?|travel|company|corporate|branches?)\s*(?:[’']s)?\s*$",
    re.I,
)
_PLACE_LABEL = re.compile(r"[^\W\d_][\w .’'()-]*(?:,\s*[^\W\d_][\w .’'()-]*){0,2}")
_LOCATION_QUALIFIER = re.compile(
    r"\b(?:remote|hybrid|on[ -]?site|flexible|anywhere|optional|relocat\w*|"
    r"negotiable|preferred|benefits|schedule)\b",
    re.I,
)
_PLACE_WORK_MODE = re.compile(r"\s*\((?:hybrid|on[ -]?site)\)$", re.I)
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


def _contexts(text: str, quote: str, *, word_edges: bool = False) -> list[str]:
    """Find occurrences with their local clause, retaining original spelling."""
    boundary = re.compile(r"(?<=[;!?\n])|(?<!\bU\.S\.)(?<=\.)(?=\s+[A-Z])|(?<=,)\s+(?=but\b)")
    offsets = [0, *(hit.start() for hit in boundary.finditer(text)), len(text)]
    pattern = re.escape(quote)
    if word_edges and re.match(r"[\w+#]", quote):
        pattern = r"(?<![\w+#])" + pattern
    if word_edges and re.search(r"[\w+#]$", quote):
        pattern += r"(?![\w+#])"
    return [
        text[
            offsets[bisect_right(offsets, hit.start()) - 1] : offsets[
                bisect_left(offsets, hit.end())
            ]
        ].strip()
        for hit in re.finditer(pattern, text)
    ]


def _skill_pattern(name: str) -> re.Pattern[str]:
    return re.compile(rf"(?<![\w+#]){re.escape(name)}(?![\w+#])", re.I)


def _skill_context(
    text: str,
    quote: str,
    alias: str,
    *,
    title: bool = False,
    context_cue: re.Pattern[str] | None = None,
) -> bool:
    pattern = _skill_pattern(alias)
    if not pattern.search(quote):
        return False
    for clause in _contexts(text, quote, word_edges=True):
        if (
            _NEGATED.search(clause)
            or _INSTRUCTION.search(clause)
            or _SKILL_INCIDENTAL.search(clause)
            or _INCIDENTAL_SKILL_CONTEXT.search(clause)
        ):
            continue
        if not title and not _SKILL_USE.search(clause):
            continue
        if context_cue and not context_cue.search(clause):
            continue
        if alias.casefold() not in _AMBIGUOUS:
            return True
        if alias.casefold() in {"js", "sap"}:
            if " " + alias.upper() + " " in f" {' '.join(re.findall(r'\w+', quote))} ":
                return True
            continue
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


def _validate_skills(skills: list[Skill], posting: PostingInput, issues: list[str]) -> list[Skill]:
    verified: dict[str, Skill] = {}

    def add_compound(evidence: Evidence) -> None:
        for name in ("C", "C++"):
            verified.setdefault(name.casefold(), Skill(name=name, evidence=evidence))

    for match in _C_COMPOUND.finditer(posting.description):
        if _skill_context(posting.description, match[0], match[0]):
            add_compound(Evidence(source="description", quote=match[0]))

    for pattern, cue in ((_STANDARD_CODE, _STANDARD_CONTEXT), (_TECHNIQUE, _REQUIREMENT_CONTEXT)):
        for hit in pattern.finditer(posting.description):
            name = hit[0]
            if _skill_context(posting.description, name, name, context_cue=cue):
                verified.setdefault(
                    name.casefold(),
                    Skill(name=name, evidence=Evidence(source="description", quote=name)),
                )

    for skill in skills:
        evidence = skill.evidence
        if _C_COMPOUND.fullmatch(skill.name.upper()):
            compound = _C_COMPOUND.search(evidence.quote)
            if (
                compound
                and evidence.source != "location"
                and _skill_context(
                    getattr(posting, evidence.source),
                    evidence.quote,
                    compound[0],
                    title=evidence.source == "title",
                )
            ):
                add_compound(evidence)
            else:
                issues.append("unsupported_skill")
            continue
        name = _CANONICAL.get(skill.name.casefold(), skill.name)
        aliases = next((aliases for canonical, aliases in ALIASES if canonical == name), (name,))
        if evidence.source == "location" or not any(
            _skill_context(
                getattr(posting, evidence.source),
                evidence.quote,
                alias,
                title=evidence.source == "title",
            )
            for alias in aliases
        ):
            issues.append("unsupported_skill")
            continue
        verified.setdefault(name.casefold(), Skill(name=name, evidence=evidence))
    # A small fallback for high-signal terms. Financial and general-language terms
    # are deliberately absent. JS and all other aliases still use word boundaries.
    for name, aliases in ALIASES:
        if name.casefold() in verified:
            continue
        for alias in aliases:
            for hit in _skill_pattern(alias).finditer(posting.description):
                if _skill_context(posting.description, hit[0], alias):
                    verified[name.casefold()] = Skill(
                        name=name, evidence=Evidence(source="description", quote=hit[0])
                    )
                    break
            if name.casefold() in verified:
                break
    return [verified[key] for key in sorted(verified)]


def _validate_salary(
    salary: Salary | None, posting: PostingInput, issues: list[str]
) -> Salary | None:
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
        issues.append("unsupported_salary")
        return None
    currency = next(iter(currencies)) if len(currencies) == 1 else None
    period = next(iter(periods)) if len(periods) == 1 else None
    if salary.currency and salary.currency not in currencies:
        issues.append("unsupported_salary_currency")
        currency = None
    elif currency is None:
        issues.append("unknown_salary_currency")
    if salary.period and salary.period not in periods:
        issues.append("unsupported_salary_period")
        period = None
    elif period is None:
        issues.append("unknown_salary_period")
    return Salary(
        quote=quote,
        currency=currency,
        period=period,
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
def _subdivisions(country: str) -> dict[str, str]:
    return {
        label: zone.code
        for zone in pycountry.subdivisions
        if zone.country_code == country
        for label in (normalized(zone.name), normalized(zone.code.split("-", 1)[1]))
    }


def _country_terms(scope: AnalysisScope) -> list[str]:
    return {
        "US": [scope.country_name, "US", "USA", "U.S.", "U.S.A."],
        "GB": [scope.country_name, "GB", "UK", "U.K."],
    }.get(scope.country, [scope.country_name, scope.country])


def _labels(text: str) -> set[str]:
    return {normalized(part) for part in text.split(",") if normalized(part)}


def _region_codes(text: str, scope: AnalysisScope) -> set[str]:
    subdivisions = _subdivisions(scope.country)
    return {subdivisions[label] for label in _labels(text) if label in subdivisions}


def _has_country(text: str, scope: AnalysisScope) -> bool:
    for term in _country_terms(scope):
        if len(term) <= 3:
            if re.search(rf"(?<!\w){re.escape(term)}(?!\w)", text):
                return True
        elif matches(term, text):
            return True
    return False


def _target(text: str, scope: AnalysisScope) -> bool:
    if scope.geographic_scope == "country":
        return _has_country(text, scope)
    if not any(matches(alias, text) for alias in scope.location_aliases):
        return False
    _, _, region = (scope.location or "").partition(",")
    requested = _region_codes(region, scope)
    explicit = _region_codes(text, scope)
    return not requested or not explicit or bool(requested & explicit)


def multi_location_evidence(
    assessment: Assessment, description: str, scope: AnalysisScope
) -> Evidence | None:
    evidence = assessment.evidence
    if (
        assessment.verdict != "match"
        or not evidence
        or evidence.source not in {"description", "location"}
    ):
        return None
    for label in _LOCATION_FIELD.finditer(description):
        prefix = description[: label.start()]
        if _NON_WORK_LOCATION.search(prefix):
            continue
        end = _LOCATION_FIELD_END.search(description, label.end())
        field = description[label.end() : end.start() if end else len(description)].strip()
        quote = description[label.start() : label.end() + len(field)]
        if not _contexts(quote, evidence.quote, word_edges=True) or len(quote) > 160:
            continue
        if any(pattern.search(field) for pattern in (_INCIDENTAL_LOCATION, _INSTRUCTION, _NEGATED)):
            continue
        places = [_PLACE_WORK_MODE.sub("", part) for part in _LOCATION_CHOICE.split(field)]
        distinct = {normalized(place.partition(",")[0]) for place in places}
        regions = set()
        for place in places:
            codes = _region_codes(place.partition(",")[2], scope)
            if len(codes) == 1:
                regions.update(codes)
        # Distinct known subdivisions can distinguish cities with the same name.
        distinct_places = len(distinct) > 1 or len(regions) > 1
        if (
            distinct_places
            and all(
                _PLACE_LABEL.fullmatch(place)
                and not _NON_WORK_LOCATION.search(place)
                and not _LOCATION_QUALIFIER.search(place)
                and (place[:1].isupper() or "," in place or _target(place, scope))
                for place in places
            )
            and any(_target(place, scope) for place in places)
        ):
            return Evidence(source="description", quote=quote)
    return None


def _metadata_target(text: str, scope: AnalysisScope) -> bool:
    if _INSTRUCTION.search(text) or not _target(text, scope):
        return False
    if scope.geographic_scope == "country":
        return True
    return any(normalized(alias) in _labels(text) for alias in scope.location_aliases)


def _city_insufficient(text: str, scope: AnalysisScope, *, metadata: bool) -> bool:
    labels = _labels(text)
    subdivisions = _subdivisions(scope.country)
    broader = {normalized(name) for name in _country_terms(scope)} | subdivisions.keys()
    county = {label for label in labels if label.endswith(" county")}
    if not labels or labels <= broader | county:
        return True
    if metadata and county:
        _, _, region = (scope.location or "").partition(",")
        requested = _region_codes(region, scope)
        explicit = _region_codes(text, scope)
        # Provider county hierarchies can name a neighborhood or nearby locality.
        return not requested or not explicit or bool(requested & explicit)
    return False


def _remote_geography(
    assessment: Assessment, scope: AnalysisScope, posting: PostingInput
) -> tuple[Assessment, bool]:
    evidence = assessment.evidence
    work_locations = [
        (hit[0], hit["place"])
        for hit in _REMOTE_LOCATION.finditer(posting.description)
        if any(
            not _NEGATED.search(clause) and not _INSTRUCTION.search(clause)
            for clause in _contexts(posting.description, hit[0])
        )
    ]
    subdivisions = _subdivisions(scope.country)
    _, _, region = (scope.location or "").partition(",")
    requested_regions = _region_codes(region, scope)
    restricted = bool(_RESTRICTION.search(posting.description))

    def covers(place: str) -> bool:
        label = normalized(re.sub(r"\bonly\b", "", place, flags=re.I))
        return (
            _target(place, scope)
            or _has_country(place, scope)
            or (label in subdivisions and subdivisions[label] in requested_regions)
        )

    compatible = [(quote, place) for quote, place in work_locations if covers(place)]
    for quote, place in work_locations:
        if scope.work_arrangement in {"on-site", "hybrid"}:
            break
        if restricted or len(compatible) != len(work_locations):
            break
        if covers(place):
            return Assessment(
                verdict="match", evidence=Evidence(source="description", quote=quote)
            ), True
    if (
        assessment.verdict == "mismatch"
        and evidence
        and evidence.source == "description"
        and (
            any(
                (evidence.quote in quote or quote in evidence.quote)
                and not covers(place)
                and (not compatible or restricted)
                and not _city_insufficient(place, scope, metadata=False)
                for quote, place in work_locations
            )
            or (
                _RESTRICTION.search(evidence.quote)
                and any(matches(alias, evidence.quote) for alias in scope.location_aliases)
            )
        )
    ):
        return assessment, False
    return Assessment(verdict="unknown", evidence=evidence), False


def _geography(
    assessment: Assessment, scope: AnalysisScope, posting: PostingInput, *, remote: bool
) -> tuple[Assessment, bool]:
    if remote:
        return _remote_geography(assessment, scope, posting)

    evidence = assessment.evidence
    direct = [
        (hit[0], hit["place"])
        for hit in _DIRECT_LOCATION.finditer(posting.description)
        if not _NON_WORK_LOCATION.search(posting.description[: hit.start()])
        and any(
            not _INSTRUCTION.search(clause) and not _NEGATED.search(clause)
            for clause in _contexts(posting.description, hit[0])
        )
    ]
    metadata_match = _metadata_target(posting.location, scope)
    direct_matches = [
        quote
        for quote, place in direct
        if _target(place, scope) and not _INCIDENTAL_LOCATION.search(quote)
    ]
    direct_mismatches = [
        Evidence(source="description", quote=quote)
        for quote, place in direct
        if scope.geographic_scope == "city"
        and not _target(place, scope)
        and not _city_insufficient(place, scope, metadata=False)
        and not _INCIDENTAL_LOCATION.search(quote)
        and re.fullmatch(r"[^\W\d_][\w' -]*(?:,\s*[\w' -]+)?", place.strip())
        and all(word[:1].isupper() for word in re.findall(r"[^\W\d_]+", place))
    ]
    if evidence and evidence.source != "location":
        quoted = [
            place for quote, place in direct if evidence.quote in quote or quote in evidence.quote
        ]
        contextual = any(
            _LOCATION_CUE.search(clause)
            and not _INCIDENTAL_LOCATION.search(clause)
            and not any(
                _NON_WORK_LOCATION.search(clause[: hit.start()])
                for hit in _LOCATION_FIELD.finditer(clause)
            )
            for clause in _contexts(getattr(posting, evidence.source), evidence.quote)
        )
        if not quoted and not contextual:
            evidence = None
        elif assessment.verdict == "mismatch":
            direct_mismatches += [
                evidence
                for place in (quoted or [evidence.quote])
                if (not _target(place, scope) or _NEGATED.search(evidence.quote))
                and (
                    scope.geographic_scope != "city"
                    or not _city_insufficient(place, scope, metadata=False)
                )
            ]
    metadata_mismatch = bool(
        evidence
        and evidence.source == "location"
        and assessment.verdict == "mismatch"
        and not metadata_match
        and (
            scope.geographic_scope != "city"
            or not _city_insufficient(posting.location, scope, metadata=True)
        )
    )
    if (metadata_match or direct_matches) and (direct_mismatches or metadata_mismatch):
        return Assessment(
            verdict="unknown", evidence=direct_mismatches[0] if direct_mismatches else evidence
        ), False
    if direct_mismatches or metadata_mismatch:
        return Assessment(
            verdict="mismatch", evidence=direct_mismatches[0] if direct_mismatches else evidence
        ), False
    if direct_matches:
        return Assessment(
            verdict="match", evidence=Evidence(source="description", quote=direct_matches[0])
        ), False
    if metadata_match:
        # Retain the short exact alias when it occurs verbatim in metadata.
        quote = next(
            (
                hit[0]
                for alias in [*scope.location_aliases, *_country_terms(scope)]
                if (hit := _skill_pattern(alias).search(posting.location))
            ),
            posting.location[:160],
        )
        return Assessment(verdict="match", evidence=Evidence(source="location", quote=quote)), False
    if (
        evidence
        and evidence.source != "location"
        and assessment.verdict == "match"
        and _target(evidence.quote, scope)
        and not _NEGATED.search(evidence.quote)
    ):
        return assessment, False
    if (
        scope.geographic_scope == "country"
        and posting.provider_country.upper() == scope.country
        and posting.location
        and scope.work_arrangement != "remote"
    ):
        return Assessment(verdict="match"), False
    return Assessment(verdict="unknown", evidence=evidence), False


def _reconcile_role(role: Assessment, posting: PostingInput, scope: AnalysisScope) -> Assessment:
    if role.verdict != "match" or not role.evidence or _INSTRUCTION.search(posting.description):
        return role
    title_only = role.evidence.source == "title"
    identity = _ROLE_IDENTIFICATION.search(posting.description)
    if identity and not matches(scope.role, identity["role"]):
        requested = normalized(scope.role)
        prefix, separator, _ = f" {normalized(posting.title)} ".partition(f" {requested} ")
        # A repeated occupational head can separate two titles. Require the
        # employer to identify the competing title and preserve independent duty evidence.
        competing_prefix = bool(
            requested
            and separator
            and len(prefix.split()) >= 2
            and matches(prefix, identity["role"])
        )
        identity_only = any(
            role.evidence.quote in clause for clause in _contexts(posting.description, identity[0])
        )
        evidence = Evidence(source="description", quote=identity[0])
        if (
            competing_prefix
            and prefix.split()[-1] == requested.split()[-1]
            and (title_only or identity_only)
        ):
            return Assessment(verdict="mismatch", evidence=evidence)
        if competing_prefix and title_only:
            return Assessment(verdict="unknown", evidence=evidence)
    focus = _PRIMARY_FOCUS.search(posting.description)
    if title_only and focus and not matches(scope.role, posting.title):
        return Assessment(
            verdict="unknown", evidence=Evidence(source="description", quote=focus[0])
        )
    return role


def validate_extraction(
    row: Extraction, posting: PostingInput, scope: AnalysisScope, *, issues: list[str] | None = None
) -> Decision:
    if row.posting_id != posting.posting_id:
        raise ValueError("unknown_or_missing_id")
    if len(row.constraints) != len(scope.constraints):
        raise ValueError("missing_constraint")
    field_issues = list(issues or [])

    def verify(name: str, assessment: Assessment) -> Assessment:
        try:
            _validate_assessment(assessment, posting)
            if name == "role" and assessment.evidence and assessment.evidence.source == "location":
                raise ValueError("unsupported_role")
        except ValueError as error:
            field_issues.append(f"{name}:{error}")
            return _unknown()
        return assessment

    role = _reconcile_role(verify("role", row.role), posting, scope)
    geography = verify("geography", row.geography)
    seniority = verify("seniority", row.seniority)
    arrangement = verify("work_arrangement", row.work_arrangement)
    constraints = [
        verify(f"constraint_{index}", value) for index, value in enumerate(row.constraints)
    ]

    def first_mention(pattern: re.Pattern[str]) -> str | None:
        return next(
            (
                hit[0]
                for hit in pattern.finditer(posting.description)
                if any(
                    not _NEGATED.search(clause) and not _INSTRUCTION.search(clause)
                    for clause in _contexts(posting.description, hit[0])
                )
            ),
            None,
        )

    hybrid_evidence = first_mention(_HYBRID)
    remote_evidence = first_mention(_REMOTE) if not hybrid_evidence else None
    arrangement_evidence = hybrid_evidence or remote_evidence
    if arrangement_evidence and scope.work_arrangement:
        advertised = "hybrid" if hybrid_evidence else "remote"
        arrangement = Assessment(
            verdict="match" if scope.work_arrangement == advertised else "mismatch",
            evidence=Evidence(source="description", quote=arrangement_evidence),
        )
    remote = bool(remote_evidence) or (
        scope.work_arrangement == "remote" and arrangement.verdict == "match"
    )
    geography, remote_eligible = _geography(geography, scope, posting, remote=remote)
    salary = _validate_salary(row.salary, posting, field_issues)
    skills = _validate_skills(row.skills, posting, field_issues)
    checks = {"role": role.verdict, "geography": geography.verdict}
    if scope.seniority:
        checks["seniority"] = seniority.verdict
    if scope.work_arrangement:
        checks["work_arrangement"] = arrangement.verdict
    checks.update({f"constraint_{index}": value.verdict for index, value in enumerate(constraints)})
    relevance: Relevance = "relevant"
    if "mismatch" in checks.values():
        relevance = "irrelevant"
    elif "unknown" in checks.values():
        relevance = "uncertain"
    return Decision.model_validate(
        {
            "posting_id": row.posting_id,
            "role": role,
            "geography": geography,
            "seniority": seniority,
            "work_arrangement": arrangement,
            "constraints": constraints,
            "salary": salary,
            "salary_comparable": bool(
                salary
                and salary.currency
                and salary.period
                and not any("salary" in issue for issue in field_issues)
            ),
            "skills": skills,
            "relevance": relevance,
            "reasons": [f"{name}_{value}" for name, value in checks.items() if value != "match"],
            "remote_eligible": remote_eligible,
            "field_issues": sorted(field_issues),
        }
    )


def decode_extraction(
    raw: dict[str, object], posting: PostingInput, scope: AnalysisScope
) -> Decision:
    """Decode optional fields independently of the structural row schema."""
    core = raw.copy()
    skill_claims = core.pop("skills", [])
    legacy_salary = core.pop("salary", None)
    quote = core.pop("salary_quote", None)
    row = Extraction.model_validate(core)
    issues: list[str] = []
    skills: list[Skill] = []
    if not isinstance(skill_claims, list):
        issues.append("invalid_skills_schema")
    else:
        limit = 14
        if len(skill_claims) > limit:
            issues.append("skill_limit")
        for claim in skill_claims[:limit]:
            try:
                skills.append(Skill.model_validate(claim))
            except ValidationError:
                issues.append("invalid_skill_schema")
    salary = None
    if quote is not None or legacy_salary is not None:
        pay = {"quote": quote, "currency": None, "period": None}
        if quote is None and isinstance(legacy_salary, dict):
            pay = legacy_salary
        try:
            salary = Salary.model_validate(pay)
        except ValidationError:
            issues.append("invalid_salary_schema")
            try:
                salary = Salary.model_validate(
                    {"quote": pay.get("quote"), "currency": None, "period": None}
                )
            except ValidationError:
                pass
    return validate_extraction(
        row.model_copy(update={"salary": salary, "skills": skills}), posting, scope, issues=issues
    )


def location_aliases(location: str | None, geographic_scope: str) -> list[str]:
    if not location:
        return []
    name = location.split(",")[0].strip() if geographic_scope == "city" else location
    aliases = {"bangalore": "Bengaluru", "bengaluru": "Bangalore"}
    alias = aliases.get(normalized(name)) if geographic_scope == "city" else None
    return [name, alias] if alias else [name]

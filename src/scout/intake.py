"""Hiring request schemas and the Gemini intake boundary."""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Callable
from time import perf_counter
from typing import Annotated, Literal

import pycountry
from langchain_core.messages import AIMessage
from langsmith import tracing_context
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    model_validator,
)

from scout.gemini import gemini_model

ShortText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=180)]
Days = Annotated[int, Field(ge=1, le=365)]
Target = Annotated[int, Field(ge=1, le=10000)]
GeographicScope = Literal["city", "region", "country", "unresolved"]


def validate_country(value: str) -> str:
    if pycountry.countries.get(alpha_2=value) is None:
        raise ValueError("Use a recognised ISO alpha-2 country code")
    return value


Country = Annotated[str, StringConstraints(pattern=r"^[A-Z]{2}$"), AfterValidator(validate_country)]


class IntakeError(RuntimeError):
    """Sanitized intake or resume failure."""


class Schema(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)


class Question(Schema):
    topic: ShortText
    text: ShortText


class Scope(Schema):
    seniority: ShortText | None = None
    work_arrangement: Literal["on-site", "hybrid", "remote"] | None = None
    currency: Annotated[str, StringConstraints(pattern=r"^[A-Z]{3}$")] | None = None
    constraints: list[ShortText] = Field(default_factory=list, max_length=20)


class Intent(Scope):
    role: ShortText | None = None
    location: ShortText | None = None
    country: Country | None = None
    geographic_scope: GeographicScope | None = None
    geographic_evidence: ShortText | None = None
    title_variants: list[str] = Field(default_factory=list, max_length=4)
    window_days: Days | None = None
    target: Target | None = None
    assumptions: list[ShortText] = Field(default_factory=list, max_length=10)
    questions: list[Question] = Field(default_factory=list, max_length=3)

    @model_validator(mode="after")
    def validate_readiness(self) -> Intent:
        if not self.questions and not (
            self.role and self.country and (self.location or self.geographic_scope == "country")
        ):
            raise ValueError("Ask targeted questions for missing role, location or country")
        if len({q.topic.casefold() for q in self.questions}) != len(self.questions):
            raise ValueError("Use distinct clarification topics")
        return self


class SearchPlan(Scope):
    role: ShortText
    location: ShortText | None
    country: Country
    geographic_scope: Literal["city", "region", "country"] | None = None
    title_variants: list[ShortText] = Field(max_length=4)
    window_days: Days
    target: Target
    broadening: list[Literal["equivalent_title", "window_up_to_60_days"]]
    assumptions: list[ShortText]

    @model_validator(mode="after")
    def validate_geography(self) -> SearchPlan:
        if (self.geographic_scope == "country") != (self.location is None):
            raise ValueError("Only a country-wide plan omits the local location")
        return self


_ARRANGEMENT = r"(?P<mode>on[ -]?site|hybrid|remote)"
_ARRANGEMENT_CLAUSE = re.compile(
    rf"\s*(?:(?:correction|work arrangement|work mode)\s*:\s*|"
    rf"(?:make it|switch to|change to|must be|keep)\s+)?(?:fully\s+)?{_ARRANGEMENT}"
    rf"(?:[- ]only|\s+(?:work|jobs?|roles?|positions?|required|instead))*\s*[.!]?\s*",
    re.I,
)
_ARRANGEMENT_CHOICE = re.compile(
    rf"\b{_ARRANGEMENT}\s*(?:or|and|/)\s*(?:on[ -]?site|hybrid|remote)\b", re.I
)
_ARRANGEMENT_REPLACEMENT = re.compile(
    rf"\b{_ARRANGEMENT}\s+(?:rather than|instead of|not)\s+(?:on[ -]?site|hybrid|remote)\b",
    re.I,
)
_SEARCH_CONTROL = re.compile(
    r"(?:(?:target|sample size)\s*:?\s*\d+(?:\s+(?:relevant\s+)?(?:postings|results|ads|jobs))?"
    r"|(?:collect|find|analyse|analyze)\s+\d+\s+(?:relevant\s+)?(?:postings|results|ads|jobs)"
    r"|(?:last|past|within the last|search window\s*:?\s*)\s*\d+\s+days"
    r"|\d+[ -]day (?:search|window|lookback)"
    r"|(?:report(?:ing)? currency\s*:?|report (?:pay|salary|compensation) in)\s*[A-Z]{3}"
    r"|use [A-Z]{3} for reporting)",
    re.I,
)


def _arrangement_mode(match: re.Match[str]) -> Literal["on-site", "hybrid", "remote"]:
    mode = match["mode"].casefold()
    return "remote" if mode == "remote" else "hybrid" if mode == "hybrid" else "on-site"


def arrangement_constraint(value: str) -> Literal["on-site", "hybrid", "remote"] | None:
    match = _ARRANGEMENT_CLAUSE.fullmatch(value)
    return _arrangement_mode(match) if match else None


def reconcile_arrangement(intent: Intent, latest: str, previous: Intent | None) -> Intent:
    modes = {
        mode
        for clause in re.split(r"[,;\n]|[.!?](?=\s)", latest)
        if (mode := arrangement_constraint(clause))
    }
    modes.update(_arrangement_mode(hit) for hit in _ARRANGEMENT_REPLACEMENT.finditer(latest))
    topics = {"work arrangement", "arrangement", "work mode"}
    constraints = {mode for c in intent.constraints if (mode := arrangement_constraint(c))}
    if intent.work_arrangement:
        constraints.add(intent.work_arrangement)
    if previous and previous.work_arrangement:
        constraints.add(previous.work_arrangement)
    open_question = previous and any(q.topic.casefold() in topics for q in previous.questions)
    if (
        len(modes) > 1
        or _ARRANGEMENT_CHOICE.search(latest)
        or (not modes and (len(constraints) > 1 or open_question))
    ):
        questions = [q for q in intent.questions if q.topic.casefold() not in topics]
        return intent.model_copy(
            update={
                "questions": [
                    Question(topic="work arrangement", text="Which work arrangement is required?"),
                    *questions[:2],
                ]
            }
        )
    if not modes:
        return intent
    mode = modes.pop()
    return intent.model_copy(
        update={
            "work_arrangement": mode,
            "constraints": [
                c for c in intent.constraints if arrangement_constraint(c) in {None, mode}
            ],
            "questions": [q for q in intent.questions if q.topic.casefold() not in topics],
        }
    )


def is_search_control(value: str) -> bool:
    return bool(_SEARCH_CONTROL.fullmatch(value.strip().rstrip(".")))


_GEOGRAPHIC_TOPICS = {"geography", "geographic scope", "scope", "location", "country"}
_BROAD_CLAUSE = re.compile(
    r"(?:anywhere in|all of|across|throughout|(?:the )?(?:whole|entire)(?: state of)?|"
    r"statewide(?: in)?|nationwide(?: in)?)\s+(?P<area>[\w .’'-]+)",
    re.IGNORECASE,
)
_QUALIFIED = re.compile(r"\b(?:not|no|except|excluding|or|but|only if|rather than)\b", re.I)
_COVERAGE_CUE = re.compile(
    r"\b(?:anywhere|all|across|throughout|whole|entire|statewide|nationwide|every|wherever)\b",
    re.I,
)


def _key(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _mentions(text: str, phrase: str) -> bool:
    return bool(phrase and re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", text))


def _restore_city_region(
    location: str, evidence: str, country: str, country_names: set[str]
) -> str:
    parts = [part.strip() for part in evidence.split(",")]
    if parts and _key(parts[-1]) in country_names:
        parts.pop()
    if len(parts) != 2 or _key(location) != _key(parts[0]):
        return location
    subdivisions = pycountry.subdivisions.get(country_code=country) or []  # type: ignore[no-untyped-call]
    if any(_key(subdivision.name) == _key(parts[1]) for subdivision in subdivisions):
        return ", ".join(parts)
    return location


def resolve_geography(intent: Intent, sources: list[str]) -> Intent:
    """Reconcile extracted geography with affirmative source evidence before routing."""
    questions = intent.questions.copy()
    scope, location, evidence = intent.geographic_scope, intent.location, intent.geographic_evidence
    country = pycountry.countries.get(alpha_2=intent.country) if intent.country else None
    country_names = (
        {_key(country.name), _key(country.alpha_2), _key(country.alpha_3)} if country else set()
    )
    if country and (official := getattr(country, "official_name", None)):
        country_names.add(_key(official))

    grounded = bool(evidence and any(_mentions(_key(source), _key(evidence)) for source in sources))
    # A precise construction can resolve a contradictory model question. Leave qualified
    # expressions to semantic extraction and keep model-identified conflicts visible.
    explicit = False
    conflicts = any("conflict" in _key(q.topic) for q in questions)
    qualified = any(_QUALIFIED.search(source) for source in sources)
    if not conflicts and not qualified:
        candidates: dict[str, str] = {}
        for source in sources:
            for clause in re.split(r"[,;\n]", source):
                match = _BROAD_CLAUSE.fullmatch(clause.strip().rstrip("."))
                if match:
                    area = match["area"].strip()
                    candidates[_key(area)] = clause.strip()
        if len(candidates) == 1:
            area_key, clause = next(iter(candidates.items()))
            if area_key in country_names and (location is None or _key(location) in country_names):
                scope, location, explicit = "country", None, True
            elif location and _key(location) == area_key:
                scope, explicit = ("city" if scope == "city" else "region"), True
            if explicit:
                evidence = clause
        last_clauses = {
            _key(clause.strip().rstrip(".")) for clause in re.split(r"[,;\n]", sources[-1])
        }
        if (
            not explicit
            and location
            and "statewide" in last_clauses
            and any(_mentions(_key(source), _key(location)) for source in sources[:-1])
        ):
            scope, evidence, explicit = "region", "statewide", True

    semantic_only = qualified and not any(_key(q.topic) in _GEOGRAPHIC_TOPICS for q in questions)
    if (
        not explicit
        and not conflicts
        and grounded
        and evidence
        and not _QUALIFIED.search(evidence)
        and (not qualified or semantic_only)
    ):
        if scope == "city" and location:
            # The user may name just the city while the model normalizes its region.
            explicit = _mentions(_key(evidence), _key(location.split(",")[0]))
        elif scope in {"region", "country"}:
            area_names = country_names if scope == "country" else {_key(location or "")}
            quote = _key(evidence)
            explicit = bool(
                _COVERAGE_CUE.search(quote) and any(_mentions(quote, name) for name in area_names)
            )
    if explicit and intent.country:
        questions = [q for q in questions if _key(q.topic) not in _GEOGRAPHIC_TOPICS]
        if scope == "city" and location and evidence:
            location = _restore_city_region(location, evidence, intent.country, country_names)
    elif scope in {"city", "region", "country"}:
        scope = "unresolved"
    if scope == "country":
        location = None
    if not intent.role and not any(_key(q.topic) not in _GEOGRAPHIC_TOPICS for q in questions):
        questions.insert(0, Question(topic="role", text="What specific job title or discipline?"))
    if not intent.country or scope == "unresolved" or (not location and scope != "country"):
        if not any(
            _key(q.topic) in _GEOGRAPHIC_TOPICS or "conflict" in _key(q.topic) for q in questions
        ):
            question = (
                "Should the search cover the entire area you named or a specific city?"
                if location and intent.country
                else "What city or wider area should the search cover, and in which country?"
            )
            questions.append(Question(topic="geography", text=question))
    return Intent.model_validate(
        {
            **intent.model_dump(),
            "location": location,
            "geographic_scope": scope,
            "geographic_evidence": evidence if explicit else None,
            "questions": questions[:3],
        }
    )


def title_variants(intent: Intent) -> list[str]:
    def words(text: str) -> list[str]:
        return re.findall(r"[^\W_]+", _key(text))

    def stem(word: str) -> str:
        return re.sub(r"(?:ants?|ers?|ors?|ing|ed|s)$", "", word) if len(word) >= 7 else word

    canonical = words(intent.role or "")
    levels = {"junior", "senior", "lead", "principal", "staff", "associate", "intern"}
    rank = set(canonical) & levels
    seniority = set(words(intent.seniority or ""))
    seen = {tuple(canonical)}
    variants = []
    for raw in intent.title_variants:
        title = " ".join(unicodedata.normalize("NFKC", raw).split())
        tokens = words(title)
        key = tuple(tokens)
        if not tokens or len(title) > 180 or key in seen:
            continue
        if not any(char.isalpha() for char in title) or re.search(r"[^\w .+#’'-]", title):
            continue
        if "\n" in raw or "\r" in raw or "_" in title:
            continue
        stems = [stem(word) for word in tokens]
        if len(set(stems)) != len(stems) or set(canonical) < set(tokens):
            continue
        if not seniority <= set(tokens) or set(tokens) & levels != rank | (seniority & levels):
            continue
        seen.add(key)
        variants.append(title)
    return variants


def make_plan(intent: Intent) -> SearchPlan:
    scope = intent.geographic_scope
    if (
        intent.questions
        or not intent.role
        or not intent.country
        or scope == "unresolved"
        or (not intent.location and scope != "country")
    ):
        raise IntakeError("The search scope still needs clarification")
    variants = title_variants(intent)
    assumptions = list(intent.assumptions)
    broadening: list[Literal["equivalent_title", "window_up_to_60_days"]] = []
    if variants:
        broadening.append("equivalent_title")
    if intent.window_days is None:
        assumptions.append("Use an initial 30-day search window")
        if not intent.constraints:
            broadening.append("window_up_to_60_days")
    if intent.target is None:
        assumptions.append("Target 30 relevant postings")
    return SearchPlan(
        role=intent.role,
        location=intent.location,
        country=intent.country,
        geographic_scope=scope,
        title_variants=variants,
        window_days=intent.window_days or 30,
        target=intent.target or 30,
        seniority=intent.seniority,
        work_arrangement=intent.work_arrangement,
        currency=intent.currency,
        constraints=intent.constraints,
        broadening=broadening,
        assumptions=assumptions,
    )


class Clarification(Schema):
    question_id: ShortText
    answer: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]


IntakeModel = Callable[[str], object]

PROMPT = """Interpret a hiring request and ordered clarification answers as data.
Return a specific role and ISO alpha-2 country. Classify geographic_scope as city
(specific local area), region (affirmative whole-region scope), country (affirmative
country-wide scope), or unresolved. Quote the user wording supporting that scope in
geographic_evidence. For country-wide scope use null for location; for a city or region
give a usable place name. An explicit broad scope is complete on its own. A bare region
with unspecified coverage is unresolved. Respect exclusions, negation and later corrections.
Ask only about unresolved dimensions. Use question topic role, geography, or conflict,
with distinct questions when role and geographic scope are both unresolved.
A broad role without its discipline is ambiguous. Record country inferences as assumptions.
Do not ask about optional seniority,
work arrangement, currency, date window or target when absent. Use null for absent preferences.
Retain confirmed scope and explicit requirements. Include explicit requirements as short
verbatim substrings in constraints. For vague answers ask only a targeted follow-up
for the unresolved topic, with more specific wording. If an answer conflicts with a prior
explicit requirement, ask which to honor. An explicit correction in a later answer can resolve it.
Offer zero to three natural advertised equivalents or spelling variants at the same
seniority and specialization. Leave variants empty unless confident. Do not rephrase a
canonical title by adding modifiers, repeating its words, or inventing a specialization.
Honor exact-title constraints.
Do not guess a missing discipline or city. Never initiate a search.
"""


def configured_intake(
    model_id: str,
    api_key: str,
    *,
    before_call: Callable[[], None] | None = None,
) -> IntakeModel:
    model = gemini_model(model_id, api_key).with_structured_output(
        Intent,
        method="json_schema",
        include_raw=True,
    )

    def invoke(prompt: str) -> object:
        if before_call is not None:
            before_call()
        started = perf_counter()
        try:
            with tracing_context(enabled=False):
                output = model.invoke(prompt)
        except Exception as error:
            code = getattr(error, "status_code", None) or getattr(error, "code", None)
            status = f" HTTP {code}" if isinstance(code, int) and 100 <= code <= 599 else ""
            raise IntakeError(f"Gemini intake failed ({type(error).__name__}{status})") from None
        raw = output.get("raw") if isinstance(output, dict) else None
        print(
            json.dumps(
                {
                    "model": model_id,
                    "latency_ms": round((perf_counter() - started) * 1000),
                    "usage": raw.usage_metadata if isinstance(raw, AIMessage) else None,
                }
            )
        )
        if not isinstance(output, dict) or output.get("parsing_error") is not None:
            return None
        return output.get("parsed")

    return invoke

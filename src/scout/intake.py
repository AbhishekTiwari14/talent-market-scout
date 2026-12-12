"""Hiring request schemas and the Gemini intake boundary."""

from __future__ import annotations

import json
from collections.abc import Callable
from time import perf_counter
from typing import Annotated, Literal

from langchain_core.messages import AIMessage
from langsmith import tracing_context
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from scout.gemini import gemini_model

ShortText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=180)]
Days = Annotated[int, Field(ge=1, le=365)]
Target = Annotated[int, Field(ge=1, le=10000)]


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
    country: Annotated[str, StringConstraints(pattern=r"^[A-Z]{2}$")] | None = None
    title_variants: list[ShortText] = Field(default_factory=list, max_length=4)
    window_days: Days | None = None
    target: Target | None = None
    assumptions: list[ShortText] = Field(default_factory=list, max_length=10)
    questions: list[Question] = Field(default_factory=list, max_length=3)

    @model_validator(mode="after")
    def validate_readiness(self) -> Intent:
        if not self.questions and not (self.role and self.location and self.country):
            raise ValueError("Ask targeted questions for missing role, location or country")
        if len({q.topic.casefold() for q in self.questions}) != len(self.questions):
            raise ValueError("Use distinct clarification topics")
        return self


class SearchPlan(Scope):
    role: ShortText
    location: ShortText
    country: Annotated[str, StringConstraints(pattern=r"^[A-Z]{2}$")]
    title_variants: list[ShortText] = Field(max_length=4)
    window_days: Days
    target: Target
    broadening: list[Literal["equivalent_title", "window_up_to_60_days"]]
    assumptions: list[ShortText]


def make_plan(intent: Intent) -> SearchPlan:
    if intent.questions or not (intent.role and intent.location and intent.country):
        raise IntakeError("The search scope still needs clarification")
    variants = list({title.casefold(): title for title in reversed(intent.title_variants)}.values())
    variants = [title for title in reversed(variants) if title.casefold() != intent.role.casefold()]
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
Return a canonical specific role, a location, and ISO alpha-2 country when clear.
Ask 1–3 concrete questions for unresolved role, geographic scope or conflicting constraints.
A broad role without discipline is ambiguous. When only a state or region is named and
the intended coverage is unspecified, ask whether to search the whole region or a city.
Ask this separately from any unresolved role question. An expressly statewide or
region-wide search is clear. Infer country from an unambiguous
city or region only, and record the inference. Do not ask about optional seniority,
work arrangement, currency, date window or target when absent. Use null for absent preferences.
Retain confirmed scope and explicit requirements. Include explicit requirements as short
verbatim substrings in constraints. For vague answers ask only a targeted follow-up
for the unresolved topic, with more specific wording. If an answer conflicts with a prior
explicit requirement, ask which to honor. An explicit correction in a later answer can resolve it.
Offer only interchangeable titles or spelling variants at the same seniority and
specialization. Omit neighboring or narrower disciplines and honor exact-title constraints.
Do not guess a missing discipline or city. Never initiate a search.
"""


def configured_intake(model_id: str, api_key: str) -> IntakeModel:
    model = gemini_model(model_id, api_key).with_structured_output(
        Intent,
        method="json_schema",
        include_raw=True,
    )

    def invoke(prompt: str) -> object:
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

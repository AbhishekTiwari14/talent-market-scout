"""Deterministic synthetic inputs for the real market brief graph."""

import json
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta

import httpx
from langchain_core.messages import AIMessage
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver

from scout.adzuna import Adzuna
from scout.analysis import AnalysisDependencies, ModelReply
from scout.runner import IntakeRunner
from scout.search import SearchDependencies, SearchLimits

COMPENSATION = "Data Analyst, Bangalore"
CLARIFICATION = "Engineer, Texas"
SPARSE = "Senior Backend Engineer, Bengaluru, India, hybrid"
EXAMPLES = (COMPENSATION, CLARIFICATION, SPARSE)
DEMO_DATE = datetime(2026, 1, 15, 12, tzinfo=UTC)


def _intake(request: str, prompt: str) -> object:
    payload = json.JSONDecoder().raw_decode(prompt[prompt.index('{"request"') :])[0]
    if request == CLARIFICATION:
        answers = " ".join(item["answer"] for item in payload["clarifications"]).casefold()
        role = "Software Engineer" if "software" in answers else None
        city = "Austin" if "austin" in answers else None
        region = not city and ("statewide" in answers or "all of texas" in answers)
        return {
            "role": role,
            "location": city or "Texas",
            "country": "US",
            "geographic_scope": "city" if city else "region" if region else "unresolved",
            "geographic_evidence": city or "Texas",
            "questions": [
                question
                for missing, question in (
                    (
                        not role,
                        {
                            "topic": "discipline",
                            "text": "Which engineering discipline do you mean?",
                        },
                    ),
                    (
                        not (city or region),
                        {"topic": "geography", "text": "All of Texas or a particular city?"},
                    ),
                )
                if missing
            ],
        }
    sparse = request == SPARSE
    return {
        "role": "Senior Backend Engineer" if sparse else "Data Analyst",
        "location": "Bengaluru" if sparse else "Bangalore",
        "country": "IN",
        "geographic_scope": "city",
        "geographic_evidence": "Bengaluru" if sparse else "Bangalore",
        "seniority": "Senior" if sparse else None,
        "work_arrangement": "hybrid" if sparse else None,
    }


def _select(tool: BaseTool, prompt: str) -> AIMessage:
    permitted = json.JSONDecoder().raw_decode(prompt[prompt.index("{") :])[0]["permitted"]
    args = {
        key: permitted[key] for key in ("country", "location", "geographic_scope", "max_days_old")
    }
    return AIMessage(
        content="",
        tool_calls=[
            {
                "name": tool.name,
                "id": "synthetic-search",
                "args": {**args, "title": permitted["titles"][0]},
            }
        ],
    )


def _postings(request: str, location: str) -> list[dict[str, object]]:
    sparse = request == SPARSE
    india = request != CLARIFICATION
    size, title = {
        COMPENSATION: (32, "Data Analyst"),
        CLARIFICATION: (8, "Software Engineer"),
        SPARSE: (4, "Senior Backend Engineer"),
    }[request]
    area = ["India", "Karnataka", location] if india else ["United States", "Texas", "Austin"]
    rows: list[dict[str, object]] = []
    for number in range(size):
        skill = "SQL" if request == COMPENSATION else "Python"
        body = f"{skill} required. "
        if number % 2 == 0:
            body += "PostgreSQL required. "
        if number % 3 == 0:
            body += "AWS required. "
        if sparse:
            body += "This is a hybrid role. "
        if request == COMPENSATION and number < 16:
            body += f"Advertised salary: INR {800000 + number * 50000:,} per year. "
        if request == CLARIFICATION and number == 0:
            body += "Advertised salary: $80,000. "
        rows.append(
            {
                "id": f"scout-demo-{number + 1:03}",
                "title": title,
                "description": f"{body} Synthetic requisition {number + 1}.",
                "company": {"display_name": f"Example Employer {number % 11 + 1:02}"},
                "location": {"display_name": location, "area": area},
                "created": (DEMO_DATE - timedelta(days=number % 18)).isoformat(),
            }
        )
    return rows


def _extract(prompt: str) -> ModelReply:
    payload = json.loads(prompt[prompt.index("{") :])
    unknown = {"verdict": "unknown"}

    def match(source: str, quote: str) -> dict[str, object]:
        return {"verdict": "match", "evidence": {"source": source, "quote": quote}}

    rows = []
    for item in payload["postings"]:
        title, body = item["title"], item["description"]
        pay_quote = next(
            (
                part.removeprefix("Advertised salary: ")
                for part in body.split(". ")
                if part.startswith("Advertised salary: ")
            ),
            None,
        )
        rows.append(
            {
                "posting_id": item["posting_id"],
                "role": match("title", title),
                "geography": match("location", item["location"].split(",")[0]),
                "seniority": match("title", "Senior") if title.startswith("Senior ") else unknown,
                "work_arrangement": (
                    match("description", "This is a hybrid role.") if "hybrid" in body else unknown
                ),
                "constraints": [unknown for _ in payload["scope"]["constraints"]],
                "skills": [
                    {
                        "name": name,
                        "evidence": {"source": "description", "quote": f"{name} required"},
                    }
                    for name in ("SQL", "Python", "PostgreSQL", "AWS")
                    if f"{name} required" in body
                ],
                "salary": {
                    "quote": pay_quote,
                    "currency": "INR" if pay_quote.startswith("INR") else None,
                    "period": "year" if "year" in pay_quote else None,
                }
                if pay_quote
                else None,
            }
        )
    return ModelReply({"rows": rows})


@contextmanager
def demo_runner(saver: BaseCheckpointSaver[str], request: str) -> Iterator[IntakeRunner]:
    def handle(call: httpx.Request) -> httpx.Response:
        location = call.url.params.get("where") or "Texas"
        rows = _postings(request, location)
        return httpx.Response(200, json={"count": len(rows), "results": rows})

    with httpx.Client(transport=httpx.MockTransport(handle), trust_env=False) as client:
        deps = SearchDependencies(
            Adzuna(client, "synthetic-id", "synthetic-key", lambda: None),
            _select,
            AnalysisDependencies(_extract),
            SearchLimits(http_attempts=3, retries=0, pages_total=3),
            provenance="synthetic",
        )
        yield IntakeRunner(
            lambda prompt: _intake(request, prompt), saver, deps, clock=lambda: DEMO_DATE
        )

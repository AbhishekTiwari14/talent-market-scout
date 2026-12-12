"""Validated search and normalized posting data."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from time import perf_counter
from typing import Annotated, Literal

import httpx
from langchain_core.tools import BaseTool, tool
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    field_validator,
)

SearchText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]


class ProbeError(RuntimeError):
    """A diagnostic safe to present without provider payloads."""


class SearchArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)
    country: Literal["in", "us"]
    title: SearchText
    location: SearchText

    @field_validator("title", "location")
    @classmethod
    def plain_search_text(cls, value: str) -> str:
        if not all(char.isalnum() or char in " ,.-+" for char in value):
            raise ValueError("Use plain title and location text")
        if not any(char.isalpha() for char in value):
            raise ValueError("Search text must contain a letter")
        return value


class DisplayName(BaseModel):
    display_name: str | None = None


class Posting(BaseModel):
    model_config = ConfigDict(coerce_numbers_to_str=True)
    id: SearchText
    title: Annotated[str, Field(min_length=1)]
    description: str = ""
    company: DisplayName | None = None
    location: DisplayName | None = None
    created: datetime | None = None
    salary_min: float | None = None
    salary_max: float | None = None
    salary_is_predicted: bool | None = None
    salary_currency: str | None = None
    salary_period: str | None = None

    @field_validator("salary_is_predicted", mode="before")
    @classmethod
    def parse_prediction_flag(cls, value: object) -> bool | None:
        if value in (True, 1, "1"):
            return True
        if value in (False, 0, "0"):
            return False
        return None


class SearchPage(BaseModel):
    count: Annotated[int, Field(ge=0)]
    results: list[Posting]


@dataclass(frozen=True)
class SearchResult:
    status: int
    latency_ms: int
    page: SearchPage


class Adzuna:
    def __init__(
        self,
        client: httpx.Client,
        app_id: str,
        app_key: str,
        reserve_request: Callable[[], None],
    ) -> None:
        self._client = client
        self._app_id = app_id
        self._app_key = app_key
        self._reserve_request = reserve_request

    def search(self, args: SearchArgs) -> SearchResult:
        self._reserve_request()
        started = perf_counter()
        try:
            response = self._client.get(
                f"https://api.adzuna.com/v1/api/jobs/{args.country}/search/1",
                params={
                    "app_id": self._app_id,
                    "app_key": self._app_key,
                    "what": args.title,
                    "where": args.location,
                    "results_per_page": 20,
                },
                headers={"Accept": "application/json"},
                follow_redirects=False,
            )
        except httpx.TimeoutException:
            raise ProbeError("Adzuna request timed out") from None
        except httpx.HTTPError:
            raise ProbeError("Adzuna transport failed") from None
        latency = round((perf_counter() - started) * 1000)
        if response.status_code != 200:
            raise ProbeError(f"Adzuna HTTP {response.status_code} ({latency} ms)")
        try:
            page = SearchPage.model_validate_json(response.content)
        except ValidationError as error:
            fields = ", ".join(
                f"{'.'.join(map(str, issue['loc'])) or 'body'}: {issue['type']}"
                for issue in error.errors(include_input=False, include_context=False)[:8]
            )
            raise ProbeError(
                f"Adzuna HTTP 200 returned an invalid payload ({latency} ms): {fields}"
            ) from None
        return SearchResult(response.status_code, latency, page)


def search_tool(adapter: Adzuna) -> BaseTool:
    @tool(args_schema=SearchArgs, response_format="content_and_artifact")
    def search_adzuna(
        country: Literal["in", "us"], title: str, location: str
    ) -> tuple[str, SearchResult]:
        """Search one page of Adzuna jobs using a role title and city in the specified country."""
        result = adapter.search(SearchArgs(country=country, title=title, location=location))
        return "Adzuna search completed.", result

    return search_adzuna

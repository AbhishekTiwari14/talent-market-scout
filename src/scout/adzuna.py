"""Validated search and normalized posting data."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from time import perf_counter, sleep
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
    model_validator,
)

SearchText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]
Market = Literal[
    "gb",
    "us",
    "at",
    "au",
    "be",
    "br",
    "ca",
    "ch",
    "de",
    "es",
    "fr",
    "in",
    "it",
    "mx",
    "nl",
    "nz",
    "pl",
    "sg",
    "za",
]
Geo = Literal["city", "region", "country"]


class ProbeError(RuntimeError):
    """A diagnostic safe to present without provider payloads."""


class ProviderError(ProbeError):
    def __init__(self, reason: str, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.reason = reason
        self.status = status


class SearchArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)
    country: Market
    title: SearchText
    location: SearchText | None
    geographic_scope: Geo = "city"
    max_days_old: Annotated[int, Field(strict=True, ge=1, le=365)] | None = None

    @model_validator(mode="after")
    def matching_scope(self) -> SearchArgs:
        if (self.location is None) != (self.geographic_scope == "country"):
            raise ValueError("Only a country-wide query omits the location")
        return self

    @field_validator("title", "location")
    @classmethod
    def plain_search_text(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not all(char.isalnum() or char in " ,.-+#'’&()" for char in value):
            raise ValueError("Use plain title and location text")
        if not any(char.isalpha() for char in value):
            raise ValueError("Search text must contain a letter")
        return value


class DisplayName(BaseModel):
    display_name: str | None = None
    area: list[str] = Field(default_factory=list)

    @field_validator("area", mode="before")
    @classmethod
    def missing_area(cls, value: object) -> object:
        return [] if value is None else value


class Posting(BaseModel):
    model_config = ConfigDict(coerce_numbers_to_str=True)
    id: SearchText
    title: Annotated[str, Field(min_length=1)]
    description: str = ""
    company: DisplayName | None = None
    location: DisplayName | None = None
    redirect_url: str | None = None
    created: datetime | str | None = None
    salary_min: float | None = None
    salary_max: float | None = None
    salary_is_predicted: bool | None = None
    salary_currency: str | None = None
    salary_period: str | None = None

    @field_validator("description", mode="before")
    @classmethod
    def missing_description(cls, value: object) -> object:
        return "" if value is None else value

    @field_validator("created", mode="before")
    @classmethod
    def preserve_invalid_date(cls, value: object) -> object:
        if isinstance(value, str):
            try:
                return datetime.fromisoformat(value)
            except ValueError:
                return value
        if value is None or isinstance(value, datetime):
            return value
        return "invalid date"

    @field_validator("salary_is_predicted", mode="before")
    @classmethod
    def parse_prediction_flag(cls, value: object) -> bool | None:
        if value in (True, 1, "1"):
            return True
        if value in (False, 0, "0"):
            return False
        return None


class _PageEnvelope(BaseModel):
    count: Annotated[int, Field(ge=0)]
    results: list[object]

    @field_validator("count", mode="before")
    @classmethod
    def numeric_count(cls, value: object) -> object:
        if isinstance(value, bool):
            raise ValueError("Provider count must be numeric")
        return value


class SearchPage(BaseModel):
    count: Annotated[int, Field(ge=0)]
    results: list[Posting]


@dataclass(frozen=True)
class SearchResult:
    status: int
    latency_ms: int
    page: SearchPage
    retries: tuple[str, ...] = ()
    rejected_rows: int = 0


def _decode_page(content: bytes) -> tuple[SearchPage, int]:
    try:
        envelope = _PageEnvelope.model_validate_json(content)
    except ValidationError:
        raise ProviderError(
            "invalid_payload", "Adzuna HTTP 200 returned an invalid payload", 200
        ) from None
    accepted = []
    for row in envelope.results:
        try:
            accepted.append(Posting.model_validate(row))
        except ValidationError:
            continue
    if envelope.results and not accepted:
        raise ProviderError(
            "invalid_payload", "Adzuna HTTP 200 contained no valid posting rows", 200
        )
    return SearchPage(count=envelope.count, results=accepted), len(envelope.results) - len(accepted)


def retry_delay(value: str | None, attempt: int, now: Callable[[], datetime]) -> float:
    if not value:
        return float(2**attempt)
    try:
        return float(max(0, int(value)))
    except ValueError:
        try:
            date = parsedate_to_datetime(value)
            return max(0.0, (date.replace(tzinfo=date.tzinfo or UTC) - now()).total_seconds())
        except (ValueError, TypeError, OverflowError):
            return float(2**attempt)


class Adzuna:
    def __init__(
        self,
        client: httpx.Client,
        app_id: str,
        app_key: str,
        reserve_request: Callable[[], None],
        *,
        wait: Callable[[float], None] = sleep,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._client = client
        self._app_id = app_id
        self._app_key = app_key
        self._reserve_request = reserve_request
        self._wait = wait
        self._now = now
        self.requests = 0

    def search(
        self,
        args: SearchArgs,
        *,
        page: int = 1,
        size: int = 20,
        retries: int = 0,
        reserve_attempt: Callable[[], None] = lambda: None,
    ) -> SearchResult:
        if not (page >= 1 and 1 <= size <= 50 and 0 <= retries <= 2):
            raise ValueError("Invalid internal page or retry limits")
        started = perf_counter()
        params: dict[str, str | int] = {
            "app_id": self._app_id,
            "app_key": self._app_key,
            "what": args.title,
            "results_per_page": size,
        }
        if args.location is not None:
            params["location1" if args.geographic_scope == "region" else "where"] = args.location
        if args.max_days_old is not None:
            params["max_days_old"] = args.max_days_old
        issues: list[str] = []
        for attempt in range(retries + 1):
            reserve_attempt()
            self._reserve_request()
            self.requests += 1
            try:
                response = self._request(args.country, page, params)
            except ProviderError as error:
                failure = error
                delay = float(2**attempt)
            else:
                if response.status_code == 200:
                    latency = round((perf_counter() - started) * 1000)
                    result, rejected = _decode_page(response.content)
                    return SearchResult(200, latency, result, tuple(issues), rejected)
                status = response.status_code
                reason = (
                    "authentication"
                    if status in {401, 403, 410}
                    else "rate_limited"
                    if status == 429
                    else "server_error"
                    if 500 <= status < 600
                    else "http_error"
                )
                failure = ProviderError(reason, f"Adzuna HTTP {status}", status)
                delay = retry_delay(response.headers.get("Retry-After"), attempt, self._now)
            if (
                attempt == retries
                or delay > 30
                or failure.reason
                not in {"timeout", "transport_error", "rate_limited", "server_error"}
            ):
                raise failure from None
            issues.append(failure.reason)
            self._wait(delay)
        raise AssertionError("Bounded request loop must return or raise")

    def _request(self, country: str, page: int, params: dict[str, str | int]) -> httpx.Response:
        try:
            return self._client.get(
                f"https://api.adzuna.com/v1/api/jobs/{country}/search/{page}",
                params=params,
                headers={"Accept": "application/json"},
                follow_redirects=False,
            )
        except httpx.TimeoutException:
            raise ProviderError("timeout", "Adzuna request timed out") from None
        except httpx.HTTPError:
            raise ProviderError("transport_error", "Adzuna transport failed") from None


def search_tool(
    adapter: Adzuna,
    *,
    page: int = 1,
    size: int = 20,
    retries: int = 0,
    reserve_attempt: Callable[[], None] = lambda: None,
) -> BaseTool:
    @tool(args_schema=SearchArgs, response_format="content_and_artifact")
    def search_adzuna(
        country: Market,
        title: str,
        location: str | None,
        geographic_scope: Geo = "city",
        max_days_old: int | None = None,
    ) -> tuple[str, SearchResult]:
        """Search Adzuna for a role. Provide geographic scope and the allowed age in days."""
        args = SearchArgs(
            country=country,
            title=title,
            location=location,
            geographic_scope=geographic_scope,
            max_days_old=max_days_old,
        )
        result = adapter.search(
            args,
            page=page,
            size=size,
            retries=retries,
            reserve_attempt=reserve_attempt,
        )
        return "Adzuna search completed.", result

    return search_adzuna

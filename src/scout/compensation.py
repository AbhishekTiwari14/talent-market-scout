"""Advertised compensation normalization for Phase 5."""

from __future__ import annotations

import re
from decimal import Decimal
from typing import Annotated

import pycountry
from pydantic import Field, model_validator

from scout.evidence import Decision, Salary
from scout.intake import Schema
from scout.postings import Pay, StoredPosting

MARKET_CURRENCIES = dict.fromkeys(("AT", "BE", "DE", "ES", "FR", "IT", "NL"), "EUR") | {
    "AU": "AUD",
    "BR": "BRL",
    "CA": "CAD",
    "CH": "CHF",
    "GB": "GBP",
    "IN": "INR",
    "MX": "MXN",
    "NZ": "NZD",
    "PL": "PLN",
    "SG": "SGD",
    "US": "USD",
    "ZA": "ZAR",
}
ANNUAL_FACTORS = {"year": 1, "month": 12, "week": 52}
HOURS_PER_WEEK = 40
WEEKS_PER_YEAR = 52
_AMOUNT = re.compile(
    r"(?<![\w.,])(?P<number>\d+(?:,\d+)*(?:\.\d+)?)"
    r"\s*(?P<scale>crores?|lakhs?|lpa|[km])?\b",
    re.I,
)
_GROUPING = re.compile(r"(?:\d+|\d{1,3}(?:,\d{3})+|\d{1,2}(?:,\d{2})+,\d{3})")
_RANGE = re.compile(r"\s*(?:-|–|—|to)\s*(?:[A-Z]{3}\s*|(?:US|CA|AU)\$\s*)?[$€£₹]?\s*", re.I)
_SCALES = {"k": 1000, "m": 1000000, "lakh": 100000, "lpa": 100000, "crore": 10000000}
_OPEN = re.compile(
    r"\b(?:up to|from|starting at|at least|minimum|maximum|or more)\b|\d\s*\+|[<>≤≥]",
    re.I,
)
_HOURS = re.compile(r"\b(\d{1,2}(?:\.\d+)?)\s*(?:hours?|hrs?)\s*(?:per|a|/)\s*week\b", re.I)
_FULL = re.compile(r"\bfull[- ]time\b", re.I)
_PART = re.compile(r"\b(?:part[- ]time|on[- ]call|variable hours|not full[- ]time)\b", re.I)
_UNFIXED_HOURS = re.compile(
    r"(?:\d\s*(?:[-–—]|to)\s*|\b(?:up to|at least|approximately|fewer than)\s+)"
    r"\d+(?:\.\d+)?\s*(?:hours?|hrs?)\b",
    re.I,
)
_US = r"(?:United States(?: of America)?|U\.?S\.?A\.?|U\.?S\.?)"
_US_WORK = re.compile(
    rf"\b(?:work location\s*:\s*[^;\n]{{0,65}}?|(?:role|position) (?:is )?based in\s+"
    rf"|remote (?:within|in|from)\s+|must (?:reside|work|be based) in\s+"
    rf"(?:the\s+)?){_US}(?![\w-])",
    re.I,
)
_US_ONLY = re.compile(rf"\b{_US}\s+only\b(?!\s+(?:if|when|for)\b)", re.I)
_US_PAY = re.compile(rf"\b{_US}\s+(?:base\s+)?(?:salary|pay|compensation)\b", re.I)
_INTERNATIONAL = re.compile(
    r"\b(?:global|worldwide|international|multinational|outside|vary by|varies by|"
    r"depending on (?:country|location)|multiple countries|canada|canadian|mexico|europe|"
    r"india|uk|united kingdom|australia|offshore|foreign currency|other countr\w+|"
    r"brazil|asia|latin america|emea|apac|other locations?|second location)\b"
    r"|\b(?:CAD|AUD|NZD|EUR|GBP|INR|SGD|HKD|JPY|MXN)\b|[€£₹]",
    re.I,
)
_WORK_SCOPE_CONFLICT = re.compile(r"^\s*(?:[/,]|\band\b|\bor\b)", re.I)
_SCOPE_NEGATION = re.compile(r"\b(?:not|except|excluding|outside)\b", re.I)


def _bare_dollar(quote: str) -> bool:
    return (
        "$" in quote
        and not re.search(r"[^\W\d_]\$|[€£₹¥₩₽₱]", quote)
        and not any(
            pycountry.currencies.get(alpha_3=code) for code in re.findall(r"\b[A-Z]{3}\b", quote)
        )
    )


class PayEvidence(Schema):
    advertised: Salary | None
    provider_observations: tuple[Pay, ...]
    provider_conflict: bool
    strict_verified: bool
    original_amounts: tuple[Decimal, ...] = ()
    inferred_currency: str | None = None
    inference_reason: str | None = None
    inference_evidence: tuple[str, ...] = ()
    factor: Annotated[Decimal, Field(gt=0)] | None = None
    annual_amount: Annotated[Decimal, Field(gt=0)] | None = None
    annualization: str | None = None
    schedule_evidence: tuple[str, ...] = ()
    exclusions: tuple[str, ...] = ()

    @property
    def effective_currency(self) -> str | None:
        return self.inferred_currency or (self.advertised.currency if self.advertised else None)

    @model_validator(mode="after")
    def consistent(self) -> PayEvidence:
        if not (
            bool(self.inferred_currency)
            == bool(self.inference_reason)
            == bool(self.inference_evidence)
        ):
            raise ValueError("Currency inference requires its reason")
        if self.inferred_currency and (
            not self.advertised
            or self.advertised.currency
            or not self.advertised.period
            or not _bare_dollar(self.advertised.quote)
            or self.inferred_currency != "USD"
        ):
            raise ValueError("Inferred currency requires an eligible advertised dollar quote")
        if self.inferred_currency and (
            len(self.inference_evidence) != 2
            or not _US_WORK.search(self.inference_evidence[0])
            or not (
                _US_ONLY.search(self.inference_evidence[1])
                or _US_PAY.search(self.inference_evidence[1])
            )
        ):
            raise ValueError("Inferred USD requires explicit US work and pay scope")
        if self.strict_verified and not (
            self.advertised and self.advertised.currency and self.advertised.period
        ):
            raise ValueError("Strict pay requires verified currency and period")
        if self.annual_amount is not None:
            if (
                not self.advertised
                or not self.advertised.period
                or self.factor is None
                or self.exclusions
                or not self.annualization
                or not (self.strict_verified or self.inferred_currency)
                or not self.effective_currency
                or self.provider_conflict
                or len(self.original_amounts) not in (1, 2)
                or min(self.original_amounts) <= 0
                or tuple(sorted(self.original_amounts)) != self.original_amounts
                or self.annual_amount
                != sum(self.original_amounts, Decimal(0)) / len(self.original_amounts) * self.factor
            ):
                raise ValueError("Annual compensation must match the verified observations")
            original, error = amounts(self.advertised.quote)
            factor, method, _ = _annualization(
                self.advertised.period, " ".join(self.schedule_evidence)
            )
            if (
                error
                or original != self.original_amounts
                or (self.factor, self.annualization) != (factor, method)
            ):
                raise ValueError(
                    "Annualization must match the advertised pay and schedule evidence"
                )
        return self


def amounts(quote: str) -> tuple[tuple[Decimal, ...], str | None]:
    hits = list(_AMOUNT.finditer(quote))
    values: list[Decimal] = []
    scales = [_SCALES.get((hit["scale"] or "").casefold().removesuffix("s"), 1) for hit in hits]
    for hit, scale in zip(hits, scales, strict=True):
        number = hit["number"]
        if not _GROUPING.fullmatch(number.split(".")[0]):
            return (), "invalid_number_grouping"
        value = Decimal(number.replace(",", "")) * scale
        prefix = quote[: hit.start()].rstrip()
        # A range separator belongs between two observations. A leading sign
        # or a second sign after the separator belongs to the amount.
        if re.search(r"[-−]\s*(?:[$€£₹]\s*)?$", prefix):
            between = quote[hits[0].end() : hit.start()] if values else ""
            if not values or "−" in between or between.count("-") != 1 or "to" in between.lower():
                value = -value
        values.append(value)
    parsed = tuple(values)
    if (len(hits) == 1 and _OPEN.search(quote)) or (
        len(hits) == 1 and re.search(r"\d\s*[-–—](?!\s*(?:hour|week|month|year))", quote, re.I)
    ):
        return parsed, "open_or_one_sided_range"
    if (
        not hits
        or len(hits) > 2
        or (len(hits) == 2 and not _RANGE.fullmatch(quote[hits[0].end() : hits[1].start()]))
    ):
        return parsed, "ambiguous_amounts"
    if min(parsed) <= 0:
        return parsed, "nonpositive_amount"
    if len(parsed) == 2:
        first, last = parsed
        first_scale, last_scale = scales
        if first_scale == 1 < last_scale and first < last_scale and "," not in hits[0]["number"]:
            # A terminal unit can apply to both abbreviated bounds. A repeated
            # currency marker or full-size magnitude makes that reading unsafe.
            between = quote[hits[0].end() : hits[1].start()]
            if not re.fullmatch(r"\s*(?:-|–|—|to)\s*", between, re.I) or last >= last_scale**2:
                return parsed, "ambiguous_range_units"
            parsed = first * last_scale, last
        elif last_scale == 1 < first_scale and last < first_scale and "," not in hits[1]["number"]:
            return parsed, "ambiguous_range_units"
        if parsed[0] > parsed[1]:
            return parsed, "reversed_range"
    return parsed, None


def _annualization(
    period: str | None, description: str
) -> tuple[Decimal | None, str | None, tuple[str, ...]]:
    if period in ANNUAL_FACTORS:
        factor = ANNUAL_FACTORS[period]
        return Decimal(factor), f"{period} × {factor}", ()
    full_time = _FULL.search(description)
    if (
        period != "hour"
        or not full_time
        or _PART.search(description)
        or _UNFIXED_HOURS.search(description)
    ):
        return None, None, ()
    hours_spans = list(_HOURS.finditer(description))
    explicit = {Decimal(hit[1]) for hit in hours_spans}
    if len(explicit) > 1 or (explicit and not 0 < min(explicit) <= 60):
        return None, None, ()
    hours = next(iter(explicit), Decimal(HOURS_PER_WEEK))
    source = "advertised" if explicit else "assumed"
    method = f"{hours} {source} hours/week × {WEEKS_PER_YEAR} weeks/year"
    return hours * WEEKS_PER_YEAR, method, (full_time[0], *(hit[0] for hit in hours_spans))


def _us_currency_evidence(description: str) -> tuple[str, ...]:
    work_scope = _US_WORK.search(description)
    pay_scope = _US_ONLY.search(description) or _US_PAY.search(description)
    if not work_scope or not pay_scope or _INTERNATIONAL.search(description):
        return ()
    previous = re.split(r"[.!?;\n]", description[: work_scope.start()])[-1]
    if _SCOPE_NEGATION.search(previous) or _WORK_SCOPE_CONFLICT.search(
        description[work_scope.end() :]
    ):
        return ()
    return work_scope[0], pay_scope[0]


def compensation(
    item: StoredPosting, decision: Decision | None, currency: str | None
) -> PayEvidence:
    post = item.posting
    advertised = decision.salary if decision else None
    strict = bool(decision and decision.salary_comparable)
    observations = item.pay_observations or [Pay.model_validate(post.model_dump())]
    observations = sorted(observations, key=lambda pay: pay.model_dump_json())
    exclusions = []
    original: tuple[Decimal, ...] = ()
    factor = None
    method = None
    inferred = None
    inference_reason = None
    inference_evidence: tuple[str, ...] = ()
    schedule_evidence: tuple[str, ...] = ()
    if not decision or decision.relevance != "relevant":
        exclusions.append("outside_verified_relevant_market")
    if advertised is None:
        numeric = [p for p in observations if p.salary_min is not None or p.salary_max is not None]
        if numeric and all(p.salary_is_predicted is True for p in numeric):
            exclusions.append("prediction_only")
        elif numeric:
            exclusions.append("provider_numbers_without_verified_advertisement")
        else:
            exclusions.append("no_verified_advertised_pay")
    else:
        original, error = amounts(advertised.quote)
        if error:
            exclusions.append(error)
        if item.salary_conflict:
            exclusions.append("conflicting_compensation")
        structured_currencies = {
            p.salary_currency.upper()
            for p in observations
            if p.salary_currency and p.salary_is_predicted is not True
        }
        if advertised.currency and structured_currencies - {advertised.currency}:
            exclusions.append("conflicting_currency")
        description = post.description[:2100]
        if (
            decision
            and decision.relevance == "relevant"
            and currency == "USD"
            and decision.geography.verdict == "match"
            and advertised.currency is None
            and _bare_dollar(advertised.quote)
            and advertised.period
            and not structured_currencies - {"USD"}
            and not item.salary_conflict
            and not any(
                "salary" in issue and issue != "unknown_salary_currency"
                for issue in decision.field_issues
            )
            and (inference_evidence := _us_currency_evidence(description))
        ):
            inferred = "USD"
            inference_reason = "Bare dollar sign with explicit US work and US-only or US pay scope."
        effective = advertised.currency or inferred
        if not effective:
            exclusions.append("unknown_currency")
        elif effective != currency:
            exclusions.append("outside_reporting_currency" if currency else "no_reporting_currency")
        if not strict and not inferred and advertised.currency and advertised.period:
            exclusions.append("strict_evidence_not_verified")
        factor, method, schedule_evidence = _annualization(advertised.period, description)
        if factor is None:
            exclusions.append(
                "unknown_period"
                if not advertised.period
                else "unsafe_hourly_schedule"
                if advertised.period == "hour"
                else "unsupported_period"
            )
    return PayEvidence(
        advertised=advertised,
        provider_observations=tuple(observations),
        provider_conflict=item.salary_conflict,
        strict_verified=strict,
        original_amounts=original,
        inferred_currency=inferred,
        inference_reason=inference_reason,
        inference_evidence=inference_evidence,
        factor=factor,
        annualization=method,
        schedule_evidence=schedule_evidence,
        annual_amount=(
            sum(original, Decimal(0)) / len(original) * factor
            if not exclusions and factor
            else None
        ),
        exclusions=tuple(exclusions),
    )


def percentile(values: list[Decimal], p: Decimal) -> Decimal:
    """Linear interpolation on the globally pooled observations."""
    ordered = sorted(values)
    position = (len(ordered) - 1) * p
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)

"""Conservative posting identity, evidence merging and provisional relevance."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from typing import Literal

import httpx
from pydantic import BaseModel, Field

from scout.adzuna import Posting
from scout.intake import SearchPlan

Relevance = Literal["relevant", "uncertain", "excluded"]


def normalized(text: str) -> str:
    return " ".join(re.findall(r"[^\W_]+|[+#]", unicodedata.normalize("NFKC", text).casefold()))


def matches(phrase: str, text: str) -> bool:
    words = normalized(phrase)
    return bool(words and f" {words} " in f" {normalized(text)} ")


def safe_url(value: str | None) -> str | None:
    if not value:
        return None
    try:
        url = httpx.URL(value)
    except (httpx.InvalidURL, ValueError):
        return None
    if url.scheme not in {"https", "http"} or not url.host or url.userinfo:
        return None
    # Identity-bearing query URLs are not safe dedup keys. Do not persist tokens.
    if any(
        not key.lower().startswith("utm_") and key.lower() not in {"gclid", "fbclid"}
        for key in url.params
    ):
        return None
    return str(url.copy_with(query=None, fragment=None))


def canonical_url(value: str | None) -> str | None:
    if not value:
        return None
    url = httpx.URL(value)
    path = url.path.rstrip("/")
    if not re.search(
        r"/(?:jobs?|postings?|positions?|details|requisitions?)/(?:[^/]+/)*[^/]*\d[^/]*$",
        path,
        re.IGNORECASE,
    ):
        return None
    return str(url.copy_with(path=path))


class Origin(BaseModel):
    provider: Literal["adzuna"] = "adzuna"
    provider_id: str
    country: str
    round: int
    page: int
    url: str | None


class Pay(BaseModel):
    salary_min: float | None
    salary_max: float | None
    salary_is_predicted: bool | None
    salary_currency: str | None
    salary_period: str | None


class StoredPosting(BaseModel):
    posting: Posting
    origins: list[Origin]
    pay_observations: list[Pay] = Field(default_factory=list)
    fingerprints: list[str] = Field(default_factory=list)
    salary_conflict: bool = False


def fingerprint(posting: Posting) -> str | None:
    employer = posting.company.display_name if posting.company else None
    location = posting.location.display_name if posting.location else None
    body = normalized(posting.description)
    if not employer or not location or len(body) < 180 or len(set(body.split())) < 24:
        return None
    fields = [normalized(employer), normalized(posting.title), normalized(location), body]
    if not all(fields):
        return None
    return hashlib.sha256("\0".join(fields).encode()).hexdigest()


def add_page(
    previous: dict[str, StoredPosting],
    rows: list[Posting],
    country: str,
    round_no: int,
    page: int,
) -> tuple[dict[str, StoredPosting], list[str], list[str], int]:
    postings = previous.copy()
    ids: dict[str, str] = {}
    urls: dict[str, str] = {}
    fingerprints: dict[str, str] = {}

    def index(key: str, posting: Posting, origins: list[Origin]) -> None:
        for item in origins:
            ids[f"{item.country}:{item.provider_id}"] = key
            if url := canonical_url(item.url):
                urls.setdefault(url, key)
        if signature := fingerprint(posting):
            fingerprints.setdefault(signature, key)

    for key, item in postings.items():
        index(key, item.posting, item.origins)
        for prior in item.fingerprints:
            fingerprints.setdefault(prior, key)

    discovered: list[str] = []
    touched: list[str] = []
    duplicates = 0
    for raw in rows:
        row = raw.model_copy(update={"redirect_url": safe_url(raw.redirect_url)})
        identity = f"{country}:{row.id}"
        by_url = canonical_url(row.redirect_url)
        by_text = fingerprint(row)
        existing = ids.get(identity)
        if existing is None and by_url:
            existing = urls.get(by_url)
        if existing is None and by_text:
            existing = fingerprints.get(by_text)
        origin = Origin(
            provider_id=row.id, country=country, round=round_no, page=page, url=row.redirect_url
        )
        pay = Pay.model_validate(row.model_dump(), from_attributes=False)
        key = existing or f"adzuna:{identity}"
        if existing is None:
            discovered.append(key)
            item = StoredPosting(
                posting=row,
                origins=[origin],
                pay_observations=[pay],
                fingerprints=[by_text] if by_text else [],
            )
        else:
            duplicates += 1
            old = postings[key]
            data = old.posting.model_dump()
            incoming_data = row.model_dump()
            for field in ("company", "location", "created", "redirect_url"):
                if data[field] is None:
                    data[field] = incoming_data[field]
            for field, incoming in (("company", row.company), ("location", row.location)):
                if incoming and data[field] is not None:
                    stored = data[field]
                    if not stored.get("display_name"):
                        stored["display_name"] = incoming.display_name
                    if len(incoming.area) > len(stored.get("area", [])):
                        stored["area"] = incoming.area
            if len(row.description) > len(old.posting.description):
                data["description"] = row.description
            observations = list(old.pay_observations)
            if pay not in observations:
                observations.append(pay)
            conflict = False
            for field in Pay.model_fields:
                values = {getattr(value, field) for value in observations} - {None}
                data[field] = next(iter(values)) if len(values) == 1 else None
                conflict |= len(values) > 1
            origins = old.origins if origin in old.origins else [*old.origins, origin]
            item = StoredPosting(
                posting=Posting.model_validate(data),
                origins=origins,
                pay_observations=observations,
                fingerprints=list(
                    dict.fromkeys([*old.fingerprints, *([by_text] if by_text else [])])
                ),
                salary_conflict=conflict,
            )
        postings[key] = item
        index(key, row, item.origins)
        index(key, item.posting, item.origins)
        touched.append(key)
    return postings, discovered, list(dict.fromkeys(touched)), duplicates


def provisional_relevance(posting: Posting, plan: SearchPlan) -> Relevance:
    if not any(matches(title, posting.title) for title in [plan.role, *plan.title_variants]):
        return "excluded"
    area = ""
    if posting.location:
        area = ", ".join([posting.location.display_name or "", *posting.location.area])
    if plan.location and not all(matches(part, area) for part in plan.location.split(",")):
        return "uncertain"
    body = f"{posting.title} {posting.description}"
    if plan.seniority and not matches(plan.seniority, posting.title):
        return "uncertain"
    if plan.work_arrangement:
        known_modes = {mode for mode in ("remote", "hybrid", "on-site") if matches(mode, body)}
        if known_modes != {plan.work_arrangement}:
            return "uncertain"
        # An isolated match may occur in negated text. Require affirmative label-like evidence.
        label = re.escape(plan.work_arrangement).replace(r"\-", "[- ]?")
        if not re.search(rf"\b(?:work (?:mode|arrangement)|location)\s*:\s*{label}\b", body, re.I):
            return "uncertain"
    if plan.currency and posting.salary_currency != plan.currency:
        return "uncertain"
    # Arbitrary constraints require interpretation beyond this baseline.
    for constraint in plan.constraints:
        if not (
            matches(constraint, area)
            or (
                plan.work_arrangement
                and normalized(constraint) == normalized(plan.work_arrangement)
            )
        ):
            return "uncertain"
    return "relevant"

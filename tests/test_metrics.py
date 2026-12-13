"""Offline Phase 5 analytical and evidence-contract checks."""

import copy
import json
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest
from pydantic import ValidationError

from scout.adzuna import Posting
from scout.analysis import (
    AnalysisDependencies,
    ModelReply,
    analyse_batch,
    compact,
    make_scope,
    merge_rows,
)
from scout.compensation import amounts
from scout.evidence import decode_extraction
from scout.intake import SearchPlan
from scout.metrics import MarketMetrics, compute_metrics, confidence
from scout.postings import add_page

NOW = datetime(2026, 1, 20, 12, tzinfo=UTC)
PLAN = SearchPlan(
    role="Data Analyst",
    location="Austin, Texas",
    country="US",
    geographic_scope="city",
    title_variants=["Analytics Specialist"],
    window_days=30,
    target=30,
    broadening=[],
    assumptions=[],
)
UNKNOWN = {"verdict": "unknown", "evidence": None}


def assessment(verdict, source, quote):
    return {"verdict": verdict, "evidence": {"source": source, "quote": quote}}


def record(
    index,
    quote=None,
    *,
    text="",
    title="Data Analyst",
    employer="Example Lab",
    location="Austin, Texas",
    created=None,
    predicted=None,
    role="match",
    geography=None,
    unavailable=False,
    issues=(),
    skills=(),
    pay_min=None,
    pay_currency=None,
):
    description = "\n".join(part for part in (text, quote) if part)
    posting = Posting(
        id=str(index),
        title=title,
        description=description,
        created=created,
        company={"display_name": employer} if employer is not None else None,
        location={"display_name": location} if location is not None else None,
        salary_min=pay_min,
        salary_is_predicted=predicted,
        salary_currency=pay_currency,
    )
    row = {
        "posting_id": f"adzuna:us:{index}",
        "role": assessment(role, "title", title) if role != "unknown" else UNKNOWN,
        "geography": geography or UNKNOWN,
        "seniority": (assessment("match", "title", "Senior") if "Senior" in title else UNKNOWN),
        "salary_quote": quote,
        "skills": [
            {"name": name, "evidence": {"source": "description", "quote": span}}
            for name, span in skills
        ],
    }
    return posting, row, unavailable, list(issues)


def sample(records, plan=PLAN, *, total=None, outcome="shortfall", termination="scope_exhausted"):
    seen, _, duplicates = add_page({}, [item[0] for item in records], "us", 1, 1, set())
    postings = {key: row.model_dump(mode="json") for key, row in seen.items()}
    rows = {}
    for _, raw, failed, issues in records:
        key = raw["posting_id"]
        if failed:
            rows[key] = {"status": "failed", "decision": None, "issues": ["missing_evidence"]}
            continue
        decision = decode_extraction(raw, compact(key, postings[key]), make_scope(plan))
        all_issues = sorted(set(decision.field_issues + issues))
        rows[key] = {
            "status": "partial" if all_issues else "validated",
            "decision": decision.model_dump(mode="json"),
            "issues": all_issues,
        }
    state = {
        "source_provenance": "synthetic",
        "plan": plan.model_dump(mode="json"),
        "as_of": NOW.isoformat(),
        "postings": postings,
        "analysis_rows": rows,
        "summary": {"outcome": outcome},
        "termination": termination,
        "search_history": [
            {
                "number": 1,
                "change": "original",
                "call": {
                    "args": {
                        "country": "us",
                        "title": plan.role,
                        "location": plan.location,
                        "geographic_scope": plan.geographic_scope,
                        "max_days_old": plan.window_days,
                    }
                },
                "pages": [
                    {
                        "page": 1,
                        "provider_total": len(records) if total is None else total,
                        "duplicates": duplicates,
                        "raw": len(records),
                        "outcome": "network" if outcome == "unavailable" else "success",
                    }
                ],
            }
        ],
    }
    return state


def fixture_rows():
    return [
        record(1, "USD 20/hour", text="Employment type: Full-time"),
        record(2, "USD 60,000–80,000 annually"),
        record(3, "USD 5,000 monthly"),
        record(4, predicted=True, pay_min=95000),
        record(5),
    ]


def values(metrics, *keys):
    return tuple(metrics.findings.facts[key].value for key in keys)


@pytest.mark.parametrize("foreign", [False, True])
def test_required_five_and_six_advertisement_fixtures(foreign):
    rows = fixture_rows() + ([record(6, "EUR 40,000 annually")] if foreign else [])
    metrics = compute_metrics(sample(rows))
    assert values(metrics, "relevant", "advertised_pay", "strict_comparable") == (
        (6, 4, 3) if foreign else (5, 3, 3)
    )
    assert values(metrics, "disclosure", "strict_coverage") == (
        (Decimal(4) / 6, Decimal("0.5")) if foreign else (Decimal("0.6"), Decimal("0.6"))
    )
    pay = [
        row.pay.annual_amount for row in metrics.evidence.postings.values() if row.pay.annual_amount
    ]
    assert sorted(pay) == [41600, 60000, 70000]
    assert values(metrics, "strict_p25", "strict_median", "strict_p75") == (50800, 60000, 65000)
    assert metrics.findings.compensation.strict.band is None
    assert "assumed" in metrics.evidence.postings["adzuna:us:1"].pay.annualization
    assert metrics.evidence.postings["adzuna:us:4"].pay.exclusions == ("prediction_only",)
    assert metrics.findings.facts["strict_p25"].confidence.level == "Low"


@pytest.mark.parametrize("size", [0, 1, 2, 4, 5])
def test_comparable_sample_minimums(size):
    rows = [record(i, f"USD {i * 10000} annually") for i in range(1, size + 1)]
    metrics = compute_metrics(sample([record(0), *rows]))
    strict = metrics.findings.compensation.strict
    assert len(strict.statistics) == (0 if size == 0 else 1 if size == 1 else 3)
    assert strict.band == ((20000, 40000) if size >= 5 else None)
    if size == 4:
        assert values(metrics, "strict_p25", "strict_median", "strict_p75") == (17500, 25000, 32500)


def test_zero_verified_relevant_and_full_outage():
    empty = compute_metrics(sample([], outcome="zero_results"))
    assert values(empty, "relevant", "disclosure", "strict_coverage", "contextual_coverage") == (
        0,
        None,
        None,
        None,
    )
    assert empty.findings.outlook.label == "Competitive"
    assert empty.findings.outlook.confidence.level == "Low"
    assert "Insufficient evidence" in empty.findings.outlook.reason
    outage = compute_metrics(sample([], outcome="unavailable", termination="provider_error"))
    assert outage.findings.outlook is None
    assert outage.findings.retryable_error
    assert values(outage, "raw", "duplicates") == (0, 0)


@pytest.mark.parametrize(
    ("quote", "expected", "reason"),
    [
        ("₹12,00,000 annually", (1200000,), None),
        ("USD 1,200,000.50 annually", (Decimal("1200000.50"),), None),
        ("USD 60k to USD 80k annually", (60000, 80000), None),
        ("USD 12,0,00 annually", (), "invalid_number_grouping"),
        ("up to USD 80,000 annually", (80000,), "open_or_one_sided_range"),
        ("USD 80,000+ annually", (80000,), "open_or_one_sided_range"),
        ("USD 90,000–80,000 annually", (90000, 80000), "reversed_range"),
        ("USD 0–80,000 annually", (0, 80000), "nonpositive_amount"),
        ("USD -20/hour", (-20,), "nonpositive_amount"),
        ("USD 20 - -30/hour", (20, -30), "ambiguous_amounts"),
        ("USD 20/hour plus USD 5,000 bonus annually", (20, 5000), "ambiguous_amounts"),
    ],
)
def test_salary_amount_syntax(quote, expected, reason):
    assert amounts(quote) == (expected, reason)


def test_allow_verified_indian_currency_and_explicit_hours_and_weekly():
    inr = PLAN.model_copy(update={"currency": "INR"})
    metrics = compute_metrics(sample([record(1, "₹12,00,000 annually")], inr))
    assert values(metrics, "strict_observation") == (1200000,)
    rows = [
        record(1, "USD 20/hour", text="Full time, 37.5 hours per week"),
        record(2, "USD 20/hour", text="Part time, 20 hours per week"),
        record(3, "USD 20/hour", text="Full time, 35 hours per week or 40 hours per week"),
        record(4, "USD 1,000 per week"),
        record(5, "USD 20/hour"),
        record(6, "USD 70,000"),
    ]
    metrics = compute_metrics(sample(rows))
    pay = {key.rsplit(":", 1)[-1]: row.pay for key, row in metrics.evidence.postings.items()}
    assert (pay["1"].annual_amount, pay["4"].annual_amount) == (39000, 52000)
    assert "37.5 hours per week" in pay["1"].schedule_evidence
    assert all("unsafe_hourly_schedule" in pay[key].exclusions for key in ("2", "3", "5"))
    assert pay["6"].exclusions == ("unknown_period",)


def test_contextual_currency_is_separate_and_conservative():
    work = "Work location: Austin, Texas, United States."
    rows = [
        record(1, "$65,000 annually", text=f"{work}\nUS only."),
        record(2, "$70,000 annually", text="US headquarters."),
        record(3, "$72,000 annually", text=f"{work}\nUS only. Pay varies by location."),
        record(4, "$75,000 annually", text=f"{work}\nUS only.", pay_currency="CAD"),
        record(5, "USD 80,000 annually"),
        record(6, "$90,000 CAD annually", text=f"{work}\nUS only."),
    ]
    metrics = compute_metrics(sample(rows))
    assert values(metrics, "advertised_pay", "strict_comparable", "contextual_comparable") == (
        6,
        1,
        2,
    )
    pay = [row.pay for row in metrics.evidence.postings.values()]
    assert pay[0].advertised.currency is None
    assert pay[0].inferred_currency == "USD"
    assert pay[0].inference_evidence == (work.rstrip("."), "US only")
    assert pay[0].annual_amount == 65000
    assert all(pay[i].inferred_currency is None for i in (1, 2, 3, 4, 5))
    assert pay[5].advertised.currency == "CAD"
    assert metrics.findings.compensation.contextual.band is None


def test_contextual_statistics_never_promote_inferred_only_band():
    rows = [
        record(
            i,
            f"${i + 60},000 annually",
            text="Work location: Austin, United States. US only.",
        )
        for i in range(1, 31)
    ]
    metrics = compute_metrics(sample(rows))
    assert values(metrics, "strict_comparable", "contextual_comparable") == (0, 30)
    assert metrics.findings.facts["contextual_median"].confidence.level == "Medium"
    assert metrics.findings.compensation.contextual.band is None


def test_explicit_dollar_prefix_and_multiple_currencies_block_contextual_inference():
    work = "Work location: Austin, United States. US only."
    metrics = compute_metrics(
        sample(
            [
                record(1, "NZ$65,000 annually", text=work),
                record(2, "Salary $65,000 or JPY 900,000 annually", text=work),
                record(3, "Salary $65,000 or USD 70,000 or AED 90,000 annually", text=work),
            ]
        )
    )
    assert values(metrics, "contextual_comparable") == (0,)
    assert all(not row.pay.inferred_currency for row in metrics.evidence.postings.values())


def test_provider_values_and_conflicting_salary_cannot_supply_market_pay():
    state = sample(
        [
            record(1, predicted=False, pay_min=80000),
            record(2, pay_min=70000),
            record(3, "USD 60,000 annually", pay_min=58000, predicted=True),
            record(4, "USD 70,000 annually"),
            record(5, "USD 55,000 annually", pay_currency="CAD"),
            record(6, "Salary USD 60,000 or EUR 50,000 annually"),
        ]
    )
    state["postings"]["adzuna:us:4"]["salary_conflict"] = True
    metrics = compute_metrics(state)
    assert values(metrics, "advertised_pay", "strict_comparable") == (4, 1)
    assert values(metrics, "strict_observation") == (60000,)
    rows = metrics.evidence.postings
    for key in ("adzuna:us:1", "adzuna:us:2"):
        assert rows[key].pay.exclusions == ("provider_numbers_without_verified_advertisement",)
    assert "conflicting_compensation" in rows["adzuna:us:4"].pay.exclusions
    assert "conflicting_currency" in rows["adzuna:us:5"].pay.exclusions
    assert "unknown_currency" in rows["adzuna:us:6"].pay.exclusions


def test_geographic_breakdown_occupational_uncertainty_and_partial_fields():
    rows = [
        record(
            1,
            "USD 50,000 annually",
            text="Skills required: SQL",
            skills=[("SQL", "SQL")],
            issues=["independent_field_problem"],
        ),
        record(2, "USD 99,000 annually", role="unknown"),
        record(3, text="Work locations: Austin or Dallas"),
        record(4, text="Fully remote in United States", location=None),
        record(5, text="Company headquarters in Austin", location=None),
        record(6, text="Work location: Seattle", location=None),
        record(7, unavailable=True),
    ]
    metrics = compute_metrics(sample(rows))
    assert values(metrics, "relevant", "uncertain", "irrelevant", "failed", "analysed") == (
        3,
        2,
        1,
        1,
        6,
    )
    geo = values(
        metrics,
        "geo_local",
        "geo_multi_location",
        "geo_eligible_remote",
        "geo_unresolved",
        "geo_mismatch",
    )
    assert geo == (2, 1, 1, 2, 1)
    assert sum(geo) == len(rows)
    pay = metrics.evidence.postings["adzuna:us:2"].pay
    assert pay.advertised is not None
    assert pay.annual_amount is None
    assert pay.exclusions == ("outside_verified_relevant_market",)
    assert values(metrics, "strict_observation") == (50000,)
    assert metrics.findings.facts[metrics.findings.skills[0]].support_n == 1


def test_skill_alias_employer_and_seniority_ranking():
    rows = [
        record(
            1,
            employer="Example Analytics LLC",
            text="Requirements: Postgres and C/C++.",
            skills=[("Postgres", "Postgres"), ("C++", "C/C++"), ("C", "C/C++")],
        ),
        record(
            2,
            employer="example analytics",
            text="Requirements: PostgreSQL, Java and C#.",
            skills=[("PostgreSQL", "PostgreSQL"), ("Java", "Java"), ("C#", "C#")],
        ),
        record(
            3,
            employer="Confidential",
            text="Requirements: JavaScript and PostgreSQL.",
            skills=[("JavaScript", "JavaScript"), ("PostgreSQL", "PostgreSQL")],
        ),
    ]
    metrics = compute_metrics(sample(rows))
    facts = metrics.findings.facts
    assert values(metrics, "distinct_employers", "unknown_employer", "skill_evidence_count") == (
        1,
        1,
        3,
    )
    assert facts[metrics.findings.employers[0]].support_n == 2
    assert {facts[key].label: facts[key].support_n for key in metrics.findings.skills} == {
        "PostgreSQL": 3,
        "C": 1,
        "C++": 1,
        "C#": 1,
        "Java": 1,
        "JavaScript": 1,
    }
    assert metrics.findings.suggested_title.title == "Data Analyst"
    senior_plan = PLAN.model_copy(update={"seniority": "Senior"})
    assert compute_metrics(sample(rows, senior_plan)).findings.suggested_title.fact_id is None
    senior = compute_metrics(sample([record(4, title="Senior Data Analyst")], senior_plan))
    assert senior.findings.suggested_title.title == "Senior Data Analyst"


def test_date_coverage_invalid_future_and_inclusive_boundaries():
    dates = [
        NOW,
        NOW - timedelta(days=7),
        NOW - timedelta(days=7, microseconds=1),
        NOW + timedelta(microseconds=1),
        "yesterday",
        None,
    ]
    metrics = compute_metrics(sample([record(i, created=date) for i, date in enumerate(dates)]))
    facts = metrics.findings.facts
    assert metrics.findings.recency_cutoff == NOW - timedelta(days=7)
    assert values(
        metrics, "date_coverage", "recency", "dates_missing", "dates_malformed", "dates_future"
    ) == (Decimal("0.5"), Decimal(2) / 3, 1, 1, 1)
    assert facts["recency"].denominator_n == 3
    assert facts["recency"].confidence.applicable_n == 6
    assert facts["recency"].numerator_n == 2
    assert metrics.findings.evidence_index[facts["recency"].numerator_key] == (
        "adzuna:us:0",
        "adzuna:us:1",
    )


@pytest.mark.parametrize(
    ("count", "usable", "sample_size", "level"),
    [
        (30, 40, 50, "High"),
        (29, 40, 50, "Medium"),
        (30, 39, 50, "Medium"),
        (10, 15, 30, "Medium"),
        (10, 14, 30, "Low"),
        (9, 30, 30, "Low"),
        (1, 1, 200, "Low"),
        (10, 10, 12, "Medium"),
    ],
)
def test_confidence_thresholds(count, usable, sample_size, level):
    assert confidence(count, usable, sample_size).level == level


def test_confidence_caps():
    rows = [record(i, text="Requirements: SQL.", skills=[("SQL", "SQL")]) for i in range(30)]
    full = compute_metrics(sample(rows))
    assert full.findings.facts["relevant"].confidence.level == "High"
    assert full.findings.facts[full.findings.skills[0]].confidence.level == "Medium"
    state = sample(rows)
    state["analysis_rows"]["adzuna:us:0"]["status"] = "partial"
    assert compute_metrics(state).findings.facts["relevant"].confidence.level == "Medium"
    state["postings"]["adzuna:us:0"]["analysis_source_changed"] = True
    assert compute_metrics(state).findings.facts["relevant"].confidence.level == "Low"


@pytest.mark.parametrize(
    ("recent", "employers", "label"),
    [
        (15, 10, "Hard to fill"),
        (4, 4, "Favourable"),
        (5, 4, "Competitive"),
        (15, 9, "Competitive"),
    ],
)
def test_outlook_on_adequate_complete_samples(recent, employers, label):
    rows = [
        record(
            i,
            employer=f"Employer {i % employers}",
            created=NOW - timedelta(days=7 if i < recent else 20),
        )
        for i in range(30)
    ]
    result = compute_metrics(sample(rows))
    assert result.findings.outlook.label == label
    assert result.findings.outlook.confidence.level == "High"
    capped = compute_metrics(sample(rows, total=1000))
    assert capped.findings.outlook.label == "Competitive"
    assert capped.findings.outlook.confidence.level == "Low"


@pytest.mark.parametrize("field", ["support_key", "eligible_key", "numerator_key", "value"])
def test_export_rejects_fabricated_references_and_numbers(field):
    result = compute_metrics(sample(fixture_rows())).model_dump(mode="json")
    assert MarketMetrics.model_validate(result).findings.facts["strict_comparable"].value == 3
    result["findings"]["facts"]["strict_coverage"][field] = "1234"
    with pytest.raises(ValidationError, match="source evidence"):
        MarketMetrics.model_validate(result)


def test_reject_unknown_decision_id_and_duplicate_support():
    state = sample(fixture_rows())
    output = compute_metrics(state).model_dump(mode="json")
    key = output["findings"]["facts"]["strict_comparable"]["support_key"]
    output["findings"]["evidence_index"][key].append("adzuna:us:1")
    with pytest.raises(ValidationError, match="source evidence"):
        MarketMetrics.model_validate(output)
    state["analysis_rows"]["fabricated"] = state["analysis_rows"]["adzuna:us:1"]
    with pytest.raises(ValueError, match="stored postings"):
        compute_metrics(state)


def test_deterministic_and_globally_pooled_with_uneven_partition():
    records = fixture_rows()
    state = sample(records)
    reversed_state = copy.deepcopy(state)
    for key in ("postings", "analysis_rows"):
        reversed_state[key] = dict(reversed(list(state[key].items())))
    assert (
        compute_metrics(state).model_dump_json()
        == compute_metrics(reversed_state).model_dump_json()
    )

    scope = make_scope(PLAN)
    postings = [compact(key, value) for key, value in state["postings"].items()]
    captured = {item[1]["posting_id"]: item[1] for item in records}

    def replay(prompt):
        inputs = json.loads(prompt[prompt.index("{") :])["postings"]
        return ModelReply({"rows": [captured[row["posting_id"]] for row in inputs]})

    dependencies = AnalysisDependencies(replay)
    first, calls1 = analyse_batch(dependencies, scope, postings[:1])
    rest, calls2 = analyse_batch(dependencies, scope, postings[1:])
    reversed_state["analysis_rows"] = merge_rows(first, rest)
    reversed_state["analysis_calls"] = {**calls1, **calls2}
    assert (
        compute_metrics(state).model_dump_json()
        == compute_metrics(reversed_state).model_dump_json()
    )
    # Batch 1's only comparable result is 41,600. Batch 2's median is 65,000.
    # The globally pooled median is 60,000.
    assert values(compute_metrics(reversed_state), "strict_median") == (60000,)

"""Independent P5 checks. Run in tests/ alongside the supplied repo's pytest helpers.

All postings are synthetic. These tests use mock HTTP and scripted model responses.
"""

import json
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import httpx
import pytest
from langgraph.checkpoint.sqlite import SqliteSaver
from test_intake import AUSTIN, VAGUE, pending, runner_for
from test_metrics import PLAN, assessment, fixture_rows, record, sample, values
from test_search_graph import Fixture, job, success

from scout.analysis import ModelReply, make_scope
from scout.cli import main
from scout.compensation import amounts
from scout.intake import SearchPlan
from scout.metrics import compute_metrics, inspect_metrics
from scout.search import SearchLimits


@pytest.mark.parametrize(
    ("recent", "employers", "total", "expected"),
    [
        (25, 20, 30, "Hard to fill"),
        (2, 3, 30, "Favourable"),
        (10, 8, 30, "Competitive"),
        (25, 20, 300, "Competitive"),
    ],
)
def test_graph_outlook_distinguishes_exhausted_and_sampled(recent, employers, total, expected):
    clock = datetime.now(UTC)
    ads = [
        job(
            i,
            created=(clock - timedelta(days=1 if i < recent else 15)).isoformat(),
            company={"display_name": f"Company {i % employers}"},
        )
        for i in range(30)
    ]
    state = Fixture([success(ads, count=total)]).run()
    findings = state["metrics"]["findings"]
    assert state["summary"]["relevant"] == 30
    assert findings["outlook"]["label"] == expected
    assert findings["search_completeness"] == ("complete" if total == 30 else "capped")
    assert findings["outlook"]["confidence"]["level"] == ("High" if total == 30 else "Low")


@pytest.mark.parametrize(
    ("quote", "currency", "midpoint"),
    [
        ("INR 12-18 LPA", "INR", 1_500_000),
        ("₹12–18 lakh per annum", "INR", 1_500_000),
        ("USD 100–120k annually", "USD", 110_000),
        ("USD 100k–120k annually", "USD", 110_000),
        ("USD 100,000–120,000 annually", "USD", 110_000),
    ],
)
def test_shared_range_scale_is_not_lost(quote, currency, midpoint):
    plan = PLAN.model_copy(update={"currency": currency})
    result = compute_metrics(sample([record(1, quote)], plan))
    pay = result.evidence.postings["adzuna:us:1"].pay
    assert pay.annual_amount == midpoint


@pytest.mark.parametrize(
    "text",
    [
        "Location: Austin, TX / Dallas, TX.",
        "Locations: Austin, TX | Dallas, TX.",
        "Locations: Austin, TX | Cupertino, CA | San Diego, CA | Los Angeles, CA | Redmond, WA "
        "Employment Type: W2 Only Interested candidates: Job Overview: build wireless systems.",
    ],
)
def test_multi_location_survives_short_city_quote(text):
    ad = record(
        1,
        text=text,
        location="Bee Cave, Travis County",
        geography=assessment("match", "description", "Austin, TX"),
    )
    findings = compute_metrics(sample([ad])).findings
    assert findings.facts["relevant"].value == 1
    assert findings.facts["relevant_geo_multi_location"].value == 1
    assert findings.facts["relevant_geo_local"].value == 0


def test_city_metadata_alone_does_not_establish_us_salary_scope():
    result = compute_metrics(sample([record(1, "$120,000 - $150,000 per year")]))
    assert result.findings.facts["advertised_pay"].value == 1
    assert result.findings.facts["contextual_comparable"].value == 0


def test_all_analyses_failed_must_not_issue_market_outlook():
    f = Fixture([success([job(1)])], analysis=lambda _: ModelReply(None))
    state = f.run()
    assert state["summary"]["failed"] == 1
    assert len(f.http) == 1
    assert state["metrics"]["findings"]["outlook"] is None


def test_corrected_arrangement_replaces_stale_constraint():
    r, _ = runner_for(
        {**VAGUE, "constraints": ["remote", "no travel"], "work_arrangement": "remote"},
        AUSTIN,
    )
    tid = r.start("Engineer, Texas, remote, no travel")
    r.resume(tid, pending(r, tid), "Software Engineer, Austin, Texas. Correction: on-site.")
    state = r.inspect(tid).values
    plan = SearchPlan.model_validate(state["plan"])
    assert plan.work_arrangement == "on-site"
    assert "no travel" in make_scope(plan).constraints
    assert "remote" not in make_scope(plan).constraints
    assert "remote" in state["request"]


def test_search_target_is_not_an_ad_requirement():
    f = Fixture(
        [success([job(1)])],
        intent={"target": 1, "constraints": ["target 1"]},
        limits=SearchLimits(http_attempts=1, retries=0),
    )
    state = f.run("Data Analyst, Bangalore, target 1")
    assert state["plan"]["target"] == 1
    assert state["summary"]["relevant"] == 1


def test_one_nullable_description_does_not_discard_the_whole_page():
    f = Fixture(
        [success([job(1), job(2, description=None)])],
        limits=SearchLimits(http_attempts=1, retries=0),
    )
    state = f.run()
    assert state["summary"]["unique"] >= 1
    assert "adzuna:in:1" in state["postings"]


@pytest.mark.parametrize(
    ("responses", "coverage"),
    [
        ([success([job(1), job(2)], 3), success([job(3)], 4)], "unknown"),
        ([success([job(1), job(2)], 2), success([job(3)], 1)], "complete"),
        ([success([job(1), job(2)], 2), success([job(3)], 31)], "capped"),
        ([success([job(1), job(2)], 1), success([job(3)], 1)], "unknown"),
        ([success([job(1), job(2)], 3), success([job(3)], 3)], "complete"),
        ([success([job(1), job(2)], 3), success([job(2)], 3)], "unknown"),
    ],
)
def test_graph_coverage_is_per_executed_query_and_checks_total_consistency(responses, coverage):
    f = Fixture(
        responses, limits=SearchLimits(pages_per_round=2, http_attempts=2, page_size=2, retries=0)
    )
    state = f.run()
    findings = state["metrics"]["findings"]
    assert findings["search_completeness"] == coverage
    assert findings["outlook"]["confidence"]["level"] == "Low"
    assert len(f.http) == 2
    assert state["trace"][-2:] == ["summarize_search", "compute_metrics"]


@pytest.mark.parametrize(("page_number", "page_size"), [(2, 50), (1, 1)])
def test_missing_first_page_or_truncated_page_log_is_conservative(page_number, page_size):
    state = sample([record(1), record(2)])
    state["search_history"][0]["pages"][0].update(page=page_number, page_size=page_size)
    assert compute_metrics(state).findings.search_completeness == "unknown"


@pytest.mark.parametrize(
    ("quote", "expected", "error"),
    [
        ("INR 12–18 LPA", (1_200_000, 1_800_000), None),
        ("₹12–18 lakh per annum", (1_200_000, 1_800_000), None),
        ("USD 100000–120k annually", (100_000, 120_000), None),
        ("USD 100k–120,000 annually", (100_000, 120_000), None),
        ("INR 95k–1.2 lakh annually", (95_000, 120_000), None),
        ("USD 100k–120 annually", (100_000, 120), "ambiguous_range_units"),
        ("USD 100–$120k annually", (100, 120_000), "ambiguous_range_units"),
        ("INR 18–12 LPA", (1_800_000, 1_200_000), "reversed_range"),
    ],
)
def test_preserve_explicit_bounds_and_exclude_ambiguous_units(quote, expected, error):
    assert amounts(quote) == (expected, error)


def test_shared_ranges_contribute_once_to_pooled_quantiles():
    quotes = [
        "USD 60–80k annually",
        "USD 100–120k annually",
        "USD 120k–140k annually",
        "USD 150,000–170k annually",
        "USD 190000–210000 annually",
    ]
    result = compute_metrics(sample([record(i, quote) for i, quote in enumerate(quotes)]))
    assert values(result, "advertised_pay", "strict_comparable") == (5, 5)
    strict = result.findings.compensation.strict
    assert strict.band == (Decimal(110_000), Decimal(160_000))
    assert values(result, "strict_median") == (130_000,)
    assert result.evidence.postings["adzuna:us:0"].pay.advertised.quote == quotes[0]


@pytest.mark.parametrize(
    "prefix",
    ["Office", "Headquarters", "Client", "Area served"],
)
def test_incidental_location_lists_do_not_establish_work_geography(prefix):
    row = record(
        1,
        text=f"{prefix} locations: Austin, TX | Dallas, TX.",
        location=None,
        geography=assessment("match", "description", "Austin, TX"),
    )
    assert values(compute_metrics(sample([row])), "relevant_geo_multi_location", "relevant") == (
        0,
        0,
    )


def test_multi_location_evidence_preserves_exact_clause_and_requires_distinct_places():
    rows = [
        record(1, text="Location: Austin, TX / Austin, Texas Duration: 18 months."),
        record(2, text="Location: Austin, TX / Dallas, TX Duration: 18 months."),
    ]
    result = compute_metrics(sample(rows))
    assert values(result, "relevant_geo_local", "relevant_geo_multi_location") == (1, 1)
    span = result.evidence.postings["adzuna:us:2"].geographic_evidence.evidence
    assert (span.source, span.quote) == ("description", "Location: Austin, TX / Dallas, TX")


def test_multi_location_evidence_distinguishes_named_regions_from_work_modes():
    rows = [
        record(1, text="Location: Austin, TX | hybrid schedule."),
        record(2, text="Location: Austin, TX | Austin, MN."),
        record(3, text="Location: Dallas, TX or Austin, TX (Hybrid)."),
        record(4, text="Location: Austin What you'll do We run training for shops and agencies."),
    ]
    result = compute_metrics(sample(rows))
    assert values(result, "relevant_geo_local", "relevant_geo_multi_location") == (2, 2)


def test_scope_excludes_search_controls_and_preserves_job_conditions():
    plan = PLAN.model_copy(
        update={
            "constraints": [
                "target 30 ads",
                "last 30 days",
                "reporting currency USD",
                "available within 30 days",
                "no travel",
                "USD 90,000 minimum salary",
            ]
        }
    )
    assert make_scope(plan).constraints == [
        "available within 30 days",
        "no travel",
        "USD 90,000 minimum salary",
    ]


def test_ambiguous_correction_uses_existing_clarification_limit():
    r, _ = runner_for(
        {**VAGUE, "constraints": ["hybrid", "no travel"], "work_arrangement": "hybrid"},
        AUSTIN,
        AUSTIN,
    )
    tid = r.start("Engineer, Texas, hybrid, no travel")
    r.resume(tid, pending(r, tid), "Software Engineer, Austin, Texas. On-site or remote.")
    assert r.inspect(tid).values["pending"]["questions"] == ["Which work arrangement is required?"]
    r.resume(tid, pending(r, tid), "Remote instead of hybrid.")
    state = r.inspect(tid).values
    assert state["trace"].count("await_answer") == 2
    assert len(state["history"]) == 2
    plan = SearchPlan.model_validate(state["plan"])
    assert plan.work_arrangement == "remote"
    assert make_scope(plan).constraints == ["no travel"]


def test_search_and_metrics_cli_report_all_analysis_failed_after_restart(
    tmp_path, monkeypatch, capsys
):
    db = tmp_path / "mock.sqlite"
    with SqliteSaver.from_conn_string(str(db)) as saver:
        f = Fixture([success([job(1)])], analysis=lambda _: ModelReply(None), saver=saver)
        tid = f.runner.start("Data Analyst, Bangalore")
        f.runner.search(tid)
        state = f.runner.inspect(tid).values
        assert state["termination"] == "analysis_incomplete"
        assert "broaden" not in state["trace"]
        assert len(f.http) == 1 and len(f.analysis_prompts) == 2
    monkeypatch.setenv("SCOUT_CHECKPOINT", str(db))
    assert main(["summary", tid]) == 2
    summary = capsys.readouterr().out
    assert "analysis_error" in summary and "retry analysis" in summary
    assert main(["metrics", tid, "--db", str(db)]) == 2
    metrics = json.loads(capsys.readouterr().out)
    assert metrics["findings"]["outlook"] is None
    assert metrics["findings"]["retryable_error"]


@pytest.mark.parametrize(
    ("response", "outcome", "reason", "outlook"),
    [
        (success(), "zero_results", "scope_exhausted", True),
        (success([job(1, title="Office Clerk")]), "shortfall", "scope_exhausted", True),
        (
            success([{"description": "private invalid row"}]),
            "unavailable",
            "invalid_payload",
            False,
        ),
        (
            httpx.Response(200, json={"count": 0, "results": None}),
            "unavailable",
            "invalid_payload",
            False,
        ),
        (httpx.Response(401), "unavailable", "authentication", False),
    ],
)
def test_distinct_empty_reviewed_and_provider_error_states(response, outcome, reason, outlook):
    state = Fixture(
        [response], intent={"target": 1, "constraints": ["no travel"], "title_variants": []}
    ).run("Data Analyst, Bangalore, no travel")
    summary = state["summary"]
    assert (summary["outcome"], summary["termination"]) == (outcome, reason)
    assert ("analysis_error" in summary) is False
    assert bool(state["metrics"]["findings"]["outlook"]) == outlook
    assert "private invalid row" not in json.dumps(state)


def test_rejected_provider_rows_are_counted_and_partial():
    f = Fixture(
        [success([job(1, description=None), {"description": "never log this"}])],
        intent={"target": 1},
    )
    state = f.run()
    assert state["summary"]["raw"] == 2
    assert state["summary"]["rejected_rows"] == 1
    assert state["summary"]["unique"] == 1
    assert state["metrics"]["findings"]["search_completeness"] == "partial"
    assert "rejected 1 invalid posting" in " ".join(state["warnings"])
    assert "never log this" not in json.dumps(state)


def test_legacy_metrics_recompute_from_unchanged_source_rows():
    state = sample(fixture_rows(), termination="target_reached")
    result = compute_metrics(state)
    legacy = result.model_dump(mode="json")
    legacy["schema_version"] = "5.0"
    legacy["findings"]["search_completeness"] = "capped"
    state["metrics"] = legacy
    assert inspect_metrics(state) == result
    assert state["metrics"]["findings"]["search_completeness"] == "capped"


@pytest.mark.parametrize("legacy", [True, False])
def test_checkpoint_rejects_tampered_source_evidence(legacy):
    state = sample(fixture_rows())
    state["metrics"] = compute_metrics(state).model_dump(mode="json")
    if legacy:
        state["metrics"]["schema_version"] = "5.0"
    state["analysis_rows"]["adzuna:us:1"]["decision"]["role"]["evidence"]["quote"] = "Invented"
    with pytest.raises(ValueError, match="span is absent"):
        inspect_metrics(state)


def test_current_cache_rejects_internally_consistent_but_different_evidence():
    state = sample(fixture_rows())
    state["metrics"] = compute_metrics(sample(fixture_rows(), total=300)).model_dump(mode="json")
    with pytest.raises(ValueError, match="do not match the checkpoint"):
        inspect_metrics(state)

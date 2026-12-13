"""Phase 3 graph integration with a scripted tool selector and mock HTTP."""

import json

import httpx
import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver

from scout.adzuna import Adzuna, ProviderError, search_tool
from scout.analysis import AnalysisDependencies, ModelReply
from scout.intake import IntakeError
from scout.metrics import MarketMetrics
from scout.runner import IntakeRunner
from scout.search import SearchDependencies, SearchLimits, checked_call, signature

CLEAR = {
    "role": "Data Analyst",
    "location": "Bangalore",
    "country": "IN",
    "title_variants": ["Analytics Specialist"],
    "geographic_scope": "city",
    "geographic_evidence": "Bangalore",
}
BODY = (
    "Explore production datasets with regional stakeholders, document the sampling method, "
    "maintain scheduled reports, review anomalous records and partner with operations leaders "
    "to understand daily performance targets across several departments each quarter."
)


def job(i, title="Data Analyst", description="", **fields):
    return {
        "id": str(i),
        "title": title,
        "description": description,
        "company": {"display_name": "Example Company"},
        "location": {"display_name": "Bangalore", "area": ["India", "Karnataka", "Bangalore"]},
        **fields,
    }


def success(rows=(), count=None):
    return httpx.Response(
        200, json={"count": len(rows) if count is None else count, "results": list(rows)}
    )


def call(tool, prompt, seq, **changes):
    approved = json.JSONDecoder().raw_decode(prompt[prompt.index("{") :])[0]["permitted"]
    args = {
        key: approved[key] for key in ("country", "location", "geographic_scope", "max_days_old")
    }
    args["title"] = approved["titles"][0]
    args.update(changes)
    return AIMessage(
        content="", tool_calls=[{"name": tool.name, "id": f"call-{seq}", "args": args}]
    )


def analysis_rows(prompt):
    payload = json.loads(prompt[prompt.index("{") :])
    scope = payload["scope"]
    rows = []
    unknown = {"verdict": "unknown", "evidence": None}
    for post in payload["postings"]:
        title = post["title"]
        body = post["description"]
        rows.append(
            {
                "posting_id": post["posting_id"],
                "role": {
                    "verdict": "mismatch" if "Clerk" in title else "match",
                    "evidence": {"source": "title", "quote": title},
                },
                "geography": {
                    "verdict": "match",
                    "evidence": {"source": "location", "quote": "Bangalore"},
                },
                "seniority": (
                    {"verdict": "match", "evidence": {"source": "title", "quote": "Senior"}}
                    if scope.get("seniority") and "Senior" in title
                    else unknown
                ),
                "work_arrangement": (
                    {
                        "verdict": "match" if "hybrid" in body else "mismatch",
                        "evidence": {"source": "description", "quote": body},
                    }
                    if body.startswith("Work mode:")
                    else unknown
                ),
                "constraints": [unknown for _ in scope["constraints"]],
                "skills": [],
                "salary": None,
            }
        )
    return ModelReply({"rows": rows})


class Fixture:
    def __init__(
        self,
        responses,
        *,
        intent=None,
        intake=None,
        edit=None,
        limits=None,
        saver=None,
        reserve=lambda: None,
        analysis=analysis_rows,
    ):
        responses = iter(responses)
        self.http = []
        self.prompts = []
        self.analysis_prompts = []
        self.waits = []

        def handle(request):
            self.http.append((request.url.path, dict(request.url.params)))
            response = next(responses)
            if isinstance(response, type) and issubclass(response, httpx.HTTPError):
                raise response(str(request.url), request=request)
            return response

        def select(tool, prompt):
            self.prompts.append(prompt)
            number = len(self.prompts)
            return edit(tool, prompt, number) if edit else call(tool, prompt, number)

        def extract(prompt):
            self.analysis_prompts.append(prompt)
            return analysis(prompt)

        client = httpx.Client(transport=httpx.MockTransport(handle))
        self.adapter = Adzuna(client, "mock-id", "mock-key", reserve, wait=self.waits.append)
        self.saver = saver or InMemorySaver()
        self.runner = IntakeRunner(
            intake or (lambda _: {**CLEAR, **(intent or {})}),
            self.saver,
            SearchDependencies(
                self.adapter,
                select,
                AnalysisDependencies(extract),
                limits or SearchLimits(retries=0),
            ),
        )

    def run(self, request="Data Analyst, Bangalore"):
        thread = self.runner.start(request)
        self.runner.search(thread)
        return self.runner.inspect(thread).values


def test_first_round_sufficient():
    f = Fixture([success([job(1), job(2)], 700)], intent={"target": 2})
    state = f.run()
    summary = state["summary"]
    assert (summary["outcome"], summary["raw"], summary["relevant"]) == (
        "target_met",
        2,
        2,
    )
    assert len(f.http) == len(f.prompts) == 1
    assert state["search_history"][0]["call"]["id"] == "call-1"
    assert f.http[0][1]["results_per_page"] == "50"
    assert f.http[0][1]["max_days_old"] == "30"
    assert f.http[0][1]["where"] == "Bangalore"
    metrics = MarketMetrics.model_validate(state["metrics"])
    assert state["trace"][-2:] == ["summarize_search", "compute_metrics"]
    assert metrics.findings.facts["relevant"].value == 2
    assert metrics.findings.facts["provider_total:1:1"].value == 700


def test_expansion_uses_unique_relevant_count_and_minimal_context():
    f = Fixture(
        [
            success([job(1, description=BODY), job(1), job(2, "Office Clerk")], 999),
            success([job(1), job(3, "Analytics Specialist")], 321),
        ],
        intent={"target": 2},
    )
    state = f.run()
    s = state["summary"]
    assert s["outcome"] == "target_met"
    assert (s["raw"], s["duplicates"], s["unique"], s["relevant"], s["irrelevant"]) == (
        5,
        2,
        3,
        2,
        1,
    )
    assert [r["pages"][0]["provider_total"] for r in s["rounds"]] == [999, 321]
    facts = MarketMetrics.model_validate(state["metrics"]).findings.facts
    assert facts["provider_total:1:1"].value == 999
    assert facts["provider_total:2:1"].value == 321
    assert facts["raw"].value == 5
    assert facts["duplicates"].value == 2
    assert [params["what"] for _, params in f.http] == ["Data Analyst", "Analytics Specialist"]
    assert {params["where"] for _, params in f.http} == {"Bangalore"}
    assert BODY not in f.prompts[1]


def test_three_round_trace_and_insufficient_termination():
    f = Fixture(
        [
            success([job(1), job(2, "Clerk")], 101),
            success([job(1), job(3, "Analytics Specialist")], 67),
            success([job(1), job(4)], 202),
        ],
        intent={"target": 4},
    )
    state = f.run()
    s = state["summary"]
    assert (s["termination"], s["raw"], s["unique"], s["relevant"]) == (
        "round_limit",
        6,
        4,
        3,
    )
    assert [params["what"] for _, params in f.http] == [
        "Data Analyst",
        "Analytics Specialist",
        "Data Analyst",
    ]
    assert [params["max_days_old"] for _, params in f.http] == ["30", "30", "60"]
    assert [r["pages"][0]["relevant_cumulative"] for r in s["rounds"]] == [1, 2, 3]
    assert [r["pages"][0]["provider_total"] for r in s["rounds"]] == [101, 67, 202]
    assert len(set(state["attempted"])) == 3
    assert state["plan"]["window_days"] == 30


def test_no_equivalent_adapts_and_explicit_date_never_widens():
    f = Fixture([success(), success()], intent={"title_variants": []})
    s = f.run()["summary"]
    assert s["outcome"] == "zero_results" and s["termination"] == "scope_exhausted"
    assert [params["max_days_old"] for _, params in f.http] == ["30", "60"]

    f = Fixture([success()], intent={"title_variants": [], "window_days": 14})
    assert f.run()["summary"]["termination"] == "scope_exhausted"
    assert [params["max_days_old"] for _, params in f.http] == ["14"]


def test_composite_identity_merges_evidence_without_collapsing_distinct_jobs():
    same = job(1, description=BODY, salary_min=100, salary_is_predicted=1)
    rows = [
        same,
        job(2, description=BODY.upper(), salary_max=150),
        job(3, description=BODY + " A separate requisition for another project.", salary_min=200),
        job(1, description=BODY, salary_min=120, salary_is_predicted=0),
    ]
    f = Fixture([success(rows)], intent={"target": 2})
    state = f.run()
    assert state["summary"]["unique"] == 2
    merged = state["postings"]["adzuna:in:1"]
    assert {o["provider_id"] for o in merged["origins"]} == {"1", "2"}
    assert merged["salary_conflict"] and merged["posting"]["salary_min"] is None
    assert merged["posting"]["salary_max"] == 150
    assert {p["salary_min"] for p in merged["pay_observations"]} == {100, 120, None}


def test_url_dedup_and_token_redaction():
    f = Fixture(
        [
            success(
                [
                    job(1, redirect_url="https://jobs.example/jobs/123?utm_source=provider"),
                    job(2, redirect_url="https://jobs.example/jobs/123"),
                    job(3, redirect_url="https://jobs.example/jobs/124?app_key=mock-key"),
                ]
            )
        ],
        intent={"target": 2},
    )
    state = f.run()
    assert state["summary"]["duplicates"] == 1
    assert "mock-key" not in json.dumps(state)
    assert (
        state["postings"]["adzuna:in:1"]["posting"]["redirect_url"]
        == "https://jobs.example/jobs/123"
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"location": "Mumbai"},
        {"max_days_old": 365},
        {"title": "Unrelated"},
        {"country": "us"},
        {"seniority": "junior"},
        {"geographic_scope": "region"},
    ],
)
def test_invalid_tool_arguments_get_one_repair(changes):
    f = Fixture(
        [success([job(1)])],
        intent={"target": 1},
        edit=lambda t, p, n: call(t, p, n, **(changes if n == 1 else {})),
    )
    assert f.run()["summary"]["outcome"] == "target_met"
    assert len(f.http) == 1 and len(f.prompts) == 2
    assert "Repair:" in f.prompts[1]


@pytest.mark.parametrize("mode", ["missing", "multiple", "wrong_name"])
def test_invalid_call_never_has_http_fallback(mode):
    def edit(tool, prompt, seq):
        valid = call(tool, prompt, seq).tool_calls[0]
        if mode == "missing":
            return AIMessage(content="I searched")
        if mode == "multiple":
            return AIMessage(content="", tool_calls=[valid, {**valid, "id": "another"}])
        return AIMessage(content="", tool_calls=[{**valid, "name": "other_tool"}])

    f = Fixture([], edit=edit)
    s = f.run()["summary"]
    assert (s["outcome"], s["termination"], s["http_requests"]) == (
        "unavailable",
        "tool_validation_failed",
        0,
    )
    assert len(f.prompts) == 2 and not f.http


def test_duplicate_signature_validation():
    f = Fixture([])
    tool = search_tool(f.adapter)
    active = {
        "titles": ["Data Analyst"],
        "country": "in",
        "location": "Bangalore",
        "geographic_scope": "city",
        "max_days_old": 30,
        "change": "test",
    }
    message = call(tool, json.dumps({"permitted": active}), 1)
    key = signature("in", "data analyst", "bangalore", "city", 30)
    with pytest.raises(RuntimeError, match="repeat"):
        checked_call(message, tool, active, [key])
    assert not f.http


@pytest.mark.parametrize(
    "scope, location, text, param",
    [
        ("region", "Texas", "Data Analyst, statewide Texas, USA", "location1"),
        ("country", None, "Data Analyst, across India", None),
    ],
)
def test_geographic_scope_is_preserved(scope, location, text, param):
    country = "US" if location else "IN"
    f = Fixture(
        [success(), success()],
        intent={
            "geographic_scope": scope,
            "country": country,
            "location": location,
            "geographic_evidence": "statewide Texas" if location else "across India",
        },
        limits=SearchLimits(http_attempts=2, retries=0),
    )
    s = f.run(text)["summary"]
    assert s["original_plan"]["geographic_scope"] == scope
    for _, params in f.http:
        assert "where" not in params
        if param:
            assert params[param] == location
        else:
            assert "location1" not in params and "None" not in params.values()


def test_explicit_local_constraints_make_unknowns_uncertain():
    f = Fixture(
        [
            success(
                [
                    job(1),
                    job(2, "Senior Data Analyst", "Work mode: hybrid."),
                    job(3, "Senior Data Analyst", "Work mode: remote."),
                ]
            )
        ],
        intent={
            "target": 2,
            "window_days": 7,
            "title_variants": [],
            "seniority": "Senior",
            "work_arrangement": "hybrid",
            "constraints": ["hybrid"],
        },
    )
    s = f.run("Senior Data Analyst, Bangalore, hybrid")["summary"]
    assert (s["relevant"], s["uncertain"], s["irrelevant"]) == (1, 1, 1)
    assert (
        s["original_plan"]["seniority"] == "Senior"
        and s["original_plan"]["work_arrangement"] == "hybrid"
    )
    assert f.http[0][1]["max_days_old"] == "7"


@pytest.mark.parametrize(
    "responses,reason,attempts,waits",
    [
        ([httpx.ReadTimeout] * 3, "timeout", 3, [1, 2]),
        ([httpx.Response(429, headers={"Retry-After": "3"}), success()], "scope_exhausted", 2, [3]),
        ([httpx.Response(429, headers={"Retry-After": "120"})], "rate_limited", 1, []),
        ([httpx.Response(401)], "authentication", 1, []),
        ([httpx.Response(500)] * 3, "server_error", 3, [1, 2]),
        ([httpx.Response(200, text="invalid")], "invalid_payload", 1, []),
    ],
)
def test_transport_retry_policy(responses, reason, attempts, waits):
    f = Fixture(
        responses, intent={"title_variants": [], "window_days": 10}, limits=SearchLimits(retries=2)
    )
    s = f.run()["summary"]
    assert (s["termination"], s["http_requests"], f.waits) == (reason, attempts, waits)
    assert len(f.prompts) == 1 and "mock-key" not in json.dumps(s)


def test_partial_failure_between_rounds_preserves_results():
    f = Fixture([success([job(1)]), httpx.Response(503)])
    s = f.run()["summary"]
    assert (s["outcome"], s["termination"], s["unique"], s["http_requests"]) == (
        "partial",
        "server_error",
        1,
        2,
    )
    assert len(f.prompts) == 2


def test_partial_failure_on_later_page_does_not_broaden():
    f = Fixture(
        [success([job(1)], 2), httpx.Response(429)],
        limits=SearchLimits(pages_per_round=2, page_size=1, retries=0),
    )
    s = f.run()["summary"]
    assert (s["outcome"], s["termination"], s["unique"]) == ("partial", "rate_limited", 1)
    assert len(f.prompts) == 1 and len(s["rounds"][0]["pages"]) == 2


def test_http_budget_counts_attempts_including_transport_failures():
    f = Fixture([httpx.ReadTimeout], limits=SearchLimits(http_attempts=1, retries=2))
    s = f.run()["summary"]
    assert (s["termination"], s["http_requests"]) == ("http_budget", 1)
    assert len(f.prompts) == len(f.http) == 1


def test_externally_exhausted_budget_spends_nothing():
    def exhausted():
        raise ProviderError("http_budget", "External budget exhausted")

    f = Fixture([], reserve=exhausted)
    s = f.run()["summary"]
    assert (s["termination"], s["http_requests"]) == ("http_budget", 0)


def test_clarification_and_checkpoint_inspection_do_not_repeat_search(tmp_path):
    path = str(tmp_path / "run.sqlite")
    outputs = iter(
        [
            {
                "questions": [
                    {"topic": "role", "text": "Which discipline?"},
                    {"topic": "geography", "text": "Which city?"},
                ]
            },
            CLEAR,
        ]
    )
    with SqliteSaver.from_conn_string(path) as saver:
        f = Fixture(
            [success([job(1)])],
            intake=lambda _: next(outputs),
            saver=saver,
            limits=SearchLimits(http_attempts=1, retries=0),
        )
        tid = f.runner.start("Analyst")
        with pytest.raises(IntakeError, match="clarification"):
            f.runner.search(tid)
        assert not f.http and not f.prompts
        qid = f.runner.inspect(tid).values["pending"]["question_id"]
        f.runner.resume(tid, qid, "Data Analyst, Bangalore")
        assert not f.http
        f.runner.search(tid)
        f.runner.search(tid)
        assert len(f.http) == 1
    with SqliteSaver.from_conn_string(path) as saver:
        runner = IntakeRunner(lambda _: pytest.fail("Unexpected Gemini call"), saver)
        assert runner.inspect(tid).values["summary"]["unique"] == 1
        runner.search(tid)
        assert len(f.http) == 1


def test_pagination_can_reach_201_without_consuming_search_rounds():
    pages = [
        success([job(i) for i in range(start, start + 50)], 400) for start in range(0, 250, 50)
    ]
    f = Fixture(pages, intent={"target": 201}, limits=SearchLimits(pages_per_round=6, retries=0))
    s = f.run()["summary"]
    assert (s["outcome"], s["unique"], s["http_requests"]) == ("target_met", 250, 5)
    assert len(f.prompts) == len(s["rounds"]) == 1
    assert [p["page"] for p in s["rounds"][0]["pages"]] == [1, 2, 3, 4, 5]


def test_total_page_budget_is_independent_of_round_budget():
    f = Fixture(
        [success([job(1)], 5), success([job(1)], 5)],
        limits=SearchLimits(pages_per_round=3, pages_total=2, page_size=1, retries=0),
    )
    s = f.run()["summary"]
    assert (s["termination"], s["unique"], s["duplicates"], s["http_requests"]) == (
        "page_budget",
        1,
        1,
        2,
    )
    assert len(s["rounds"]) == len(f.prompts) == 1


def test_only_verified_relevance_reaches_search_target():
    rows = [job(n, "Data Analyst" if n < 3 else "Office Clerk") for n in range(50)]
    f = Fixture([success(rows), success([job(100, "Analytics Specialist")])], intent={"target": 4})
    state = f.run()
    assert state["summary"]["relevant"] == 4
    assert state["summary"]["irrelevant"] == 47
    assert state["summary"]["http_requests"] == 2
    assert [r["pages"][-1]["relevant_cumulative"] for r in state["summary"]["rounds"]] == [3, 4]


def test_later_duplicate_with_material_source_change_is_not_reanalysed():
    original = job(1, description="Create SQL dashboards.")
    duplicate = job(1, description="Create SQL dashboards. Additionally, use Python.")
    f = Fixture([success([original]), success([duplicate, job(2)])], intent={"target": 2})
    state = f.run()
    key = "adzuna:in:1"
    assert sum(key in prompt for prompt in f.analysis_prompts) == 1
    assert state["summary"]["analysed"] == state["summary"]["relevant"] == 2
    assert state["postings"][key]["analysis_source_changed"]
    assert len(state["postings"][key]["origins"]) == 2
    assert state["postings"][key]["posting"]["description"] == original["description"]
    assert [skill["name"] for skill in state["analysis_rows"][key]["decision"]["skills"]] == ["SQL"]


@pytest.mark.parametrize("partly", [False, True])
def test_extraction_failure_does_not_paginate_or_broaden(partly):
    def fail(prompt):
        result = analysis_rows(prompt)
        return ModelReply(
            {
                "rows": [
                    row
                    for row in result.payload["rows"]
                    if partly and row["posting_id"] == "adzuna:in:1"
                ]
            }
        )

    rows = [job(1), job(2)]
    f = Fixture(
        [success(rows, 99)],
        intent={"target": 5},
        limits=SearchLimits(page_size=2, pages_per_round=2, retries=0),
        analysis=fail,
    )
    summary = f.run()["summary"]
    assert (summary["outcome"], summary["termination"], summary["relevant"], summary["failed"]) == (
        "partial",
        "analysis_incomplete",
        int(partly),
        2 - int(partly),
    )
    assert len(f.http) == len(f.prompts) == 1
    assert len(f.analysis_prompts) == 2


def test_prediction_does_not_overwrite_or_supply_explicit_pay():
    def analyse(prompt):
        reply = analysis_rows(prompt)
        for row in reply.payload["rows"]:
            if row["posting_id"].endswith(":2"):
                row["salary"] = {"quote": "USD 40 per hour", "currency": "USD", "period": "hour"}
        return reply

    f = Fixture(
        [
            success(
                [
                    job(1, salary_min=75_000, salary_is_predicted=1),
                    job(
                        2,
                        description="Salary: USD 40 per hour.",
                        salary_min=100_000,
                        salary_is_predicted=1,
                    ),
                ]
            )
        ],
        intent={"target": 2},
        analysis=analyse,
    )
    state = f.run()
    for key, amount in (("adzuna:in:1", 75_000), ("adzuna:in:2", 100_000)):
        saved = state["postings"][key]
        assert saved["posting"]["salary_min"] == amount
        assert saved["pay_observations"][0]["salary_is_predicted"] is True
        assert saved["pay_observations"][0]["salary_period"] is None
    assert state["analysis_rows"]["adzuna:in:1"]["decision"]["salary"] is None
    assert state["summary"]["with_explicit_salary"] == 1


def test_analysis_only_reads_completed_source_and_writes_separate_thread(tmp_path, monkeypatch):
    from scout.cli import main

    source = tmp_path / "search.sqlite"
    output = tmp_path / "analysis.sqlite"
    with SqliteSaver.from_conn_string(str(source)) as saver:
        f = Fixture([success([job(1)])], intent={"target": 1}, saver=saver)
        thread = f.runner.start("Data Analyst, Bangalore")
        f.runner.search(thread)
    source_contents = source.read_bytes()

    class FakeGemini:
        requests = 0

        def __call__(self, prompt):
            self.requests += 1
            return analysis_rows(prompt)

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("ADZUNA_APP_ID", raising=False)
    monkeypatch.delenv("ADZUNA_APP_KEY", raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", "fixture-key")
    monkeypatch.setenv("SCOUT_MODEL", "primary-model")
    monkeypatch.setenv("SCOUT_ANALYSIS_MODEL", "analysis-model")

    def create_analysis(model, key, budget):
        assert (model, key, budget) == ("analysis-model", "fixture-key", 1)
        return FakeGemini()

    monkeypatch.setattr("scout.analysis_cli.GeminiAnalysis", create_analysis)
    args = [
        "analyse",
        "--source",
        str(source),
        "--thread-id",
        thread,
        "--live",
        "--gemini-budget",
        "1",
        "--output",
    ]
    assert main([*args, str(source)]) == 2
    assert main([*args, str(output)]) == 0
    assert source.read_bytes() == source_contents
    assert output.exists()
    assert len(f.http) == 1

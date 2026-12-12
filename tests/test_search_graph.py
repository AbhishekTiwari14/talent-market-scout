"""Phase 3 graph integration with a scripted tool selector and mock HTTP."""

import json

import httpx
import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver

from scout.adzuna import Adzuna, ProviderError, search_tool
from scout.intake import IntakeError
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
    ):
        responses = iter(responses)
        self.http = []
        self.prompts = []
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

        client = httpx.Client(transport=httpx.MockTransport(handle))
        self.adapter = Adzuna(client, "mock-id", "mock-key", reserve, wait=self.waits.append)
        self.saver = saver or InMemorySaver()
        self.runner = IntakeRunner(
            intake or (lambda _: {**CLEAR, **(intent or {})}),
            self.saver,
            SearchDependencies(self.adapter, select, limits or SearchLimits(retries=0)),
        )

    def run(self, request="Data Analyst, Bangalore"):
        thread = self.runner.start(request)
        self.runner.search(thread)
        return self.runner.inspect(thread).values


def test_first_round_sufficient():
    f = Fixture([success([job(1), job(2)], 700)], intent={"target": 2})
    state = f.run()
    summary = state["summary"]
    assert (summary["outcome"], summary["raw"], summary["provisionally_relevant"]) == (
        "target_met",
        2,
        2,
    )
    assert len(f.http) == len(f.prompts) == 1
    assert state["search_history"][0]["call"]["id"] == "call-1"
    assert f.http[0][1]["results_per_page"] == "50"
    assert f.http[0][1]["max_days_old"] == "30"
    assert f.http[0][1]["where"] == "Bangalore"


def test_expansion_uses_unique_relevant_count_and_minimal_context():
    f = Fixture(
        [
            success([job(1, description=BODY), job(1), job(2, "Office Clerk")], 999),
            success([job(1), job(3, "Analytics Specialist")], 321),
        ],
        intent={"target": 2},
    )
    s = f.run()["summary"]
    assert s["outcome"] == "target_met"
    assert (s["raw"], s["duplicates"], s["unique"], s["provisionally_relevant"], s["excluded"]) == (
        5,
        2,
        3,
        2,
        1,
    )
    assert [r["pages"][0]["provider_total"] for r in s["rounds"]] == [999, 321]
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
    assert (s["termination"], s["raw"], s["unique"], s["provisionally_relevant"]) == (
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
    assert (s["provisionally_relevant"], s["uncertain"]) == (1, 2)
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

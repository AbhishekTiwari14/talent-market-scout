from pathlib import Path

import httpx
import pytest
from langchain_core.messages import AIMessage

from scout.adzuna import Adzuna, ProbeError, SearchArgs, search_tool
from scout.cli import main
from scout.probe import Analysis, RequestBudget, execute_call, observations, parsed, select_call

ARGS = SearchArgs(country="in", title="Data Analyst", location="Bangalore")


def adapter(handler):
    return Adzuna(
        httpx.Client(transport=httpx.MockTransport(handler)), "mock-id", "mock-key", lambda: None
    )


def test_tool_success():
    def handle(request):
        assert request.url.path.endswith("/in/search/1")
        assert request.url.params["what"] == ARGS.title
        assert request.url.params["where"] == ARGS.location
        assert request.url.params["results_per_page"] == "20"
        return httpx.Response(
            200,
            json={
                "count": 5,
                "results": [
                    {
                        "id": "1",
                        "title": "Data Analyst",
                        "salary_is_predicted": "1",
                        "salary_min": 42,
                    },
                    {"id": "2", "title": "Data Analyst", "salary_is_predicted": 0},
                    {"id": "3", "title": "Analyst"},
                ],
            },
        )

    tool = search_tool(adapter(handle))
    message = AIMessage(
        content="",
        tool_calls=[
            {"id": "call", "name": tool.name, "args": ARGS.model_dump()},
        ],
    )
    assert select_call(message, ARGS, tool) == ARGS
    result = execute_call(message, tool)
    assert [row.salary_is_predicted for row in result.page.results] == [True, False, None]
    assert result.page.results[2].salary_min is None
    summary = observations(result, ARGS)
    assert summary["numeric_salary"] == 1
    assert summary["predicted"] == 1
    assert summary["explicit_text_amount"] == 0


@pytest.mark.parametrize(
    "name,args",
    [
        (None, {}),
        ("wrong", ARGS.model_dump()),
        ("search_adzuna", {**ARGS.model_dump(), "location": "http://bad"}),
        ("search_adzuna", {**ARGS.model_dump(), "location": "Mumbai"}),
        ("search_adzuna", {**ARGS.model_dump(), "country": "xx"}),
        ("search_adzuna", {**ARGS.model_dump(), "title": ""}),
    ],
)
def test_invalid_tool_call(name, args):
    tool = search_tool(adapter(lambda _: pytest.fail("unexpected request")))
    calls = [{"id": "call", "name": name, "args": args}] if name else []
    with pytest.raises(ProbeError):
        select_call(AIMessage(content="", tool_calls=calls), ARGS, tool)


@pytest.mark.parametrize("status", [401, 429, 500])
def test_http_failures(status):
    with pytest.raises(ProbeError, match=f"HTTP {status}") as exc:
        adapter(lambda _: httpx.Response(status, text="mock-key")).search(ARGS)
    assert "mock-key" not in str(exc.value)


def test_timeout_is_sanitized():
    def timeout(request):
        raise httpx.ReadTimeout(str(request.url), request=request)

    with pytest.raises(ProbeError, match="timed out") as exc:
        adapter(timeout).search(ARGS)
    assert "mock-key" not in str(exc.value)
    assert exc.value.__suppress_context__


def test_bad_json_and_empty_results():
    with pytest.raises(ProbeError, match="invalid payload"):
        adapter(lambda _: httpx.Response(200, text="invalid")).search(ARGS)
    page = adapter(lambda _: httpx.Response(200, json={"count": 0, "results": []})).search(ARGS)
    assert page.page.results == []


def test_invalid_structured_output():
    with pytest.raises(ProbeError, match="invalid Analysis"):
        parsed({"parsing_error": ValueError("bad"), "parsed": None}, Analysis)


def test_budget_persists_across_invocations(tmp_path: Path):
    for _ in range(3):
        RequestBudget(tmp_path).reserve()
    with pytest.raises(ProbeError, match="budget exhausted"):
        RequestBudget(tmp_path).reserve()


def test_live_flag_required():
    with pytest.raises(SystemExit) as err:
        main(["probe"])
    assert err.value.code == 2

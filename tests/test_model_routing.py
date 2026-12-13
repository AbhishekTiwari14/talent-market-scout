"""Exercise model selection through the real adapters and compiled graph."""

import json
import os
from pathlib import Path

import httpx
import httpx2
import pytest
from langgraph.checkpoint.memory import InMemorySaver
from test_search_graph import CLEAR, analysis_rows, job, success

from scout import analysis_model, runner
from scout.analysis_model import GeminiAnalysis
from scout.gemini_rate import FLASH_38, RequestWindow
from scout.settings import DEFAULT_MODEL, Settings

PRIMARY = "gemini-3.1-flash-lite"


def config(monkeypatch, tmp_path, *, adzuna=True):
    monkeypatch.chdir(tmp_path)
    for name in ("SCOUT_MODEL", "SCOUT_ANALYSIS_MODEL", "ADZUNA_APP_ID", "ADZUNA_APP_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", "fixture-key")
    if adzuna:
        monkeypatch.setenv("ADZUNA_APP_ID", "fixture-id")
        monkeypatch.setenv("ADZUNA_APP_KEY", "fixture-key")
    monkeypatch.setenv("GOOGLE_GENAI_HTTP_CLIENT", "httpx2")
    for name in os.environ.copy():
        if name.lower().endswith("_proxy"):
            monkeypatch.delenv(name)


@pytest.mark.parametrize(
    ("file_primary", "file_override", "process_override", "expected"),
    [
        ("", "", None, (DEFAULT_MODEL, DEFAULT_MODEL)),
        (PRIMARY, "", None, (PRIMARY, PRIMARY)),
        (PRIMARY, f"  {FLASH_38}  ", None, (PRIMARY, FLASH_38)),
        (PRIMARY, FLASH_38, "  ", (PRIMARY, PRIMARY)),
        (PRIMARY, "file-model", f"  {FLASH_38}  ", (PRIMARY, FLASH_38)),
    ],
)
def test_routing_precedence(
    monkeypatch, tmp_path, file_primary, file_override, process_override, expected
):
    config(monkeypatch, tmp_path)
    Path(".env").write_text(
        f"SCOUT_MODEL={file_primary}\nSCOUT_ANALYSIS_MODEL='{file_override}'\n", encoding="utf-8"
    )
    if process_override is not None:
        monkeypatch.setenv("SCOUT_ANALYSIS_MODEL", process_override)
    before = os.environ.copy()
    settings = Settings.from_env()
    assert (settings.scout_model, settings.analysis_model) == expected
    assert runner.gemini_credentials()[0] == expected[0]
    assert runner.gemini_credentials(analysis=True)[0] == expected[1]
    assert os.environ == before


@pytest.mark.parametrize("file_models", ["", "SCOUT_MODEL=  \nSCOUT_ANALYSIS_MODEL=  \n"])
def test_real_primary_and_analysis_defaults_without_model_configuration(
    monkeypatch, tmp_path, file_models
):
    config(monkeypatch, tmp_path)
    Path(".env").write_text(file_models, encoding="utf-8")

    settings = Settings.from_env()

    assert settings.scout_model == "gemini-3.1-flash-lite"
    assert settings.analysis_model == "gemini-3.1-flash-lite"
    assert runner.gemini_credentials()[0] == "gemini-3.1-flash-lite"
    assert runner.gemini_credentials(analysis=True)[0] == "gemini-3.1-flash-lite"


def test_saved_source_model_credentials_do_not_require_adzuna(monkeypatch, tmp_path):
    config(monkeypatch, tmp_path, adzuna=False)
    monkeypatch.setenv("SCOUT_ANALYSIS_MODEL", FLASH_38)
    assert runner.gemini_credentials(analysis=True) == (FLASH_38, "fixture-key")
    assert runner.gemini_credentials()[0] == DEFAULT_MODEL


def response(request, part):
    return httpx2.Response(
        200,
        request=request,
        json={
            "candidates": [{"content": {"role": "model", "parts": [part]}, "finishReason": "STOP"}]
        },
    )


def test_compiled_graph_sends_only_extraction_to_override(monkeypatch, tmp_path):
    config(monkeypatch, tmp_path)
    monkeypatch.setenv("SCOUT_MODEL", PRIMARY)
    monkeypatch.setenv("SCOUT_ANALYSIS_MODEL", FLASH_38)
    monkeypatch.setattr(analysis_model, "FLASH_38_WINDOW", RequestWindow(5))
    paths = []
    search = []

    def fake_gemini(_self, request):
        data = json.loads(request.content)
        paths.append(request.url.path.split("/models/")[1].split(":")[0])
        if len(paths) == 1:
            payload = {**CLEAR, "target": 1}
        elif len(paths) == 2:
            declaration = data["tools"][0]["functionDeclarations"][0]
            assert declaration["name"] == "search_adzuna"
            assert {"country", "location", "title", "geographic_scope"} <= declaration[
                "parameters"
            ]["properties"].keys()
            return response(
                request,
                {
                    "functionCall": {
                        "name": "search_adzuna",
                        "args": {
                            "country": "in",
                            "location": "Bangalore",
                            "title": "Data Analyst",
                            "geographic_scope": "city",
                            "max_days_old": 30,
                        },
                    }
                },
            )
        elif len(paths) == 3:
            prompt = data["contents"][0]["parts"][0]["text"]
            payload = analysis_rows(prompt).payload
        else:
            payload = {
                "emphasis": ["recency"],
                "skills": [],
                "salary_action": "benchmark_pay",
                "skills_action": "validate_requirements",
            }
        return response(request, {"text": json.dumps(payload)})

    def fake_adzuna(_self, request):
        search.append(request.url.path)
        return success([job(1)])

    monkeypatch.setattr(httpx2.HTTPTransport, "handle_request", fake_gemini)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", fake_adzuna)
    policy = {
        "http_budget": 1,
        "page_budget": 1,
        "pages_per_round": 1,
        "retries": 0,
        "analysis_concurrency": 1,
        "analysis_budget": 1,
        "writer_budget": 1,
    }
    with runner.workflow_runner(runner.local_model(), InMemorySaver(), policy) as flow:
        thread = flow.start("Data Analyst, Bangalore", workflow=policy)
        state = flow.inspect(thread).values
    assert paths == [PRIMARY, PRIMARY, FLASH_38, PRIMARY]
    assert search == ["/v1/api/jobs/in/search/1"]
    assert state["trace"][-1] == "validate_brief"
    assert state["analysis_summary"]["relevant"] == 1


def test_pacing_is_shared_across_analysis_instances_and_only_applies_to_flash_38(
    monkeypatch, tmp_path
):
    config(monkeypatch, tmp_path)
    now = 0.0
    waits = []
    starts = []

    def wait(delay):
        nonlocal now
        waits.append(delay)
        now += delay

    def fake_gemini(_self, request):
        starts.append(now)
        return response(request, {"text": '{"rows":[]}'})

    monkeypatch.setattr(
        analysis_model, "FLASH_38_WINDOW", RequestWindow(5, now=lambda: now, wait=wait)
    )
    monkeypatch.setattr(httpx2.HTTPTransport, "handle_request", fake_gemini)
    model = GeminiAnalysis(FLASH_38, "fixture-key", 5)
    for tick in range(5):
        now = float(tick)
        model("test")
    now = 59.0
    GeminiAnalysis(PRIMARY, "fixture-key", 1)("test")
    next_model = GeminiAnalysis(FLASH_38, "fixture-key", 2)
    next_model("test")
    now = 61.0
    next_model("test")
    assert waits == [1.0] and starts == [0, 1, 2, 3, 4, 59, 60, 61]

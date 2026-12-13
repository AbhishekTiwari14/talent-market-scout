"""Phase 6 brief projection, failure handling and compiled graph tests."""

import json
import os
import re
import subprocess
import sys
from decimal import Decimal
from pathlib import Path
from uuid import uuid4

import httpx
import pytest
from langgraph.checkpoint.sqlite import SqliteSaver
from pydantic import ValidationError
from test_intake import VAGUE
from test_metrics import NOW, PLAN, record, sample
from test_search_graph import CLEAR, Fixture, analysis_rows, call, job, success

from scout.analysis import AnalysisDependencies, AnalysisModelError, ModelReply
from scout.analysis_cli import read_checkpoint, replay_provenance
from scout.brief import MarketBrief
from scout.brief_export import export_brief, markdown_text, render_markdown
from scout.cli import main
from scout.intake import IntakeError
from scout.metrics import inspect_metrics
from scout.runner import IntakeRunner, replay_brief
from scout.search import SearchDependencies, SearchLimits
from scout.writer import Writer, choose, writer_prompt

POLICY = {
    "http_budget": 16,
    "pages_per_round": 6,
    "page_budget": 12,
    "retries": 0,
    "analysis_concurrency": 1,
    "analysis_budget": 24,
    "writer_budget": 2,
}


def facts(brief):
    return {fact.id: fact for fact in brief.insights}


def reply(**changes):
    return ModelReply(
        {
            "emphasis": ["recency"],
            "skills": [],
            "salary_action": "benchmark_pay",
            "skills_action": "validate_requirements",
            **changes,
        },
        120,
        20,
        140,
    )


@pytest.mark.parametrize("size", [0, 1, 2, 4, 5, 6])
def test_compensation_render_and_typed_parity(size):
    rows = [record(i, f"USD {i * 10000} annually") for i in range(1, size + 1)]
    state = sample([record(0), *rows])
    brief, calls = replay_brief(state)
    assert calls == []
    body = render_markdown(brief)
    assert f"{size}/{size + 1}" in body
    assert facts(brief)["strict_coverage"].numerator_n == size
    assert brief.recommendations.salary.currency == "USD"
    assert brief.recommendations.salary.period == "year"
    band = brief.recommendations.salary.band
    if size >= 5:
        assert band.low == facts(brief)["strict_p25"].value
        assert band.high == facts(brief)["strict_p75"].value
        assert f"USD {band.low:,.0f}–USD {band.high:,.0f}" in body
    else:
        assert band is None
        assert "No starting band recommended" in body
    if size == 1:
        assert "USD 10,000" in body
    if size >= 2:
        assert f"USD {facts(brief)['strict_median'].value:,.0f}" in body
    assert brief == MarketBrief.model_validate_json(brief.model_dump_json())
    metrics = inspect_metrics(state)
    decoded = MarketBrief.model_validate_json(brief.model_dump_json())
    for insight in decoded.insights:
        actual = metrics.findings.facts[insight.id]
        assert insight.support_n == actual.support_n
        assert insight.denominator_n == actual.denominator_n
        assert insight.numerator_n == actual.numerator_n
        assert insight.value == actual.value
        assert insight.confidence.model_dump() == actual.confidence.model_dump()
        for key in insight.evidence_keys():
            assert brief.evidence_index[key] == metrics.findings.evidence_index[key]


def test_unicode_with_unsafe_posting_and_atomic_export(tmp_path, monkeypatch):
    plan = PLAN.model_copy(update={"currency": "INR"})
    employer = "Élan’s ₹ lab | [click](https://invalid.example/?token=secret) <script>"
    ads = [record(i, f"INR {i} lakh annually", employer=employer) for i in range(1, 6)]
    state = sample(ads, plan)
    state["request"] = "Demand & pay — [read](javascript:alert(1))\n# head GOOGLE_API_KEY=secret"
    brief, _ = replay_brief(state)
    identifier = str(uuid4())
    root = tmp_path / "output"
    write = Path.write_text

    def interrupted(self, *args, **kwargs):
        if self.name == "brief.md":
            raise OSError("Disk full")
        return write(self, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "write_text", interrupted)
        with pytest.raises(OSError):
            export_brief(brief, root, identifier)
    assert not list(root.iterdir())
    folder = export_brief(brief, root, identifier)
    assert export_brief(brief, root, identifier) == folder
    with pytest.raises(ValueError):
        export_brief(brief, root, "../outside")
    json_bytes = (folder / "brief.json").read_bytes()
    body = (folder / "brief.md").read_text(encoding="utf-8")
    for value in ("₹", "–", "Élan’s"):
        assert value in body and value.encode() in json_bytes
    for value in ("<script>", "secret", "https://invalid.example", "](" + "javascript:"):
        assert value not in body
    assert b"secret" not in json_bytes
    assert "[click]" not in body
    assert body == render_markdown(MarketBrief.model_validate_json(json_bytes))
    assert "\\|" in markdown_text("a|b")


@pytest.mark.parametrize(
    "attack", ["summary", "reference", "count", "id", "rate", "extra", "outlook"]
)
def test_schema_rejects_corruption(attack):
    brief, _ = replay_brief(sample([record(1, created=NOW)]))
    data = brief.model_dump(mode="json")
    if attack == "summary":
        data["executive_summary"][0] = "One sentence. Another sentence."
    elif attack == "reference":
        data["insights"][0]["support_key"] = "invented"
    elif attack == "count":
        data["insights"][0]["support_n"] = "1"
    elif attack == "id":
        data["insights"][0]["id"] = "fabricated"
    elif attack == "rate":
        data["insights"][1]["numerator_n"] = 8
    elif attack == "outlook":
        data["outlook"]["label"] = "Easy"
    else:
        data["raw_payload"] = {}
    with pytest.raises(ValidationError):
        MarketBrief.model_validate_json(json.dumps(data))


@pytest.mark.parametrize(
    ("rows", "recent", "employers", "total", "expected"),
    [
        (0, 0, 0, 0, "Competitive"),
        (30, 24, 16, 300, "Competitive"),
        (30, 24, 16, 30, "Hard to fill"),
        (30, 2, 3, 30, "Favourable"),
        (30, 10, 6, 30, "Competitive"),
    ],
)
def test_outlook_projection(rows, recent, employers, total, expected):
    ads = [
        record(
            i,
            employer=f"Org {i % employers}",
            created=NOW.replace(day=19 if i < recent else 2),
        )
        for i in range(rows)
    ]
    brief, _ = replay_brief(
        sample(ads, total=total, outcome="shortfall" if rows else "zero_results")
    )
    assert brief.outlook.label == expected
    assert brief.outlook.confidence.level == ("Low" if rows != total or not rows else "High")
    assert "Candidate supply and time-to-hire are unmeasured" in render_markdown(brief)
    if not rows:
        assert "zero postings" in brief.executive_summary[0]
        assert "Insufficient evidence" in brief.outlook.reason


def test_skills_sparse_and_compensation_exclusions():
    state = sample(
        [
            record(1, "USD 50,000", text="SQL required", skills=[("SQL", "SQL")]),
            record(2, "EUR 80,000 annually"),
            record(3, "$60,000 annually"),
            record(4, "USD 70,000 annually", issues=["partial_fixture"]),
        ]
    )
    brief, _ = replay_brief(state)
    skill = next(item for item in brief.insights if item.metric == "skill")
    assert (skill.support_n, skill.numerator_n, skill.denominator_n) == (1, 1, 4)
    assert skill.value == Decimal("0.25")
    assert brief.recommendations.skills == (skill.id,)
    assert facts(brief)["disclosure"].numerator_n == 4
    assert facts(brief)["strict_coverage"].numerator_n == 1
    assert len(brief.run_notes.salary_exclusions) >= 3
    assert (
        brief.run_notes.counts.partial
        == sum(row.partial for row in inspect_metrics(state).evidence.postings.values())
        == 3
    )
    assert "An unmentioned skill has unknown status" in render_markdown(brief)


def test_writer_repairs_and_falls_back_on_a_bounded_catalogue():
    metrics = inspect_metrics(sample([record(1, created=NOW)]))
    prompts = []
    answers = iter([reply(emphasis=["made_up"]), reply()])

    def writer(prompt):
        prompts.append(prompt)
        return next(answers)

    result = choose(metrics, Writer(writer, 2, live=True))
    assert result.mode == "gemini" and len(result.calls) == 2
    assert result.calls[0]["outcome"] == "invalid_selection"
    assert "Repair the selection" in prompts[1]
    assert "made_up" not in prompts[1]
    assert "adzuna:us" not in prompts[0]
    for invalid in (
        reply(emphasis=["recency", "recency"]),
        reply(salary_action="use_observed_band"),
        reply(skills=["invented"], skills_action="emphasize_skills"),
        reply(skills_action="emphasize_skills"),
        reply(emphasis="recency"),
    ):
        result = choose(metrics, Writer(lambda _, answer=invalid: answer, 2, live=True))
        assert result.reason == "invalid_selection" and len(result.calls) == 2

    def unavailable(_):
        raise AnalysisModelError("model_error_http_429")

    assert choose(metrics, Writer(unavailable, 2, live=True)).reason == "writer_unavailable"
    assert choose(metrics, Writer(writer, 0, live=True)).reason == "writer_budget"
    assert choose(metrics, Writer(None, 2, live=True)).reason == "writer_unavailable"
    assert (
        choose(metrics, Writer(lambda _: reply(emphasis=[]), 1, live=True)).reason
        == "invalid_selection"
    )


@pytest.mark.parametrize("mode", ["zero", "no_relevant", "partial", "http", "outage", "analysis"])
def test_graph_failure_boundaries(mode):
    ads = [job(i, title="Clerk" if mode == "no_relevant" else "Data Analyst") for i in range(2)]
    responses = [success([] if mode == "zero" else ads)]
    if mode in {"zero", "no_relevant"}:
        responses += [success(), success()]
    if mode == "outage":
        responses = [httpx.Response(403)]
    elif mode == "partial":
        responses = [success(ads, count=3), httpx.Response(429)]
    elif mode == "http":
        responses = [success(ads, count=3)]
    fx = Fixture(
        responses,
        limits=SearchLimits(
            http_attempts=1 if mode == "http" else 3, page_size=2, pages_per_round=2, retries=0
        ),
        analysis=(lambda _: ModelReply(None)) if mode == "analysis" else analysis_rows,
    )
    thread = fx.runner.start("Data Analyst, Bangalore", workflow=POLICY)
    state = fx.runner.inspect(thread).values
    if mode in {"outage", "analysis"}:
        assert state["brief_error"] and "brief" not in state
        with pytest.raises(IntakeError):
            fx.runner.brief(thread)
    else:
        brief = fx.runner.brief(thread)
        assert brief.outlook.confidence.level == "Low"
        assert state["trace"][-3:] == ["compute_metrics", "generate_brief", "validate_brief"]
        if mode == "partial":
            assert len(fx.http) == 2 and brief.run_notes.coverage == "partial"
            assert brief.run_notes.search_outcome == "partial"
        if mode == "http":
            assert brief.run_notes.termination == "http_budget"
        if mode == "no_relevant":
            assert "zero relevant postings" in brief.executive_summary[0]


def test_large_clear_graph_and_completed_reexport(tmp_path):
    pages = [
        success([job(i) for i in range(offset, min(offset + 50, 201))], 201)
        for offset in range(0, 201, 50)
    ]
    calls = []
    db = tmp_path / "workflow.sqlite"
    with SqliteSaver.from_conn_string(str(db)) as saver:
        scenario = Fixture(
            pages,
            intent={"target": 201},
            saver=saver,
            limits=SearchLimits(pages_per_round=5, retries=0),
        )

        def writer(prompt):
            calls.append(prompt)
            return reply(emphasis=["disclosure"])

        deps = SearchDependencies(
            scenario.adapter,
            lambda tool, prompt: call(tool, prompt, 1),
            AnalysisDependencies(analysis_rows),
            SearchLimits(pages_per_round=5, retries=0),
        )
        runner = IntakeRunner(
            lambda _: {**CLEAR, "target": 201}, saver, deps, Writer(writer, 2, True)
        )
        thread = runner.start("Data Analyst, Bangalore, 201 postings", workflow=POLICY)
        brief = runner.brief(thread)
        runner.search(thread)
        assert len(scenario.http) == 5 and len(calls) == 1
        assert brief.run_notes.counts.relevant == 201
        assert runner.inspect(thread).values["trace"].count("choose_tool") == 1
    source = read_checkpoint(db, thread)
    small = writer_prompt(inspect_metrics(sample([record(1)])))
    assert len(calls[0]) < 1800 and len(calls[0]) - len(small) < 200
    assert "Example Company" not in calls[0]
    assert replay_brief(source, Writer(writer, 2, True))[0] == brief
    assert len(calls) == 1 and len(scenario.http) == 5
    for folder in ("first", "second"):
        assert main(["brief", thread, "--db", str(db), "--output-dir", str(tmp_path / folder)]) == 0
    assert (tmp_path / "first" / thread / "brief.md").read_bytes() == (
        tmp_path / "second" / thread / "brief.md"
    ).read_bytes()


def test_ambiguous_resume_in_fresh_process(tmp_path):
    db = tmp_path / "workflow.sqlite"
    root = tmp_path / "briefs"
    with SqliteSaver.from_conn_string(str(db)) as saver:
        scenario = Fixture([], intent=VAGUE, intake=lambda _: VAGUE, saver=saver)
        thread = scenario.runner.start("Need an analyst in Texas", workflow=POLICY)
        state = scenario.runner.inspect(thread).values
        question = state["pending"]
        assert question and not scenario.http and "brief" not in state
        with pytest.raises(IntakeError, match="Stale"):
            scenario.runner.resume(thread, str(uuid4()), "Data Analyst, Austin")
    env = os.environ.copy()
    env["SCOUT_CHECKPOINT"] = str(db)
    env["PYTHONPATH"] = str(Path(__file__).parent)
    script = """
from contextlib import contextmanager
from scout.cli import main
import scout.runner as runner
from scout.search import SearchDependencies
from scout.analysis import AnalysisDependencies
from scout.writer import Writer
from test_search_graph import Fixture, analysis_rows, call, success
from test_intake import AUSTIN

runner.local_model = lambda: lambda _: AUSTIN
runner.live_writer = lambda budget: Writer(budget=budget, live=True)

@contextmanager
def providers(limits, extraction, budget):
    assert limits.pages_per_round == 6 and limits.http_attempts == 16 and budget == 24
    scenario = Fixture([success(), success(), success()])
    yield SearchDependencies(scenario.adapter, lambda tool, prompt: call(tool, prompt, 1),
                             AnalysisDependencies(analysis_rows, extraction), limits)
    assert 1 <= len(scenario.http) <= 3

runner.live_search = providers
import sys
raise SystemExit(main(sys.argv[1:]))
"""
    answer = "Software Engineer, Austin, Texas, on-site"
    args = ["resume", thread, "--question-id", question["question_id"], "--answer", answer]
    completed = subprocess.run(
        [sys.executable, "-c", script, *args, "--live", "--output-dir", str(root)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stderr
    assert re.search(r"Status: brief ready", completed.stdout)
    saved = read_checkpoint(db, thread)
    brief = MarketBrief.model_validate_json((root / thread / "brief.json").read_bytes())
    assert brief.run_notes.original_request == "Need an analyst in Texas"
    assert brief.run_notes.clarification_status == "answered"
    (note,) = brief.run_notes.clarifications
    assert note.questions == tuple(question["questions"]) and note.answer == answer
    assert saved["history"] == replay_provenance(saved)["history"]
    assert (root / thread / "brief.md").is_file()


def test_legacy_history_and_restore_original_request():
    state = sample([])
    state["summary"]["request"] = "Historical request"
    brief, _ = replay_brief({**state, **replay_provenance(state)})
    assert brief.run_notes.original_request == "Historical request"
    assert brief.run_notes.clarification_status == "unavailable"
    assert brief.run_notes.clarifications == ()
    state["history"] = []
    brief, _ = replay_brief(state)
    assert brief.run_notes.clarification_status == "none_needed"


def test_cli_clear_live_workflow(tmp_path, monkeypatch, capsys):
    from contextlib import contextmanager

    import scout.runner as cli_runner

    db = tmp_path / "cli.sqlite"
    monkeypatch.setenv("SCOUT_CHECKPOINT", str(db))
    monkeypatch.setattr(cli_runner, "local_model", lambda: lambda _: {**CLEAR, "target": 1})
    monkeypatch.setattr(cli_runner, "live_writer", lambda budget: Writer(budget=budget, live=True))
    scenario = Fixture([success([job(1)])])

    @contextmanager
    def providers(limits, analysis, budget):
        assert limits.http_attempts == 1 and budget == 1
        yield SearchDependencies(
            scenario.adapter,
            lambda tool, prompt: call(tool, prompt, 1),
            AnalysisDependencies(analysis_rows, analysis),
            limits,
        )

    monkeypatch.setattr(cli_runner, "live_search", providers)
    args = [
        "run",
        "Data Analyst, Bangalore",
        "--http-budget",
        "1",
        "--analysis-budget",
        "1",
        "--writer-budget",
        "0",
        "--output-dir",
        str(tmp_path / "briefs"),
    ]
    with pytest.raises(SystemExit) as missing_opt_in:
        main(args)
    assert missing_opt_in.value.code == 2 and not scenario.http
    assert main([*args, "--live"]) == 0
    printed = capsys.readouterr().out
    thread = re.search(r"Thread: ([\w-]+)", printed)[1]
    saved = read_checkpoint(db, thread)
    brief = MarketBrief.model_validate_json(saved["brief"])
    assert brief.run_notes.clarification_status == "none_needed"
    assert brief.run_notes.fallback_reason == "writer_budget"
    assert len(scenario.http) == 1
    assert (tmp_path / "briefs" / thread / "brief.json").is_file()
    assert (tmp_path / "briefs" / thread / "brief.md").is_file()

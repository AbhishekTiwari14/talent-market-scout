"""Regression coverage for grounded search scope and title validation."""

import json

import pytest
from langgraph.checkpoint.sqlite import SqliteSaver

from scout import runner as cli_runner
from scout.cli import main
from scout.intake import Intent, SearchPlan, make_plan
from scout.runner import IntakeRunner

GEOGRAPHY = {"topic": "geography", "text": "The entire region or a particular city?"}
ROLE = {"topic": "role", "text": "Which discipline or job title?"}


@pytest.mark.parametrize(
    "text, extracted, remaining, plan_scope, location",
    [
        (
            "Registered Nurse, anywhere in Texas, USA",
            {"role": "Registered Nurse", "location": "Texas", "country": "US"},
            [],
            "region",
            "Texas",
        ),
        (
            "Data Analyst, statewide California, USA",
            {"role": "Data Analyst", "location": "California", "country": "US"},
            [],
            "region",
            "California",
        ),
        (
            "Backend Developer, across India",
            {"role": "Backend Developer", "location": "India", "country": "IN"},
            [],
            "country",
            None,
        ),
        (
            "Engineer, anywhere in Texas",
            {"location": "Texas", "country": "US", "questions": [ROLE, GEOGRAPHY]},
            [ROLE["text"]],
            None,
            None,
        ),
        (
            "Engineer, Texas",
            {"location": "Texas", "country": "US", "questions": [ROLE]},
            [
                ROLE["text"],
                "Should the search cover the entire area you named or a specific city?",
            ],
            None,
            None,
        ),
        (
            "Software Engineer, Austin, Texas",
            {
                "role": "Software Engineer",
                "location": "Austin, Texas",
                "country": "US",
                "geographic_scope": "city",
                "geographic_evidence": "Austin",
            },
            [],
            "city",
            "Austin, Texas",
        ),
        (
            "Consultant, California",
            {"location": "California", "country": "US", "questions": [ROLE, GEOGRAPHY]},
            [ROLE["text"], GEOGRAPHY["text"]],
            None,
            None,
        ),
    ],
)
def test_graph_reconciles_scope(text, extracted, remaining, plan_scope, location):
    # Give the graph a spurious geography question by default, even for explicit scopes.
    from langgraph.checkpoint.memory import InMemorySaver

    output = {"geographic_scope": "unresolved", "questions": [GEOGRAPHY], **extracted}
    runner = IntakeRunner(lambda _: output, InMemorySaver())
    snapshot = runner.inspect(runner.start(text))
    if remaining:
        assert snapshot.values["pending"]["questions"] == remaining
        assert snapshot.interrupts
    else:
        assert not snapshot.interrupts
        assert snapshot.values["plan"]["geographic_scope"] == plan_scope
        assert snapshot.values["plan"]["location"] == location
        assert snapshot.values["plan"]["country"] == extracted["country"]


@pytest.mark.parametrize(
    "text, questions",
    [
        ("Nurse, not anywhere in Texas, USA", [GEOGRAPHY]),
        ("Nurse, anywhere in Texas or Nevada, USA", [GEOGRAPHY]),
        (
            "Nurse, anywhere in Texas, USA",
            [
                {
                    "topic": "conflict",
                    "text": "Which of the competing location requirements applies?",
                },
                GEOGRAPHY,
            ],
        ),
    ],
)
def test_conflicts_and_negation_do_not_bypass_questions(text, questions):
    from langgraph.checkpoint.memory import InMemorySaver

    runner = IntakeRunner(
        lambda _: {
            "role": "Nurse",
            "location": "Texas",
            "country": "US",
            "geographic_scope": "region",
            "geographic_evidence": "anywhere in Texas",
            "questions": questions,
        },
        InMemorySaver(),
    )
    assert runner.inspect(runner.start(text)).interrupts


def test_statewide_resume_and_unresolved_message():
    from langgraph.checkpoint.memory import InMemorySaver

    vague = {
        "location": "Texas",
        "country": "US",
        "questions": [ROLE, GEOGRAPHY],
        "geographic_scope": "unresolved",
    }
    outputs = iter([vague, {**vague, "role": "Software Engineer", "questions": [GEOGRAPHY]}])
    runner = IntakeRunner(lambda _: next(outputs), InMemorySaver())
    thread = runner.start("Engineer, Texas")
    question = runner.inspect(thread).values["pending"]["question_id"]
    runner.resume(thread, question, "Software Engineer, statewide")
    plan = runner.inspect(thread).values["plan"]
    assert (plan["location"], plan["geographic_scope"]) == ("Texas", "region")

    runner = IntakeRunner(lambda _: vague, InMemorySaver())
    thread = runner.start("Engineer, Texas")
    for _ in range(2):
        runner.resume(thread, runner.inspect(thread).values["pending"]["question_id"], "anything")
    state = runner.inspect(thread).values
    assert state["status"] == "unresolved"
    assert ROLE["text"] in state["issue"] and GEOGRAPHY["text"] in state["issue"]
    assert "Start a new run, for example:" in state["issue"]


def test_title_quality_and_canonical_fallback():
    plan = make_plan(
        Intent(
            role="Management Consultant",
            location="San Francisco",
            country="US",
            title_variants=[
                "Management Consulting Consultant",
                "Management Advisory Consultant",
                "MANAGEMENT consultant",
                "<script>",
            ],
        )
    )
    assert plan.title_variants == []
    assert plan.role == "Management Consultant"
    assert "equivalent_title" not in plan.broadening

    plan = make_plan(
        Intent(
            role="Senior Backend Engineer",
            seniority="Senior",
            location="Bengaluru",
            country="IN",
            title_variants=[
                " Senior  Backend Developer ",
                "senior backend-developer",
                "Backend Developer",
                "Senior Senior Developer",
            ],
        )
    )
    assert plan.title_variants == ["Senior Backend Developer"]


def test_preserves_verified_city_region_qualifier():
    from langgraph.checkpoint.memory import InMemorySaver

    text = "Management Consultant, San Francisco, California, USA"
    runner = IntakeRunner(
        lambda _: {
            "role": "Management Consultant",
            "country": "US",
            "location": "San Francisco",
            "geographic_scope": "city",
            "geographic_evidence": "San Francisco, California, USA",
        },
        InMemorySaver(),
    )
    assert (
        runner.inspect(runner.start(text)).values["plan"]["location"] == "San Francisco, California"
    )


@pytest.mark.parametrize(
    "country, scope, location",
    [
        ("US", "city", "San Francisco, California"),
        ("IN", "country", None),
    ],
)
def test_geography_serialization_checkpoint_and_cli(
    tmp_path, monkeypatch, capsys, country, scope, location
):
    db = tmp_path / "geo.sqlite"
    monkeypatch.setenv("SCOUT_CHECKPOINT", str(db))
    monkeypatch.setattr(cli_runner, "local_model", lambda: pytest.fail("plan called the model"))
    evidence = location or "across India"
    output = {
        "role": "Data Analyst",
        "country": country,
        "location": location,
        "geographic_scope": scope,
        "geographic_evidence": evidence,
    }
    with SqliteSaver.from_conn_string(str(db)) as saver:
        thread = IntakeRunner(lambda _: output, saver).start(f"Data Analyst, {evidence}")
    assert main(["plan", thread]) == 0
    displayed = capsys.readouterr().out
    plan = json.loads(displayed[displayed.index("{") :])
    assert (plan["country"], plan["geographic_scope"], plan["location"]) == (
        country,
        scope,
        location,
    )
    assert SearchPlan.model_validate(plan).role == "Data Analyst"

"""Offline regression coverage for the public sample integrity checks."""

import json
import shutil
from decimal import Decimal
from pathlib import Path

import pytest
from test_metrics import NOW, PLAN, record, sample

from scout.brief import MarketBrief
from scout.brief_export import brief_documents, render_markdown
from scout.runner import replay_brief
from scout.sample_validator import validate_sample

SAMPLES = Path(__file__).resolve().parents[1] / "samples"
AUSTIN = Path(__file__).resolve().parents[1] / "examples" / "austin"


@pytest.fixture
def directory(tmp_path: Path) -> Path:
    plan = PLAN.model_copy(update={"role": "Software Engineer"})
    # An offline fixture tests the validator's structural checks only.
    title = plan.role
    state = sample(
        [
            record(1, "USD 50000 annually", title=title, created=NOW),
            record(2, "USD 75000 annually", title=title, created=NOW),
            record(3, title=title, text="Python required", skills=[("Python", "Python")]),
        ],
        plan,
    )
    questions = [
        {
            "question_id": "12345678-1234-4123-8123-123456789012",
            "questions": ["Which engineering discipline?", "Which city?"],
            "answer": "Software Engineer, Austin, Texas, USA",
        }
    ]
    state.update(source_provenance="adzuna", request="Engineer, Texas", history=questions)
    brief, _ = replay_brief(state)
    brief_json, brief_md = brief_documents(brief)
    (tmp_path / "brief.json").write_text(brief_json, encoding="utf-8")
    (tmp_path / "brief.md").write_text(brief_md, encoding="utf-8")
    (tmp_path / "questions.json").write_text(json.dumps(questions), encoding="utf-8")
    return tmp_path


def test_consistent_public_export(directory: Path) -> None:
    brief = validate_sample(directory, "ambiguous")
    assert brief.run_notes.counts.relevant == 3
    assert brief.recommendations.salary.band is None


def test_published_historical_profiles() -> None:
    clear = validate_sample(SAMPLES / "clear", "clear", "historical")
    ambiguous = validate_sample(AUSTIN, "ambiguous", "historical")
    manchester = validate_sample(SAMPLES / "ambiguous", "ambiguous", "manchester")
    assert (clear.run_notes.counts.relevant, ambiguous.run_notes.counts.relevant) == (46, 17)
    assert manchester.run_notes.counts.relevant == 45
    with pytest.raises(ValueError, match="Unexpected clarification route"):
        validate_sample(AUSTIN, "ambiguous", "p8")
    with pytest.raises(ValueError, match="Unexpected request or market scope"):
        validate_sample(SAMPLES / "clear", "ambiguous", "historical")
    with pytest.raises(ValueError, match="Unexpected request or market scope"):
        validate_sample(SAMPLES / "ambiguous", "ambiguous", "historical")
    with pytest.raises(ValueError, match="only valid for ambiguous"):
        validate_sample(SAMPLES / "clear", "clear", "manchester")


def test_historical_question_tampering_rejected_in_both_documents(tmp_path: Path) -> None:
    directory = shutil.copytree(AUSTIN, tmp_path / "ambiguous")
    brief_path = directory / "brief.json"
    original = json.loads(brief_path.read_text(encoding="utf-8"))
    questions = original["run_notes"]["clarifications"]
    questions[0]["questions"][0] = "What software are you hiring for?"
    changed = json.dumps(original)
    brief_path.write_text(changed, encoding="utf-8")
    (directory / "questions.json").write_text(json.dumps(questions), encoding="utf-8")
    (directory / "brief.md").write_text(
        render_markdown(MarketBrief.model_validate_json(changed)), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Historical questions differ"):
        validate_sample(directory, "ambiguous", "historical")


@pytest.mark.parametrize("field", ["question", "answer"])
def test_manchester_question_and_answer_are_pinned_in_both_files(
    tmp_path: Path, field: str
) -> None:
    directory = shutil.copytree(SAMPLES / "ambiguous", tmp_path / "ambiguous")
    brief_path = directory / "brief.json"
    brief = json.loads(brief_path.read_text(encoding="utf-8"))
    clarifications = brief["run_notes"]["clarifications"]
    if field == "question":
        clarifications[0]["questions"][0] = "What kind of software do you build?"
    else:
        clarifications[0]["answer"] = "Software Engineer, Manchester, United Kingdom."
    changed = json.dumps(brief, ensure_ascii=False)
    brief_path.write_text(changed, encoding="utf-8")
    (directory / "questions.json").write_text(
        json.dumps(clarifications, ensure_ascii=False), encoding="utf-8"
    )
    (directory / "brief.md").write_text(
        render_markdown(MarketBrief.model_validate_json(changed)), encoding="utf-8"
    )
    with pytest.raises(ValueError):
        validate_sample(directory, "ambiguous", "manchester")


@pytest.mark.parametrize("field", ["salary", "confidence", "reference"])
def test_manchester_frozen_pair_rejects_coherent_edits(tmp_path: Path, field: str) -> None:
    directory = shutil.copytree(SAMPLES / "ambiguous", tmp_path / "ambiguous")
    path = directory / "brief.json"
    brief = json.loads(path.read_text(encoding="utf-8"))
    if field == "salary":
        for name in ("strict_p25", "strict_median", "strict_p75"):
            fact = next(item for item in brief["insights"] if item["id"] == name)
            fact["value"] = str(Decimal(fact["value"]) + 1000)
    elif field == "confidence":
        brief["insights"][0]["confidence"]["explanation"] = "All source fields are verified."
    else:
        relevant = next(item for item in brief["insights"] if item["id"] == "relevant")
        relevant["support_key"] = "missing_reference"
    changed = json.dumps(brief, ensure_ascii=False)
    path.write_text(changed, encoding="utf-8")
    if field != "reference":
        (directory / "brief.md").write_text(
            render_markdown(MarketBrief.model_validate_json(changed)), encoding="utf-8"
        )
    with pytest.raises(ValueError):
        validate_sample(directory, "ambiguous", "manchester")


def test_manchester_canonical_markdown_is_required(tmp_path: Path) -> None:
    directory = shutil.copytree(SAMPLES / "ambiguous", tmp_path / "ambiguous")
    (directory / "brief.md").write_text("Edited display copy\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Markdown differs from canonical rendering"):
        validate_sample(directory, "ambiguous", "manchester")


def test_historical_fabricated_evidence_id_rejected(tmp_path: Path) -> None:
    directory = shutil.copytree(SAMPLES / "clear", tmp_path / "clear")
    path = directory / "brief.json"
    original = json.loads(path.read_text(encoding="utf-8"))
    first = next(ids for ids in original["evidence_index"].values() if ids)
    first[0] = "adzuna:in:forged"
    path.write_text(json.dumps(original), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid evidence membership"):
        validate_sample(directory, "clear", "historical")


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        ("count", "Run counts disagree with page accounting"),
        ("evidence", "Missing or unused evidence references"),
        ("questions", "Question history mismatch"),
        ("salary", "Salary recommendation contradicts its band"),
        ("quartile", "Salary statistic or quartile order is inconsistent"),
        ("confidence", "Inconsistent confidence"),
        ("outlook", "Duplicate JSON key"),
        ("private", "Private content or unexpected URL"),
        ("markdown", "Markdown differs from canonical rendering"),
    ],
)
def test_rejects_drift(directory: Path, edit: str, message: str) -> None:
    path = directory / "brief.json"
    markdown = directory / "brief.md"
    original = path.read_text(encoding="utf-8")
    data = json.loads(original)
    if edit == "count":
        data["run_notes"]["counts"]["fetched"] += 1
    elif edit == "evidence":
        del data["evidence_index"][data["insights"][0]["support_key"]]
    elif edit == "questions":
        (directory / "questions.json").write_text("[]", encoding="utf-8")
    elif edit == "salary":
        data["recommendations"]["salary"]["next_action"] = "Offer the observed salary band."
    elif edit == "quartile":
        next(fact for fact in data["insights"] if fact["id"] == "strict_p25")["value"] = "90000"
    elif edit == "confidence":
        data["insights"][0]["confidence"]["level"] = "High"
    elif edit == "outlook":
        path.write_text('{"outlook": null,' + original.lstrip()[1:], encoding="utf-8")
    elif edit == "private":
        data["limitations"].append("Private file C:\\example\\document")
    elif edit == "markdown":
        markdown.write_text("Changed", encoding="utf-8")
    if edit not in {"questions", "outlook", "markdown"}:
        changed = json.dumps(data)
        path.write_text(changed, encoding="utf-8")
        if edit != "evidence":
            markdown.write_text(
                render_markdown(MarketBrief.model_validate_json(changed)), encoding="utf-8"
            )
    with pytest.raises(ValueError, match=message):
        validate_sample(directory, "ambiguous")

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import ValidationError

from scout.intake import IntakeError, SearchPlan
from scout.runner import IntakeRunner, resume_lock

CLEAR = {
    "role": "Data Analyst",
    "location": "Bangalore",
    "country": "IN",
    "title_variants": ["Data Analyst", "Data Analytics Specialist"],
}
VAGUE = {
    "questions": [
        {"topic": "role", "text": "Which engineering discipline?"},
        {"topic": "scope", "text": "Statewide or a particular city?"},
    ]
}
FOLLOW = {
    "questions": [{"topic": "scope", "text": "Name a city or say statewide."}],
    "role": "Software Engineer",
    "country": "US",
}
AUSTIN = {
    "role": "Software Engineer",
    "location": "Austin, Texas",
    "country": "US",
    "work_arrangement": "on-site",
    "constraints": ["on-site"],
}


def runner_for(*outputs):
    prompts = []
    remaining = iter(outputs)

    def fake(prompt):
        prompts.append(prompt)
        return next(remaining)

    return IntakeRunner(fake, InMemorySaver()), prompts


def pending(runner, tid):
    snapshot = runner.inspect(tid)
    assert snapshot.next == ("await_answer",)
    assert len(snapshot.interrupts) == 1
    payload = snapshot.values["pending"]
    assert snapshot.interrupts[0].value == payload
    return payload["question_id"]


def test_clear_defaults_and_schema():
    runner, prompts = runner_for(CLEAR)
    snapshot = runner.inspect(runner.start("Data Analyst, Bangalore"))
    assert not snapshot.interrupts
    assert snapshot.values["trace"] == ["intake", "prepare_plan"]
    assert len(prompts) == 1
    plan = SearchPlan.model_validate(snapshot.values["plan"])
    assert (plan.window_days, plan.target, plan.country) == (30, 30, "IN")
    assert plan.seniority is plan.work_arrangement is plan.currency is None
    assert plan.title_variants == ["Data Analytics Specialist"]
    assert plan.assumptions
    with pytest.raises(ValidationError):
        SearchPlan.model_validate({**snapshot.values["plan"], "window_days": 0})


def test_resume_preserves_constraints_without_replayed_call():
    runner, prompts = runner_for({**VAGUE, "constraints": ["no travel"]}, AUSTIN)
    tid = runner.start("Engineer, Texas, no travel")
    qid = pending(runner, tid)
    assert len(prompts) == 1
    runner.resume(tid, qid, "Software engineering, Austin, Texas, on-site.")
    state = runner.inspect(tid).values
    assert state["request"] == "Engineer, Texas, no travel"
    assert state["history"][0]["question_id"] == qid
    assert state["plan"]["constraints"] == ["no travel", "on-site"]
    assert state["plan"]["work_arrangement"] == "on-site"
    assert state["trace"] == [
        "intake",
        "prepare_questions",
        "await_answer",
        "merge_answer",
        "intake",
        "prepare_plan",
    ]
    assert len(prompts) == 2
    with pytest.raises(IntakeError, match="no pending"):
        runner.resume(tid, qid, "duplicate")


def test_follow_up_round_limit_and_stale_answer():
    runner, prompts = runner_for(VAGUE, FOLLOW, FOLLOW)
    tid = runner.start("Engineer, Texas")
    first = pending(runner, tid)
    runner.resume(tid, first, "Software, anything")
    second = pending(runner, tid)
    assert runner.inspect(tid).values["pending"]["questions"] == ["Name a city or say statewide."]
    with pytest.raises(IntakeError, match="Stale"):
        runner.resume(tid, first, "Austin")
    runner.resume(tid, second, "anything")
    state = runner.inspect(tid).values
    assert (state["status"], state["rounds"], len(state["history"])) == ("unresolved", 2, 2)
    assert len(prompts) == 3


def test_statewide_and_explicit_limits():
    runner, _ = runner_for(
        {
            "role": "Software Engineer",
            "location": "Texas",
            "country": "US",
            "window_days": 10,
            "target": 50,
            "constraints": ["statewide Texas", "within 10 days", "target 50"],
        }
    )
    snapshot = runner.inspect(
        runner.start("Software Engineer, statewide Texas, within 10 days, target 50")
    )
    assert not snapshot.interrupts
    plan = snapshot.values["plan"]
    assert (plan["location"], plan["window_days"], plan["target"]) == ("Texas", 10, 50)
    assert "window_up_to_60_days" not in plan["broadening"]


def test_two_simultaneous_threads_are_isolated():
    runner = IntakeRunner(lambda prompt: AUSTIN if '"answer"' in prompt else VAGUE, InMemorySaver())
    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = pool.map(runner.start, ["Engineer, Texas", "Engineer, Austin"])
    first_id, second_id = pending(runner, first), pending(runner, second)
    with pytest.raises(IntakeError, match="wrong-thread"):
        runner.resume(second, first_id, "on-site")

    def submit(pair):
        runner.resume(*pair)

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(
            pool.map(
                submit,
                [
                    (first, first_id, "Austin, on-site"),
                    (second, second_id, "Software, on-site"),
                ],
            )
        )
    assert runner.inspect(first).values["history"][0]["answer"] == "Austin, on-site"
    assert runner.inspect(second).values["history"][0]["answer"] == "Software, on-site"


def test_bad_thread_answers_and_request():
    runner, prompts = runner_for(VAGUE)
    with pytest.raises(IntakeError, match="hiring request"):
        runner.start(" ")
    with pytest.raises(IntakeError, match="Invalid thread"):
        runner.inspect("broken")
    with pytest.raises(IntakeError, match="Unknown thread"):
        runner.inspect(str(uuid4()))
    tid = runner.start("Developer")
    with pytest.raises(IntakeError, match="answer between"):
        runner.resume(tid, pending(runner, tid), " ")
    assert len(prompts) == 1


@pytest.mark.parametrize("recover", [True, False])
def test_malformed_intake_has_one_repair(recover):
    runner, prompts = runner_for({"role": "Developer"}, CLEAR if recover else {"unknown": 1})
    tid = runner.start("Data Analyst, Bangalore")
    assert len(prompts) == 2
    assert "Repair invalid or missing fields" in prompts[1]
    assert runner.inspect(tid).values["status"] == ("ready" if recover else "failed")


def test_provider_error_stops_without_retry():
    def model(_):
        raise IntakeError("Gemini intake failed (TimeoutError)")

    runner = IntakeRunner(model, InMemorySaver())
    state = runner.inspect(runner.start("Data Analyst, Bangalore")).values
    assert state["status"] == "failed"
    assert state["trace"] == ["intake"]


def test_conflicting_constraints_and_missing_city_can_pause():
    runner, _ = runner_for(
        {
            "role": "Software Engineer",
            "constraints": ["remote only", "on-site only"],
            "questions": [
                {"topic": "work arrangement", "text": "Should the roles be remote or on-site?"},
                {"topic": "scope", "text": "Where should the roles be based?"},
            ],
        }
    )
    tid = runner.start("Software Engineer, remote only, on-site only")
    pending(runner, tid)
    state = runner.inspect(tid).values
    assert len(state["pending"]["questions"]) == 2
    assert "plan" not in state


def test_sqlite_survives_process_restart(tmp_path):
    script = """
import json
import socket
import sys
from langgraph.checkpoint.sqlite import SqliteSaver
from scout.runner import IntakeRunner

def deny(*args, **kwargs):
    raise AssertionError("unexpected network")
socket.socket.connect = deny
db, outputs, *resume = sys.argv[1:]
with SqliteSaver.from_conn_string(db) as saver:
    runner = IntakeRunner(lambda _: json.loads(outputs), saver)
    if resume:
        tid, question = resume
        runner.resume(tid, question, "Software engineering, Austin, Texas, on-site.")
    else:
        tid = runner.start("Engineer, Texas")
    print(json.dumps([tid, runner.inspect(tid).values]))
"""
    db = str(tmp_path / "checkpoint.sqlite")
    first = subprocess.check_output(
        [sys.executable, "-c", script, db, json.dumps(VAGUE)],
        text=True,
    )
    tid, state = json.loads(first)
    assert state["status"] == "waiting"
    second = subprocess.check_output(
        [
            sys.executable,
            "-c",
            script,
            db,
            json.dumps(AUSTIN),
            tid,
            state["pending"]["question_id"],
        ],
        text=True,
    )
    resumed, final = json.loads(second)
    assert resumed == tid
    assert final["status"] == "ready"
    assert final["plan"]["location"] == "Austin, Texas"


def test_sqlite_resume_lock_rejects_parallel_submission(tmp_path):
    db = tmp_path / "checkpoint.sqlite"
    with resume_lock(db):
        with pytest.raises(IntakeError, match="resume is in progress"), resume_lock(db):
            pytest.fail("duplicate resume acquired lock")

"""Phase 6.1 recruiter presentation and evidence-aware replay regressions."""

import json
from decimal import Decimal

import httpx2
import pytest
from test_brief import reply
from test_metrics import NOW, PLAN, record, sample

from scout.brief import MarketBrief, build_brief, default_plan, percentage
from scout.brief_export import markdown_text, render_markdown
from scout.intake import IntakeError
from scout.metrics import inspect_metrics
from scout.runner import completed_brief, replay_brief
from scout.writer import Writer, choose, configured_writer


@pytest.mark.parametrize(
    ("numerator", "denominator", "rendered"),
    [
        (1, 201, "0.5%"),
        (200, 201, "99.5%"),
        (0, 201, "0%"),
        (201, 201, "100%"),
        (2, 17, "11.8%"),
        (15, 46, "32.6%"),
        (8, 17, "47.1%"),
    ],
)
def test_percentages(numerator, denominator, rendered):
    assert percentage(Decimal(numerator) / denominator) == rendered


def test_summary_scope_grammar_and_verified_skill_names():
    plan = PLAN.model_copy(update={"role": ".NET Developer"})
    state = sample(
        [record(1, "USD 90000 annually", title=plan.role, created=NOW)],
        plan,
    )
    brief, _ = replay_brief(state)
    assert brief == replay_brief(state)[0]
    assert ".NET Developer in Austin, Texas" in brief.executive_summary[0]
    assert "1 of 1 ad reviewed" in brief.executive_summary[0]
    assert "1 known employer" in brief.executive_summary[0]
    assert "1 ad posted" in brief.executive_summary[0]
    assert "1 ad disclosed pay" in brief.executive_summary[-1]
    summary = brief.model_dump(mode="json")
    summary["executive_summary"][1] = "Node.js reached 11.8% of ads in the U.S. market."
    MarketBrief.model_validate_json(json.dumps(summary))
    assert markdown_text("C++ and Node.js (11.8%)") == "C++ and Node.js (11.8%)"


def test_writer_changes_editorial_selection_without_supplying_figures():
    state = sample(
        [
            record(1, text="SQL required", skills=[("SQL", "SQL")], created=NOW),
            record(2, text="Python required", skills=[("Python", "Python")], created=NOW),
        ]
    )
    metrics = inspect_metrics(state)
    key = next(k for k in metrics.findings.skills if metrics.findings.facts[k].label == "Python")
    offline, _ = replay_brief(state)
    writer = Writer(
        lambda _: reply(emphasis=["disclosure"], skills=[key], skills_action="emphasize_skills"),
        1,
        True,
    )
    selected, _ = replay_brief(state, writer)
    assert selected.run_notes.generation_mode == "gemini"
    assert "Observed skills included Python (1 ad)" in selected.executive_summary[-1]
    assert "SQL" not in selected.executive_summary[-1]
    assert "SQL" in " ".join(offline.executive_summary)
    assert selected.evidence_index == offline.evidence_index


def test_pay_context_and_source_classification():
    state = sample(
        [
            record(1, "USD 40,000 annually"),
            record(2, "$60,000 annually", text="Work location: Austin, United States. US only."),
        ]
    )
    brief, _ = replay_brief(state)
    body = render_markdown(brief)
    assert brief.source.name == "Synthetic fixture" and "Synthetic fixture" in body
    assert "The Adzuna API" not in body
    assert "unknown_currency" not in body
    assert "Disclosure counts any verified advertised pay" in body
    assert "Strict comparable pay" in body
    assert "Contextual comparable pay" in body
    assert "Contextual pay can include currency inferred" in body
    identical, _ = replay_brief(
        sample([record(i, f"USD {i * 10000} annually") for i in range(1, 7)])
    )
    assert render_markdown(identical).count("annual median") == 0
    assert render_markdown(identical).count("Annual median") == 1

    state.pop("source_provenance")
    assert replay_brief(state)[0].source.name == "Source unverified"
    state["source_provenance"] = "adzuna"
    assert replay_brief(state)[0].source.name == "The Adzuna API"
    state.pop("source_provenance")
    posting = next(iter(state["postings"].values()))
    posting["origins"][0]["url"] = "https://www.adzuna.com/jobs/example"
    assert replay_brief(state)[0].source.name == "The Adzuna API"


def test_empty_success_is_actionable():
    brief, _ = replay_brief(sample([], outcome="zero_results"))
    body = render_markdown(brief)
    assert "Try nearby locations" in body
    assert "Competitive** · Low confidence placeholder" in body
    assert "Synthetic fixture" in body
    assert body.count("zero postings") == 1
    assert "0/0" not in body


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("attack", ["numerical_summary", "median", "confidence", "outlook"])
def test_completed_brief_checks_authoritative_checkpoint(attack, legacy):
    state = sample([record(i, f"USD {i * 10000} annually", created=NOW) for i in range(1, 7)])
    metrics = inspect_metrics(state)
    plan = default_plan(metrics)
    if legacy:
        brief = build_brief(state, metrics, plan, "offline", legacy=True)
    else:
        brief, _ = replay_brief(state)
        state["brief_plan"] = plan.model_dump_json()
    state["brief"] = brief.model_dump_json()
    assert completed_brief(state) == brief

    data = brief.model_dump(mode="json")
    if attack == "numerical_summary":
        data["executive_summary"][0] = "The search verified 999 advertisements."
    elif attack == "median":
        next(f for f in data["insights"] if f["id"] == "strict_median")["value"] = "99000"
    elif attack == "confidence":
        data["insights"][0]["confidence"]["level"] = "High"
    else:
        data["outlook"]["label"] = "Hard to fill"
    state["brief"] = json.dumps(data)
    MarketBrief.model_validate_json(state["brief"])
    with pytest.raises(IntakeError, match="disagrees"):
        replay_brief(state)


def provider_response(payload):
    return {
        "candidates": [
            {"content": {"role": "model", "parts": [{"text": payload}]}, "finishReason": "STOP"}
        ],
        "usageMetadata": {
            "promptTokenCount": 40,
            "candidatesTokenCount": 20,
            "totalTokenCount": 60,
        },
    }


@pytest.mark.parametrize(
    ("case", "expected"),
    [
        ("success", None),
        ("invalid", "invalid_selection"),
        ("malformed", "malformed_response"),
        ("empty", "empty_response"),
        ("connect", "connect_timeout"),
        ("read", "read_timeout"),
        ("network", "transport_error"),
        (401, "authentication"),
        (403, "permission"),
        (429, "rate_limited"),
        (503, "provider_5xx"),
        (400, "unsupported_schema"),
    ],
)
def test_locked_gemini_writer_transport(monkeypatch, case, expected):
    monkeypatch.setenv("GOOGLE_GENAI_HTTP_CLIENT", "httpx2")
    requests = []

    def transport(request):
        requests.append(request)
        if isinstance(case, int):
            message = "unsupported schema private body" if case == 400 else "private body"
            return httpx2.Response(case, json={"error": {"code": case, "message": message}})
        if case in ("connect", "read", "network"):
            error = {
                "connect": httpx2.ConnectTimeout,
                "read": httpx2.ReadTimeout,
                "network": httpx2.ConnectError,
            }[case]
            raise error("private credential-bearing URL", request=request)
        payload = reply(emphasis=["invented"] if case == "invalid" else ["recency"]).payload
        text = {"empty": "", "malformed": "bad JSON"}.get(case, json.dumps(payload))
        return httpx2.Response(200, json=provider_response(text))

    adapter = configured_writer(
        "gemini-3.5-flash-lite", "fixture-key", 1, transport=httpx2.MockTransport(transport)
    )
    market = inspect_metrics(sample([record(1, created=NOW)]))
    selected = choose(market, Writer(adapter, 2, True))
    call = selected.calls[0]
    assert len(requests) == adapter.requests == 1
    assert call["http_attempts"] == 1 and call["invoked"] is True
    assert call["diagnostic"] == expected
    assert call["validated_response"] is (case == "success")
    assert "private" not in str(selected.calls) and "fixture-key" not in str(selected.calls)
    if case == "success":
        assert selected.mode == "gemini" and call["total_tokens"] == 60
    else:
        assert selected.plan == default_plan(market)
    if case == "invalid":
        assert selected.calls[1]["diagnostic"] == "budget_exhausted"
        assert selected.calls[1]["http_attempts"] == 0


def test_writer_client_and_request_construction_diagnostics(monkeypatch):
    from scout import runner

    market = inspect_metrics(sample([record(1)]))

    def fail(*args, **kwargs):
        raise ValueError("private details")

    monkeypatch.setattr(runner, "gemini_credentials", fail)
    (call,) = choose(market, runner.live_writer(1)).calls
    assert call["diagnostic"] == "client_initialization"
    assert call["invoked"] is False and call["http_attempts"] == 0

    def reject(request):
        pytest.fail("Request construction test unexpectedly reached HTTP")

    monkeypatch.setenv("GOOGLE_GENAI_HTTP_CLIENT", "httpx2")
    adapter = configured_writer(
        "gemini-3.5-flash-lite", "fixture-key", 1, transport=httpx2.MockTransport(reject)
    )
    monkeypatch.setattr(type(adapter._structured), "invoke", fail)
    (call,) = choose(market, Writer(adapter, 1, True)).calls
    assert call["diagnostic"] == "request_construction"
    assert call["invoked"] is True and call["http_attempts"] == 0

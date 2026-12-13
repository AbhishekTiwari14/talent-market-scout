"""Analyse saved postings without access to the jobs provider."""

from __future__ import annotations

import argparse
import json
import logging
import sqlite3
import sys
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import cast
from uuid import uuid4

from langgraph.checkpoint.sqlite import SqliteSaver
from langsmith import tracing_context

from scout.adzuna import DisplayName, Posting
from scout.analysis import AnalysisDependencies, AnalysisLimits, ModelReply
from scout.analysis_model import GeminiAnalysis
from scout.brief_export import export_brief
from scout.graph import IntakeState, build_graph
from scout.intake import IntakeError, SearchPlan
from scout.metrics import inspect_metrics
from scout.postings import Origin, StoredPosting
from scout.runner import IntakeRunner, gemini_credentials, replay_brief


def register_analysis_commands(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    parser = subparsers.add_parser("analyse", help="analyse saved postings without calling Adzuna")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--source", type=Path, help="completed search checkpoint opened read-only")
    source.add_argument("--synthetic", type=int, choices=range(238), metavar="0..237")
    parser.add_argument("--thread-id")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--indices", type=int, nargs="+", help="zero-based saved posting indices"
    )
    selection.add_argument("--exclude-indices", type=int, nargs="+")
    parser.add_argument("--live", action="store_true", help="permit Gemini requests")
    parser.add_argument("--gemini-budget", type=int, choices=range(1, 13), metavar="1..12")
    parser.add_argument("--concurrency", type=int, choices=(1, 2), default=1)
    parser.add_argument("--output", type=Path, required=True, help="separate analysis checkpoint")
    for command, help_text in (
        ("analysis-summary", "read analysis coverage from a checkpoint"),
        ("evidence", "inspect selected posting evidence offline"),
        ("metrics", "compute or inspect market metrics offline"),
        ("brief", "export a completed or saved market brief offline"),
    ):
        inspect = subparsers.add_parser(command, help=help_text)
        inspect.add_argument("thread_id")
        inspect.add_argument("--db", type=Path, required=True)
        if command == "evidence":
            inspect.add_argument("--id", action="append", default=[])
        elif command == "analysis-summary":
            inspect.add_argument(
                "--calls", action="store_true", help="include per-call usage and latency"
            )
        elif command == "brief":
            inspect.add_argument("--output-dir", type=Path, default=Path("runs/briefs"))


def replay_provenance(saved: IntakeState) -> IntakeState:
    metadata: IntakeState = {}
    original = saved.get("request", saved.get("summary", {}).get("request"))
    if isinstance(original, str):
        metadata["request"] = original
    if "source_provenance" in saved:
        metadata["source_provenance"] = saved["source_provenance"]
    if "history" in saved:
        metadata["history"] = saved["history"]
    return metadata


def read_checkpoint(path: Path, thread_id: str) -> IntakeState:
    uri = path.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as connection:
        saver = SqliteSaver(connection)
        # Avoid the saver's schema setup and journal-mode writes.
        saver.is_setup = True
        saved = saver.get_tuple(IntakeRunner.config(thread_id))
        if not saved:
            raise IntakeError("Unknown thread ID")
        return cast(IntakeState, saved.checkpoint["channel_values"])


def _synthetic(count: int) -> tuple[SearchPlan, dict[str, dict[str, object]]]:
    plan = SearchPlan(
        role="Data Analyst",
        location="Bangalore",
        country="IN",
        geographic_scope="city",
        title_variants=[],
        window_days=30,
        target=1,
        broadening=[],
        assumptions=[],
    )
    postings = {}
    for n in range(count):
        key = f"synthetic:{n:04}"
        item = StoredPosting(
            posting=Posting(
                id=str(n),
                title="Reporting and Insights Specialist",
                description="Analyse datasets and build dashboards. SQL and Postgres required.",
                location=DisplayName(
                    display_name="Bangalore, Karnataka", area=["India", "Karnataka", "Bangalore"]
                ),
            ),
            origins=[Origin(provider_id=str(n), country="in", round=1, page=n // 50 + 1, url=None)],
        )
        postings[key] = item.model_dump(mode="json")
    return plan, postings


def _synthetic_model(prompt: str) -> ModelReply:
    rows = json.loads(prompt[prompt.index("{") :])["postings"]
    unknown = {"verdict": "unknown", "evidence": None}
    return ModelReply(
        {
            "rows": [
                {
                    "posting_id": row["posting_id"],
                    "role": {
                        "verdict": "match",
                        "evidence": {
                            "source": "description",
                            "quote": "Analyse datasets and build dashboards.",
                        },
                    },
                    "geography": {
                        "verdict": "match",
                        "evidence": {"source": "location", "quote": "Bangalore"},
                    },
                    "seniority": unknown,
                    "work_arrangement": unknown,
                    "constraints": [],
                    "skills": [],
                    "salary": None,
                }
                for row in rows
            ]
        }
    )


def _show(data: object) -> None:
    print(json.dumps(data, indent=2, ensure_ascii=True))


def _analyse(args: argparse.Namespace) -> int:
    live: GeminiAnalysis | None = None
    limits = AnalysisLimits(concurrency=args.concurrency)
    metadata: IntakeState = {}
    if args.source:
        if not (args.thread_id and args.live and args.gemini_budget):
            raise IntakeError("Saved analysis requires --thread-id, --live and --gemini-budget")
        if args.source.resolve() == args.output.resolve() or (
            args.output.exists() and args.output.samefile(args.source)
        ):
            raise IntakeError("Choose an analysis checkpoint distinct from the source")
        saved = read_checkpoint(args.source, args.thread_id)
        if not saved.get("summary") or "postings" not in saved:
            raise IntakeError("Source thread has no completed search with saved postings")
        plan = SearchPlan.model_validate(saved["plan"])
        metadata.update(replay_provenance(saved))
        all_postings = saved["postings"]
        indexed = list(all_postings)
        selection = set(args.indices or args.exclude_indices or [])
        if any(index < 0 or index >= len(indexed) for index in selection):
            raise IntakeError("Posting index is outside the source checkpoint")
        postings = {
            key: all_postings[key]
            for index, key in enumerate(indexed)
            if (not args.indices or index in selection)
            and (not args.exclude_indices or index not in selection)
        }
        if "as_of" in saved:
            metadata["as_of"] = saved["as_of"]
        if postings.keys() == all_postings.keys():
            for field in ("search_history", "termination", "summary", "warnings"):
                if field in saved:
                    metadata[field] = saved[field]
        try:
            live = GeminiAnalysis(*gemini_credentials(), args.gemini_budget)
        except IntakeError:
            raise
        except Exception:
            raise IntakeError("Could not initialize the configured Gemini model") from None
        deps = AnalysisDependencies(live, limits)
    else:
        if (
            args.live
            or args.gemini_budget
            or args.thread_id
            or args.indices
            or args.exclude_indices
        ):
            raise IntakeError("Synthetic analysis takes no live or saved-source arguments")
        plan, postings = _synthetic(args.synthetic)
        deps = AnalysisDependencies(_synthetic_model, limits)
        metadata["source_provenance"] = "synthetic"
        metadata["as_of"] = datetime(2026, 1, 1, tzinfo=UTC).isoformat()
    thread_id = str(uuid4())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    initial: IntakeState = {
        **metadata,
        "analysis_requested": True,
        "plan": plan.model_dump(mode="json"),
        "postings": postings,
        "new_ids": list(postings),
    }
    with SqliteSaver.from_conn_string(str(args.output)) as saver, tracing_context(enabled=False):
        graph = build_graph(lambda _: None, saver, analysis=deps)
        config = IntakeRunner.config(thread_id)
        config["max_concurrency"] = limits.concurrency
        state = graph.invoke(initial, config)
    _show(
        {
            "thread": thread_id,
            **state["analysis_summary"],
            "gemini_http_attempts": live.requests if live else 0,
            "adzuna_http_attempts": 0,
        }
    )
    return 2 if state["analysis_summary"]["failed"] else 0


def _inspect(args: argparse.Namespace) -> int:
    state = read_checkpoint(args.db, args.thread_id)
    if args.command == "brief":
        brief, _ = replay_brief({**state, **replay_provenance(state)})
        print(f"Brief files: {export_brief(brief, args.output_dir, args.thread_id)}")
        return 0
    if args.command == "metrics":
        result = inspect_metrics(state)
        _show(result.model_dump(mode="json"))
        return 2 if result.findings.retryable_error else 0
    if "analysis_summary" not in state:
        raise IntakeError("This thread has no posting analysis summary")
    if args.command == "analysis-summary":
        summary = state["analysis_summary"]
        _show(summary)
        if args.calls:
            _show(list(state.get("analysis_calls", {}).values()))
        return 2 if summary["unique"] and not summary["analysed"] else 0

    postings = state.get("postings", {})
    rows = state.get("analysis_rows", {})
    if not args.id:
        _show(sorted(postings))
        return 0
    evidence = []
    for key in dict.fromkeys(args.id):
        if key not in postings:
            raise IntakeError("Unknown posting ID")
        posting = StoredPosting.model_validate(postings[key])
        evidence.append(
            {
                "posting_id": key,
                "analysis": rows.get(key),
                "origins": [
                    origin.model_dump(mode="json", exclude={"url"}) for origin in posting.origins
                ],
                "provider_salary_observations": [
                    pay.model_dump(mode="json") for pay in posting.pay_observations
                ],
                "provider_salary_conflict": posting.salary_conflict,
                "later_source_change": posting.analysis_source_changed,
            }
        )
    _show(evidence)
    return 0


def run_analysis_command(args: argparse.Namespace) -> int:
    previous = logging.root.manager.disable
    logging.disable(sys.maxsize)
    try:
        return _analyse(args) if args.command == "analyse" else _inspect(args)
    except IntakeError as error:
        print(error, file=sys.stderr)
    except (OSError, sqlite3.Error, ValueError):
        print("Could not read or validate the local analysis checkpoint", file=sys.stderr)
    finally:
        logging.disable(previous)
    return 2

# Talent Market Scout

A local job market research tool with checkpointed hiring intake and opt-in job searches.

## Requirements

- Windows with PowerShell, Python 3.12, Git, and [uv](https://docs.astral.sh/uv/)

## Set up

```powershell
uv sync --locked
uv run scout --help
```

Copy `.env.example` to `.env` and fill in credentials locally for live probes. `.env` is ignored by Git. Never paste credentials into source, issues, or logs.

Check local configuration without making network requests:

```powershell
uv run scout config-check
```

## Development checks

```powershell
uv run ruff check .
uv run ruff format --check .
uv run mypy src
uv run pytest -q
```

Tests and CI use local fixtures only.

## Hiring intake

Starting or resuming intake uses the configured Gemini model. Each run ends at a validated
search plan or a status explaining why the plan could not be created.

```powershell
uv run scout start "Data Analyst, Bangalore"
uv run scout start "Engineer, Texas"
uv run scout inspect "<thread-id>"
uv run scout resume "<thread-id>" --question-id "<question-id>" --answer "Software engineering, Austin, Texas, on-site."
uv run scout plan "<thread-id>"
```

Use the IDs printed by the paused run. The same commands work from a new terminal in the
project directory. The local checkpoint is `runs/intake.sqlite`; set `SCOUT_CHECKPOINT` to use
a different file. Inspect and plan read the checkpoint without contacting Gemini. Checkpoints
contain the request and answers, so keep them private.

Plans report `country` as an ISO alpha-2 code and `geographic_scope` as `city`, `region`, or
`country`. A country-wide plan has a null `location`. Earlier checkpoints remain readable
and may lack the scope field. The plan's `role` is always the primary search title.
`title_variants` lists optional alternatives and can be empty.

The graph asks at most two rounds of clarification. `await_answer` can replay on resume,
so the preceding node prepares all question text and the answer is merged in a separate node.

## Search a validated plan

```powershell
uv run scout search "<thread-id>" --live --http-budget 1 --retries 0
uv run scout summary "<thread-id>"
uv run scout inspect "<thread-id>"
uv run scout plan "<thread-id>"
```

The first command calls Gemini to select the tool arguments and permits one Adzuna HTTP
attempt for this run. Start and resume use Gemini for intake and stop at the validated
plan. Summary, inspect, and plan read the local checkpoint without provider calls.
Repeating search on a completed thread displays the saved summary. Interrupted searches
can have spent quota, so Scout requires a fresh run to try again.

The default search policy allows one page of up to 50 postings per query, up to three
logical queries, and up to 16 total HTTP attempts including retries. For a larger
explicit target, `--pages-per-round 6` and `--page-budget 12` allow additional pages within
the same query. Set the HTTP budget to fit the provider quota before invoking a search.
A region is sent through the Adzuna region hierarchy, while nationwide search omits
the location filter. Scope and explicit date limits are kept through broadening.

Sufficiency counts unique postings with provisional title and scope evidence. Uncertain
postings are kept separately. The summary reports query totals individually, successful
sample counts, and incomplete coverage when a later page or query fails. The checkpoint
also contains posting snippets and attribution fields, so keep the database local.

## Graph

The generated Mermaid diagram uses dashed edges for routing decisions.

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	intake(intake)
	prepare_questions(prepare_questions)
	await_answer(await_answer)
	merge_answer(merge_answer)
	prepare_plan(prepare_plan)
	unresolved(unresolved)
	prepare_search(prepare_search)
	choose_tool(choose_tool)
	fetch_page(fetch_page)
	deduplicate(deduplicate)
	evaluate_relevance(evaluate_relevance)
	next_page(next_page)
	broaden(broaden)
	summarize_search(summarize_search)
	__end__([<p>__end__</p>]):::last
	__start__ -.-> intake;
	__start__ -.-> prepare_search;
	await_answer --> merge_answer;
	broaden --> choose_tool;
	choose_tool -.-> fetch_page;
	choose_tool -.-> summarize_search;
	deduplicate --> evaluate_relevance;
	evaluate_relevance -.-> broaden;
	evaluate_relevance -.-> next_page;
	evaluate_relevance -.-> summarize_search;
	fetch_page -.-> deduplicate;
	fetch_page -.-> summarize_search;
	intake -.-> __end__;
	intake -.-> prepare_plan;
	intake -.-> prepare_questions;
	intake -.-> unresolved;
	merge_answer -.-> __end__;
	merge_answer -.-> intake;
	next_page --> fetch_page;
	prepare_questions --> await_answer;
	prepare_search -.-> choose_tool;
	prepare_search -.-> summarize_search;
	prepare_plan --> __end__;
	summarize_search --> __end__;
	unresolved --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

## Live feasibility probes

```powershell
uv run scout probe --live --market bangalore
uv run scout probe --live --market austin
```

Each probe checks whether `SCOUT_MODEL` emits a valid search tool call before contacting
Adzuna. It requests one page of up to 20 postings and uses up to two posting snippets for
Gemini schema checks. Request reservations persist under `runs/p1-adzuna-budget/`;
the three-slot limit includes failed requests. The remaining slot is for diagnostics.

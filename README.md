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

The first command permits one Adzuna HTTP attempt. Gemini selects the tool arguments and
analyses the unique postings on that page. Start and resume stop at the validated
plan. Summary, inspect, and plan read the local checkpoint without provider calls.
Repeating search on a completed thread displays the saved summary. Interrupted searches
can have spent quota, so Scout requires a fresh run to try again.

The default search policy allows one page of up to 50 postings per query, up to three
logical queries, and up to 16 total HTTP attempts including retries. For a larger
explicit target, `--pages-per-round 6` and `--page-budget 12` allow additional pages within
the same query. Set the HTTP budget to fit the provider quota before invoking a search.
A region is sent through the Adzuna region hierarchy, while nationwide search omits
the location filter. Scope and explicit date limits are kept through broadening.

Sufficiency counts unique postings with validated semantic role, location, and mandatory
constraint evidence. Matching state metadata leaves a city-specific location uncertain.
An extraction failure below the target ends the search with partial coverage and preserves
successful results. Query totals remain attached to their individual queries.

Each new posting ID is sent to a LangGraph worker in a batch of up to 20. The JSON
prompt, including instructions, is capped at 24,000 UTF-8 bytes. Live analysis defaults
to one concurrent batch and supports `--analysis-concurrency 2`. The search command's
`--analysis-budget` caps Gemini extraction calls, including one targeted repair per
batch, separately from tool selection and the Adzuna HTTP budget. Later duplicate
postings retain provenance and provider pay observations. A change to their text or
location is flagged while the original analysis source stays available for inspection.

## Analyse saved postings

Run the same analysis nodes against a completed search checkpoint. The source is opened
read-only, including earlier P3 checkpoints. This command has no jobs provider and
writes a new analysis thread to a separate checkpoint. It sends only the selected
posting snippets and role constraints to Gemini. Set an explicit Gemini budget
of up to 12 requests. `--indices` selects zero-based positions in the saved posting
order. Omit it to analyse the complete saved set.

```powershell
uv run scout analyse --source runs/search.sqlite --thread-id "<search-thread-id>" --indices 0 2 4 --live --gemini-budget 2 --output runs/analysis.sqlite
uv run scout analysis-summary "<analysis-thread-id>" --db runs/analysis.sqlite --calls
uv run scout evidence "<analysis-thread-id>" --db runs/analysis.sqlite
uv run scout evidence "<analysis-thread-id>" --db runs/analysis.sqlite --id "<posting-id>"
```

The last three commands work offline and also accept a completed P4 search thread and
its database. The summary distinguishes fully validated, partially usable, and failed
rows and separately counts unresolved relevance. A bad skill or salary claim leaves
verified fields usable. City queries can remain geographically uncertain with only
regional metadata. Verified remote eligibility is recorded separately.
`--calls` shows validation, latency, and token usage when provided. Select IDs in the
evidence view to display spans and field validation reasons. Currency and pay period
require support in the salary quote. Provider pay and prediction flags are stored
separately from explicit pay. Keep checkpoints private
because they contain posting snippets and intake details. Job data originate from
[The Adzuna API](https://www.adzuna.co.uk/).

Use the synthetic path to verify the compiled graph without provider access.

```powershell
uv run scout analyse --synthetic 201 --output runs/analysis-smoke.sqlite
uv run scout evidence "<analysis-thread-id>" --db runs/analysis-smoke.sqlite --id synthetic:0200
```

## Graph

The generated Mermaid diagram uses dashed edges for routing decisions. Each Send from
`prepare_analysis` launches an `analyse_batch` worker. The keyed reducer collects
their writes before `validate_analysis` checks cumulative coverage.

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
	prepare_analysis(prepare_analysis)
	analyse_batch(analyse_batch)
	validate_analysis(validate_analysis)
	__end__([<p>__end__</p>]):::last
	__start__ -.-> intake;
	__start__ -.-> prepare_analysis;
	__start__ -.-> prepare_search;
	analyse_batch --> validate_analysis;
	await_answer --> merge_answer;
	broaden --> choose_tool;
	choose_tool -.-> fetch_page;
	choose_tool -.-> summarize_search;
	deduplicate --> prepare_analysis;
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
	prepare_analysis -.-> analyse_batch;
	prepare_analysis -.-> validate_analysis;
	prepare_questions --> await_answer;
	prepare_search -.-> choose_tool;
	prepare_search -.-> summarize_search;
	validate_analysis -.-> __end__;
	validate_analysis -.-> evaluate_relevance;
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

# Talent Market Scout

A local recruiter workspace for researching a hiring request and exporting an evidence-backed
market brief. The Streamlit dashboard and CLI use the same checkpointed LangGraph workflow.

## Requirements

- Windows with PowerShell, Python 3.12, Git, and [uv](https://docs.astral.sh/uv/)

## Set up

```powershell
uv sync --locked
uv run streamlit run src/scout/app.py
```

### Demonstration mode

The app listens on localhost and starts in **Demo** mode. It runs the full graph with
fictional postings and deterministic provider substitutes. No credentials are required.
Select an example to fill the request, then press Enter or the send arrow. Use Shift+Enter for a new line.

- **Data Analyst, Bangalore** shows skill evidence and a supported annual pay band.
- **Engineer, Texas** pauses for discipline and location. Enter
  `Software engineering, statewide` or `Software engineering, Austin`, then send the reply to resume the same graph thread. The salary example has an unclear
  pay period.
- **Senior Backend Engineer, Bengaluru, India, hybrid** illustrates sparse coverage without
  verified pay.

### Live mode

Copy `.env.example` to `.env` and set `ADZUNA_APP_ID`, `ADZUNA_APP_KEY` and
`GOOGLE_API_KEY` locally. The app displays configuration status. Selecting **Live**
and explicitly generating or continuing a brief allows provider calls.

The default plan targets 30 relevant ads in an initial 30-day window. The app starts with one
page per logical search, up to three logical searches and at most three Adzuna HTTP attempts
total. Retries default to zero and each retry uses an attempt. Extraction is sequential with
up to 24 extraction calls and up to two writer calls. Gemini intake and search-tool selection
have separate graph limits. Use **Settings** to adjust the stage budgets within
the shown ranges. Enter explicit scope, date, and target constraints in the hiring request.
The CLI has its own defaults documented below.

`SCOUT_MODEL` selects the Gemini model for intake, clarification, tool selection and the
brief writer. Posting analysis also uses that model unless you set `SCOUT_ANALYSIS_MODEL`.
An empty override uses the primary model. When both are absent the default is
`gemini-3.5-flash-lite`. Process environment variables take precedence over `.env`.

To opt in to split routing for a local demo process, set both variables before launch.

```powershell
$env:SCOUT_MODEL = 'gemini-3.1-flash-lite'
$env:SCOUT_ANALYSIS_MODEL = 'gemini-3.8-flash'
uv run streamlit run src/scout/app.py
```

For a future single-model run, set `SCOUT_MODEL` to `gemini-3.1-flash-lite` and set
`SCOUT_ANALYSIS_MODEL` to an empty string so it also overrides any value in `.env`.
The 3.8 Flash extraction adapter paces batches and repairs to five starts per rolling
minute per process. Separate processes share the provider's project quota. Verify model
access and remaining quota before selecting **Live**. The saved-checkpoint recovery
used a separate dispatch guard. Normal runs use the stage budgets described above.

### Review and export

If the request is ambiguous, Scout displays the graph's questions and takes one answer for the
batch. After up to two rounds it either continues on the original thread or shows what still
needs clarification. **New analysis** clears the active context and starts the next request on
a fresh thread. **History** reopens the last five completed or partial briefs in this tab
without new requests. Refreshing clears this list. **Download** offers both formats.
Streamlit sessions keep their own checkpoints under `runs/ui/`. Keep those
files private. A new browser session starts fresh.

Use **Evidence explorer** to distinguish support, numerator and eligible membership, read
confidence explanations, and inspect a few verified excerpts where the current checkpoint
supplies them. IDs shown on screen are capped. The JSON download includes complete membership
for the published findings. JSON and Markdown are produced from the same validated brief.
Inspecting a brief or downloading either format does not use provider quota.

Counts describe observed ads, and provider totals are estimates. Coverage can be capped or
partial. Salary disclosure and annual comparability are separate measures. A thin sample
can yield a Low-confidence outlook placeholder and no recommended pay band. The demand
outlook does not measure candidate supply or time-to-hire.

### CLI setup

```powershell
uv run scout --help
```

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
batch and any bounded 503 repeat, separately from tool selection and the Adzuna HTTP
budget. A 401, 403, or 429 immediately stops queued extraction; persistent 503 or
excessive `Retry-After` stops it after the bounded retry decision. An already-sent batch
may finish. Run details count each actual extraction send. Later duplicate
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

## Market brief

Use the live workflow to go from a hiring request to a validated JSON and Markdown brief.
If Scout asks a question, copy the thread and question IDs from its output. The resume
command requires live opt-in and reuses the original provider budgets stored on the thread.

```powershell
uv run scout run "Data Analyst in Bangalore" --live --http-budget 3 --analysis-budget 9 --writer-budget 2
uv run scout run "Hire an engineer in Texas" --live --http-budget 3 --analysis-budget 9 --writer-budget 2
uv run scout resume "<thread-id>" --question-id "<question-id>" --answer "Software Engineer in Austin, on-site" --live
```

Both commands write `brief.json` and `brief.md` together under
`runs/briefs/<thread-id>/`. Use `--output-dir` to choose another parent directory.
The export folder inherits permissions from that parent, including on Windows.
Use a new, locally accessible parent to re-export a pair from an earlier run.
`start`, `plan`, and `search` retain their individual entry points. Export a completed
brief again or generate one deterministically from a completed search or analysis
checkpoint with the read-only `brief` command. It uses no credentials or provider calls.

```powershell
uv run --offline scout brief "<thread-id>" --db runs/intake.sqlite --output-dir runs/briefs
uv run --offline scout analyse --synthetic 12 --output runs/brief-demo.sqlite
uv run --offline scout brief "<analysis-thread-id>" --db runs/brief-demo.sqlite
```

Both UTF-8 files come from one validated `MarketBrief`. The Markdown leads with the client
summary, hiring recommendations and outlook, then shows comparable measures with support,
confidence and evidence references. The versioned JSON includes
the facts, explicit numerators and denominators, confidence explanations, ordered
clarifications, query and page history, salary exclusions and deduplicated evidence sets.
Look up a Markdown reference in the JSON, then pass a posting ID to `scout evidence` on
the source checkpoint for the validated source span. Keep real-market exports private by
default. Sanitized submission briefs may be published as attributed research samples
after evidence and publication checks pass. Keep raw postings and checkpoints private.

The [published samples](samples/README.md) are earlier Adzuna searches from
12 December 2026, rendered offline from saved posting analysis. Verify their
public files with the pinned historical profiles.

```powershell
uv run --offline python -m scout.sample_validator --clear-profile historical --ambiguous-profile historical
```

To verify the figures and provenance from private evidence, add `--checkpoint`,
`--clear-thread` and `--ambiguous-thread`. Use `--clear-checkpoint` and
`--ambiguous-checkpoint` when the markets are in different databases. The verifier
opens the source read-only and replays a historical analysis-only snapshot offline.
Both formats identify synthetic fixtures. Historical source attribution depends on the
provenance retained by the checkpoint.

Reopening a completed checkpoint compares its brief with the saved evidence and narrative
selection. Scout also checks supported historical projections created before narrative
selections were saved. Standalone JSON validation checks structure and internal evidence
references. Full verification requires the original checkpoint.

Gemini selects summary emphasis and recommendation templates from a small catalogue of
verified facts. It receives no posting corpus, evidence ID arrays or raw provider data.
One targeted repair is available within the writer budget. An invalid selection, writer
outage or zero writer budget uses grounded templates. Sanitized checkpoint diagnostics
distinguish initialization, writer invocations, HTTP attempts and accepted selections.
An empty
successful search and a search with zero verified relevant ads each produce a qualified
brief. A partial search or analysis retains its usable evidence and shows the coverage
limits. A complete provider or analysis failure returns an error without a brief.

An observed salary band requires at least five strictly comparable disclosures.
Pay disclosure includes any verified advertised pay. Contextual compensation may use
qualified currency inference. Markdown reports a single distribution when the strict and
contextual results match, and shows both when they differ.
Snippets can omit skills. The outlook uses observed demand pressure and measures
neither candidate supply nor time-to-hire.

## Graph

The generated Mermaid diagram uses dashed edges for routing decisions. Each Send from
`prepare_analysis` launches an `analyse_batch` worker. The keyed reducer collects
their writes before `validate_analysis` checks cumulative coverage.
For a brief-enabled run, `generate_brief` selects the narrative and `validate_brief`
commits the validated result to the thread. Offline replay uses the same graph nodes.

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
	compute_metrics(compute_metrics)
	generate_brief(generate_brief)
	validate_brief(validate_brief)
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
	__start__ -.-> generate_brief;
	__start__ -.-> intake;
	__start__ -.-> prepare_analysis;
	__start__ -.-> prepare_search;
	analyse_batch --> validate_analysis;
	await_answer --> merge_answer;
	broaden --> choose_tool;
	choose_tool -.-> fetch_page;
	choose_tool -.-> summarize_search;
	compute_metrics -.-> __end__;
	compute_metrics -.-> generate_brief;
	deduplicate --> prepare_analysis;
	evaluate_relevance -.-> broaden;
	evaluate_relevance -.-> next_page;
	evaluate_relevance -.-> summarize_search;
	fetch_page -.-> deduplicate;
	fetch_page -.-> summarize_search;
	generate_brief -.-> __end__;
	generate_brief -.-> validate_brief;
	intake -.-> __end__;
	intake -.-> prepare_plan;
	intake -.-> prepare_questions;
	intake -.-> unresolved;
	merge_answer -.-> __end__;
	merge_answer -.-> intake;
	next_page --> fetch_page;
	prepare_analysis -.-> analyse_batch;
	prepare_analysis -.-> validate_analysis;
	prepare_plan -.-> __end__;
	prepare_plan -.-> prepare_search;
	prepare_questions --> await_answer;
	prepare_search -.-> choose_tool;
	prepare_search -.-> summarize_search;
	summarize_search --> compute_metrics;
	validate_analysis -.-> __end__;
	validate_analysis -.-> compute_metrics;
	validate_analysis -.-> evaluate_relevance;
	unresolved --> __end__;
	validate_brief --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

## Market metrics

The graph computes metrics after the final search summary. Inspect a completed run
or recompute an older checkpoint from its validated rows with a read-only command.
The command makes no Gemini or Adzuna requests. Use a synthetic run to try it locally.

```powershell
uv run --offline scout analyse --synthetic 5 --output runs/metrics-demo.sqlite
uv run --offline scout metrics <thread-id> --db runs/metrics-demo.sqlite
```

The versioned JSON contains typed facts, an evidence index, posting-level source
spans and exclusion reasons, and search page logs. Each fact resolves to its
supporting and eligible posting IDs. Rates carry a separate numerator and its
evidence key. Imports recalculate the findings from their evidence. The
`metrics` command recomputes older 5.0 checkpoints from their saved rows and
query history in memory. Use the `evidence` command on the same checkpoint to
inspect analysis decisions.

- **Demand.** Count unique verified relevant ads for market metrics. Report
  unresolved, irrelevant and failed analyses separately. Provider totals stay per
  query and page because results overlap. Coverage uses the executed queries,
  contiguous successful pages and consistent provider totals. Search can reach
  the posting target with results still outstanding. Rejected rows reduce
  coverage and are counted in the page logs. Market metrics describe observed ads,
  which may cover multiple vacancies. Search caps, broadening and target shortfalls
  affect interpretation. Date coverage uses relevant ads. The recency denominator
  includes only valid dates at or before the frozen UTC reference time. The inclusive
  recency interval starts seven days earlier. Dates lacking a time zone use UTC.
- **Geography and employers.** Use the validated work-location evidence. Classify
  each ad once as local, explicitly multi-location, eligible remote, unresolved or
  mismatched. A verified city quote can resolve to a longer work-location clause
  that lists distinct locations. Preserve unknown eligibility when the snippet gives too little
  detail. Count known employers after normalizing case, punctuation, whitespace
  and common legal suffixes. Keep unknown employers separate.
- **Skills and titles.** Count each verified canonical skill once per relevant ad.
  Divide skill counts by all relevant ads and give verified skill coverage
  separately. Snippet omissions leave skill requirements unknown. Rank by count
  and break ties using the normalized label. The suggested title uses the most
  frequent compatible observed title with requested seniority when supported,
  otherwise the canonical requested role.
- **Compensation.** Count verified explicit disclosures, strict comparable pay and
  contextual comparable pay separately. Each coverage rate uses all relevant ads.
  With zero relevant ads, rates are unavailable. The requested currency takes
  precedence over the market currency. Annual pay is unchanged, monthly pay is
  multiplied by 12 and weekly pay by 52. Explicit full-time hourly pay uses stated
  weekly hours or an identified assumption of 40 hours per week for 52 weeks.
  Apply an unambiguous shared unit to both abbreviated bounds before computing
  the range midpoint. Each posted range contributes one midpoint. P25, median and P75 use linear
  interpolation at `(n − 1) × p` over pooled annual values. Predictions, provider
  numbers without verified advertised evidence, unsafe schedules, unclear units,
  conflicting pay, and other currencies are excluded from the comparable views.
  No currency conversion is performed. The contextual view can infer USD from a
  bare dollar sign with an established period and explicit US work and pay scope
  without conflicting evidence. Other ambiguous currency symbols stay unknown.
  Inferred currency caps confidence at Medium and any view using it omits its own
  salary band. One comparable ad yields a single observation. Two to four yield
  descriptive quartiles. Five or more strict observations can support an observed
  P25–P75 starting band qualified by coverage.
- **Confidence and outlook.** High requires at least 30 supporting ads, 80%
  usable evidence coverage and no material conflict. Medium requires at least
  10 supporting ads and 50% coverage. Other findings are Low. Partial or
  incomplete analysis, snippets for skill findings and currency inference cap
  confidence at Medium. Material conflicts cap confidence at Low. The demand
  proxy defaults to Competitive. A complete 30-day search needs at least 30
  relevant ads and 80% date and employer coverage. Within those conditions,
  Hard to fill requires at least 50% recent ads and 10 employers. Favourable
  requires at most 15% recent ads and four employers. Thin or incomplete results
  use the Low-confidence Competitive fallback. A complete provider outage or
  failure to assess every fetched posting returns a retryable error and suppresses
  the outlook. The feed leaves candidate supply and time-to-hire unmeasured.

Market data attribution [The Adzuna API](https://www.adzuna.co.uk/).

## Live feasibility probes

```powershell
uv run scout probe --live --market bangalore
uv run scout probe --live --market austin
```

Each probe checks whether `SCOUT_MODEL` emits a valid search tool call before contacting
Adzuna. It requests one page of up to 20 postings and uses up to two posting snippets for
Gemini schema checks. Request reservations persist under `runs/p1-adzuna-budget/`;
the three-slot limit includes failed requests. The remaining slot is for diagnostics.

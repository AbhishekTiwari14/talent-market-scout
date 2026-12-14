# Talent Market Scout

Scout turns a hiring request into a source-backed market brief. It searches a bounded page of job ads, checks evidence by posting, and exports validated JSON and Markdown. The [Bangalore brief](samples/clear/brief.md) found 46 matching ads and no verified pay disclosures. The [Manchester brief](samples/ambiguous/brief.md) reports four comparable annual pay observations, a £78,750 median, and no recommended starting band. See the [sample guide](samples/README.md) and the [one-page architecture write-up and full graph](docs/architecture.md#compiled-graph).

## Run the public synthetic demo locally

The demo runs the same graph with fictional ads and employers. It makes no provider requests and needs no keys. Historical samples are real Adzuna research; demo results are fictional and are labeled in the app.

1. Install [uv](https://docs.astral.sh/uv/) and Python 3.12.
2. Clone the repository and enter its folder:

   ```powershell
   git clone https://github.com/AbhishekTiwari14/talent-market-scout.git
   cd talent-market-scout
   uv python install 3.12
   uv sync --locked
   uv run streamlit run src/streamlit_app.py
   ```

3. Choose an example to start. **Engineer · Texas** asks for the engineering discipline and geographic scope; answer **Software engineering, Austin** to resume the same thread. The other examples cover Data Analyst in Bangalore and a sparse senior backend market in Bengaluru. Each journey includes evidence, charts and JSON/Markdown downloads. Other free-text requests receive guidance and are not researched.

The public entrypoint is synthetic-only. It never reads local `.env` credentials or calls Gemini or Adzuna, even if placeholder credentials are present. The examples use fixed synthetic inputs and do not predict what a live search will return. Their mock transport makes no network requests. Bangalore and Manchester links in the app open separate historical real-world briefs; those completed reports are not interactive examples.

## Run the normal local application

The normal local entrypoint preserves both Synthetic demo and Live providers:

```powershell
uv sync --locked
uv run streamlit run src/scout/app.py --server.address=127.0.0.1
```

It starts in Synthetic demo. Select Live only when you intend to make provider requests and have configured local credentials as described below. The loopback binding keeps this credential-enabled launch available only on the local machine. The CLI also retains its explicit `--live` option.

## Community Cloud

Create a Community Cloud app from this repository and set **Main file path** to `src/streamlit_app.py`. Python 3.12 is selected by `.python-version`; Cloud installs dependencies from the committed `uv.lock`. No Streamlit Secrets are required. The deployment can use an empty Secrets configuration. The public entrypoint accepts the platform's server binding and keeps each visitor's SQLite checkpoint in a separate temporary directory; checkpoints are discarded when the session is released or the process restarts. Cloud filesystem persistence is not used. This repository documents deployment preparation only; it does not imply that a hosted app is deployed.

## Live mode

Live mode calls Gemini and The Adzuna API. It is opt-in: select **Live** in the app or pass `--live` to a CLI search. Create a local `.env` only if one does not already exist, then edit it locally:

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Set `ADZUNA_APP_ID`, `ADZUNA_APP_KEY`, and `GOOGLE_API_KEY` in that local file. Do not put their values in documentation or commit `.env`. `SCOUT_MODEL` chooses intake, clarification, search-tool selection and narrative writing; the shared fallback is `gemini-3.1-flash-lite`. `SCOUT_ANALYSIS_MODEL` is an optional extraction-only override. Leave it blank or commented to use the primary model. Process environment values override `.env`. To override stale model names in `.env` for one PowerShell session:

```powershell
$env:SCOUT_MODEL = "gemini-3.1-flash-lite"
$env:SCOUT_ANALYSIS_MODEL = "gemini-3.1-flash-lite"
uv run streamlit run src/scout/app.py
```

The app starts in Synthetic demo. Select **Live** before sending a request. Its default limits are 3 Adzuna HTTP attempts, one page per logical search, up to 3 pages total, no retries, 24 extraction calls, and 2 narrative calls. Gemini intake and search-tool selection have separate calls. The default CLI allows one page per search across up to 3 query rounds, 12 pages total, 16 HTTP attempts, up to 2 retries per page, 24 extraction calls and 2 narrative calls. Those limits are independent; choose smaller budgets for a deliberately bounded run. The reproducible live CLI example below uses 3 HTTP attempts, 9 extraction calls and 2 narrative calls.

```powershell
uv run scout run "Engineer, Texas" --live --http-budget 3 --analysis-budget 9 --writer-budget 2
```

If the run pauses, copy the **thread ID** and **question ID** printed by your own run. Answer the pending clarification and resume that same run:

```powershell
uv run scout resume "<thread-id-from-your-run>" --question-id "<question-id-from-your-run>" --answer "Software engineering, Austin" --live
```

`uv run --offline` only disables package downloads and resolution. It does not disable provider calls made by Scout. Commands that contact a provider are marked Live and use stored, bounded budgets. `scout config-check`, checkpoint inspection, sample validation and synthetic demos make no provider calls.

Gemini 3.8 Flash can be selected as the optional extraction override. Scout paces that extraction model at five requests per rolling minute, shared across extraction instances in the process. This is pacing behavior, not a service or quota guarantee.

## Graph

The CLI, local app and public synthetic app use the same compiled LangGraph workflow. Its two main decisions are whether intake needs clarification and whether verified relevance evidence is sufficient to continue or broaden a search. The [full compiled graph](docs/architecture.md#compiled-graph) was rendered from the executable graph without contacting providers.

The model proposes intake fields and search-tool arguments. Python verifies that they preserve the validated plan, geographic scope, dates and budgets before a provider call. Job ads are untrusted input. Extraction workers return evidence spans; deterministic checks validate those spans and posting IDs before Python computes counts, salary statistics and confidence. The writer may choose among verified fact IDs, but cannot supply figures. Export validation runs before JSON and Markdown are saved.

Typed graph state owns the request, fixed UTC reference time, clarification history, search plan, budgets, query/page history, postings, analysis results and brief. LangGraph checkpoints it in SQLite. The CLI uses `runs/intake.sqlite` by default; local Streamlit sessions get separate checkpoints under `runs/ui/`, while public sessions use isolated temporary storage. Resume checks the pending question ID against the same thread while holding a SQLite lock. Local checkpoints can include requests and source snippets and should remain private.

## Evidence, limits and confidence

Scout deduplicates by posting ID, cites source-backed evidence and counts each posting once per finding. Provider estimates are query-level estimates, not observed ads. A capped sample can contain multiple ads for one vacancy, syndicated listings or reposts; posting counts do not establish distinct jobs or employers. Data attribution belongs to [The Adzuna API](https://www.adzuna.co.uk/).

High confidence requires at least 30 supporting ads, 80% usable evidence coverage and no material conflict. Medium requires at least 10 ads and 50% coverage. Otherwise confidence is Low. Metric-specific limits apply: partial analysis, truncated skill evidence and inferred currency cap confidence at Medium; material source or compensation conflicts cap it at Low. The market outlook is an ad-based demand proxy. Thin or incomplete samples use a Low-confidence Competitive placeholder; the data do not measure candidate supply or hiring duration.

Pay disclosure, strict comparability and contextual comparability have separate evidence sets. A posted range contributes one midpoint. Annual amounts stay annual; monthly amounts multiply by 12 and weekly amounts by 52. Explicit hourly amounts use stated hours or the documented full-time assumption. No foreign exchange conversion is performed. Contextual pay may include limited, explicit currency inference and is capped at Medium confidence; inferred currency cannot support a band in that view. One comparable observation is shown alone; two to four support descriptive quartiles. A starting band requires at least five strict, comparable observations. Predicted amounts, unverified provider numbers, unknown periods or units, unsafe schedules, conflicting values and other currencies are excluded from strict pay.

Search is capped by page and HTTP budgets. Each new posting ID is extracted in a batch of up to 20; the prompt is capped at 24,000 UTF-8 bytes, and source snippets can omit skills or duties. A failed extraction stops queued work and can leave a partial sample. Adzuna retries count toward the HTTP budget. Gemini can make one bounded 503 retry or one targeted schema repair for the current extraction request; authentication and rate-limit failures stop queued extraction, while an already sent batch may finish. There is no automatic model switching or recovery from a saved checkpoint. Manual replay is a separate operation. Repeated advertiser names and similar postings can signal concentration or syndication; they do not prove a unique vacancy or independent employer.

## Samples and verification

The [sample index](samples/README.md) explains the selected Bangalore and Manchester briefs, exclusions and recovery limitations. Austin remains available as an additional historical example under [`examples/austin`](examples/austin/brief.md). Validate the published pair with both explicit profiles:

```powershell
uv run --offline python -m scout.sample_validator --clear-profile historical --ambiguous-profile manchester
```

The historical Austin profile remains covered by the offline tests. The optional Gemini and Adzuna providers are not called by this command. Install the locked environment and run the local checks with:

```powershell
uv sync --locked
uv run ruff check .
uv run ruff format --check .
uv run mypy src
uv run pytest -q
```

For an offline 201-posting graph smoke, run `uv run scout analyse --synthetic 201 --output runs/analysis-smoke.sqlite`; use the returned analysis thread ID with `uv run scout evidence "<thread-id>" --db runs/analysis-smoke.sqlite --id synthetic:0200` to inspect one row. To check configuration and CLI options without credentials, run `uv run scout config-check` and `uv run scout --help`.

Sample reports and source attribution can be checked offline. Real provider access requires credentials supplied locally and an explicit Live action. A complete manual checkpoint replay needs the original private checkpoint, which is not part of the public samples.

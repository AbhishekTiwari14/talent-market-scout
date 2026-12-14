# Talent Market Scout

**Hosted app:** [talent-market-scoutai.streamlit.app](https://talent-market-scoutai.streamlit.app/)

Scout turns a hiring request into a source-backed market brief. It searches a bounded page of job ads, checks evidence by posting, and exports validated JSON and Markdown. The [Bangalore brief](samples/clear/brief.md) found 46 matching ads and no verified pay disclosures. The [Manchester brief](samples/ambiguous/brief.md) reports four comparable annual pay observations, a £78,750 median, and no recommended starting band. See the [sample guide](samples/README.md) and the [one-page architecture write-up and full graph](docs/architecture.md#compiled-graph).

## Public app: Live research and Demo

The hosted app offers **Live** research when its server-side policy and shared allowance are available. Live searches use Gemini and The Adzuna API, with a bounded sample of at most one page and 50 postings per run. An explicit submission is required before any provider call. Requests should contain job requirements only, without personal or confidential information.

**Demo** runs the same graph with fictional ads and employers, makes no provider requests, and remains available when hosted Live is disabled, expired, incomplete or out of allowance. Its three examples include same-thread clarification. Other free-text requests in Demo are explained and are not researched. The Bangalore and Manchester historical links are real completed reports, clearly separate from the synthetic interactive examples.

The Community Cloud entrypoint is `src/streamlit_app.py`. An empty Secrets configuration runs Demo. To enable hosted Live, an operator must configure all values below in Streamlit Cloud's **App settings → Secrets**. These are placeholders only; replace the credential strings in the Cloud dashboard and never commit them:

```toml
SCOUT_PUBLIC_LIVE = true
SCOUT_PUBLIC_LIVE_UNTIL = "2027-01-01T00:00:00Z"
SCOUT_PUBLIC_ADZUNA_BUDGET = 6
SCOUT_PUBLIC_GEMINI_BUDGET = 60
ADZUNA_APP_ID = "replace-with-server-side-value"
ADZUNA_APP_KEY = "replace-with-server-side-value"
GOOGLE_API_KEY = "replace-with-server-side-value"
SCOUT_MODEL = "gemini-3.1-flash-lite"
SCOUT_ANALYSIS_MODEL = "gemini-3.1-flash-lite"
```

The deadline must be a future UTC ISO timestamp. Budgets are cumulative deployment allowances, not daily limits: at most six Adzuna attempts and 60 Gemini attempts. Each run allows one Adzuna attempt and ten Gemini attempts across intake, clarification, selection, extraction, repairs and writing. Gemini starts are paced to at most 12 per rolling minute. The server permits one active Live execution, applies a 60-second per-session cooldown to new runs and a short shared throttle. Clarification resumes do not incur the new-run cooldown.

Attempts are recorded atomically in a shared SQLite ledger outside visitor checkpoints. Its counters contain only provider totals and opaque IDs. The ledger is held on the hosting filesystem; it can protect the running deployment and survive a restart while that ledger file remains. Streamlit Cloud storage is ephemeral, however, and filesystem replacement or independent replicas can reset or split the counters. This is not a durable quota guarantee. Visitor checkpoints are isolated in temporary directories and are discarded when a session/process ends; they are never shared between visitors.

To disable hosted Live immediately, set `SCOUT_PUBLIC_LIVE = false` in Cloud Secrets (or remove the enablement) and save. Missing, invalid or expired configuration falls back to Demo. Cloud controls the server binding; the app does not require server address overrides.

## Run the public app locally

This launches the same credential-free public interface. Without explicit server-side Live configuration, it runs Demo only and does not load `.env` credentials:

1. Install [uv](https://docs.astral.sh/uv/) and Python 3.12.
2. Clone the repository and enter its folder:

   ```powershell
   git clone https://github.com/AbhishekTiwari14/talent-market-scout.git
   cd talent-market-scout
   uv python install 3.12
   uv sync --locked
   uv run streamlit run src/streamlit_app.py
   ```

3. Choose one of the three examples. **Engineer · Texas** asks for the engineering discipline and geographic scope; answer **Software engineering, Austin** to resume the same thread. The other examples cover Data Analyst in Bangalore and a sparse senior backend market in Bengaluru. Each journey includes evidence, charts and JSON/Markdown downloads.

## Run the normal local application

The normal local entrypoint preserves both Synthetic demo and Live providers:

```powershell
uv sync --locked
uv run streamlit run src/scout/app.py --server.address=127.0.0.1
```

It starts in Synthetic demo. Select Live only when you intend to make provider requests and have configured local credentials as described below. The loopback binding keeps this credential-enabled launch available only on the local machine. The CLI also retains its explicit `--live` option.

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

The normal local app starts in Synthetic demo. Select **Live** before sending a request. Its default limits are 3 Adzuna HTTP attempts, one page per logical search, up to 3 pages total, no retries, 24 extraction calls, and 2 narrative calls. Gemini intake and search-tool selection have separate calls. The default CLI allows one page per search across up to 3 query rounds, 12 pages total, 16 HTTP attempts, up to 2 retries per page, 24 extraction calls and 2 narrative calls. Those limits are independent; choose smaller budgets for a deliberately bounded run. The reproducible live CLI example below uses 3 HTTP attempts, 9 extraction calls and 2 narrative calls.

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

The CLI, local app and public app use the same compiled LangGraph workflow. Its two main decisions are whether intake needs clarification and whether verified relevance evidence is sufficient to continue or broaden a search. The [full compiled graph](docs/architecture.md#compiled-graph) was rendered from the executable graph without contacting providers.

The model proposes intake fields and search-tool arguments. Python verifies that they preserve the validated plan, geographic scope, dates and budgets before a provider call. Job ads are untrusted input. Extraction workers return evidence spans; deterministic checks validate those spans and posting IDs before Python computes counts, salary statistics and confidence. The writer may choose among verified fact IDs, but cannot supply figures. Export validation runs before JSON and Markdown are saved.

Typed graph state owns the request, fixed UTC reference time, clarification history, search plan, budgets, query/page history, postings, analysis results and brief. LangGraph checkpoints it in SQLite. The CLI uses `runs/intake.sqlite` by default; local Streamlit sessions get separate checkpoints under `runs/ui/`, while public sessions use isolated temporary storage. Resume checks the pending question ID against the same thread while holding a SQLite lock. Local checkpoints can include requests and source snippets and should remain private.

## Evidence, limits and confidence

Scout deduplicates by posting ID, cites source-backed evidence and counts each posting once per finding. Provider estimates are query-level estimates, not observed ads. A capped sample can contain multiple ads for one vacancy, syndicated listings or reposts; posting counts do not establish distinct jobs or employers. Data attribution belongs to [The Adzuna API](https://www.adzuna.co.uk/).

High confidence requires at least 30 supporting ads, 80% usable evidence coverage and no material conflict. Medium requires at least 10 ads and 50% coverage. Otherwise confidence is Low. Metric-specific limits apply: partial analysis, truncated skill evidence and inferred currency cap confidence at Medium; material source or compensation conflicts cap it at Low. The market outlook is an ad-based demand proxy. Thin or incomplete samples use a Low-confidence Competitive outlook with limited evidence; the data do not measure candidate supply or hiring duration.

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

<div align="center">

<img src="src/scout/ui/compass.svg" alt="Talent Market Scout compass logo" width="64" height="64">

# Talent Market Scout

**Evidence-backed hiring market intelligence built on LangGraph, LangChain, Gemini, and Adzuna.**

Turns a natural-language hiring request into a bounded, source-attributed market brief—pausing for clarification when scope is ambiguous, validating every posting quote against retrieved ads, and exporting deterministic JSON and Markdown reports.

[![Offline CI](https://github.com/AbhishekTiwari14/talent-market-scout/actions/workflows/ci.yml/badge.svg)](https://github.com/AbhishekTiwari14/talent-market-scout/actions/workflows/ci.yml) ![Python 3.12](https://img.shields.io/badge/Python-3.12-6844DE?style=flat&logo=python&logoColor=white) ![LangGraph](https://img.shields.io/badge/LangGraph-StateGraph-7049E8?style=flat) ![Streamlit](https://img.shields.io/badge/Streamlit-1.68-7555DE?style=flat&logo=streamlit&logoColor=white)

[Live App](https://talent-market-scoutai.streamlit.app/) · [Technical Walkthrough](https://youtu.be/RM-kibLwdnY) · [Live Product Demo](https://youtu.be/T6qAyF7pNxU) · [Architecture Write-Up](docs/architecture.md) · [Historical Samples](samples/README.md)

</div>

---

## Application Preview

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/assets/app-preview.png" alt="Talent Market Scout completed market brief in Synthetic Demo mode for Data Analyst, Bangalore">
      <br>
      <sub><strong>Synthetic Demo — Completed Market Brief</strong> (fictional postings and employers; zero live API calls). Shows KPI coverage cards, market snapshot, hiring recommendations, and JSON/Markdown downloads.</sub>
    </td>
    <td width="50%" valign="top">
      <img src="docs/assets/research-progress.png" alt="Talent Market Scout conversational execution-driven research progress card in Synthetic Demo mode">
      <br>
      <sub><strong>Synthetic Demo — Conversational Research Progress</strong> (fictional postings; execution-driven LangGraph progress stream). Updates synchronously from live graph task events with batch counts, elapsed time, and activity log.</sub>
    </td>
  </tr>
</table>

---

## Technical Walkthrough & Live Product Demonstration

<table>
  <tr>
    <td width="50%" valign="top">
      <a href="https://youtu.be/RM-kibLwdnY">
        <img src="docs/assets/thumb-walkthrough.jpg" alt="Talent Market Scout Technical Walkthrough video thumbnail">
      </a>
      <br>
      <strong><a href="https://youtu.be/RM-kibLwdnY">Technical Walkthrough</a></strong>
      <br>
      <sub>Code and architecture walkthrough covering the LangGraph <code>StateGraph</code>, <code>interrupt()</code> / <code>Command(resume=...)</code>, SQLite checkpointing, span verification, deterministic metrics, and failure recovery.</sub>
    </td>
    <td width="50%" valign="top">
      <a href="https://youtu.be/T6qAyF7pNxU">
        <img src="docs/assets/thumb-demo.jpg" alt="Talent Market Scout Live Product Demonstration video thumbnail">
      </a>
      <br>
      <strong><a href="https://youtu.be/T6qAyF7pNxU">Live Product Demonstration</a></strong>
      <br>
      <sub>End-to-end demonstration on the deployed Streamlit Cloud application running a live Manchester hiring request through clarification pause, same-thread resume, evidence inspection, and export.</sub>
    </td>
  </tr>
</table>

---

## Problem & Solution

Recruiters and hiring managers often start with under-specified requests (*"Engineer, Manchester"*) and receive generic LLM summaries that invent salary bands, conflate query totals with verified ads, or hide missing disclosures.

**Talent Market Scout** separates model reasoning from factual accounting:

- **Gemini proposes, Python enforces:** Gemini extracts structured intent, selects bounded search arguments via LangChain tool binding, extracts quoted posting evidence, and ranks pre-verified insight keys for narrative emphasis. Python validates schemas, enforces geographic scope and API budgets, checks every quote against source text, computes all statistics with `Decimal`, and verifies every exported figure against `evidence_index`.
- **Honest when data is thin:** Small samples, inconsistent pay periods, predicted salaries, and extraction failures are explicitly surfaced and cap confidence instead of being smoothed over.

---

## Key Capabilities

| Capability | Implementation |
| --- | --- |
| **Clarification-aware intake** | Detects missing discipline, ambiguous geography, or conflicting constraints and pauses via LangGraph `interrupt()`. |
| **Same-thread SQLite resume** | Persists thread checkpoints in SQLite and resumes under a file-level `resume_lock` verifying the pending `question_id`. |
| **Bounded model-driven search** | Binds the `search_adzuna` LangChain `@tool`, validates arguments before HTTP dispatch, and limits broadening to at most 2 retries. |
| **Parallel evidence extraction** | Fans out batches (`<=20` ads, `<=24,000` UTF-8 bytes) with LangGraph `Send`, validating quoted spans and posting IDs. |
| **Deterministic market math** | Separates pay disclosure, strict annual comparability, and contextual currency inference; withholds bands below 5 observations. |
| **Validated dual exports** | Generates canonical `brief.json` and `brief.md` from a single Pydantic `MarketBrief` verified by `verify_brief()`. |
| **Live research UX** | Streams real LangGraph `tasks` events into an accessible conversational status card (`role="status"`, `aria-live="polite"`). |
| **Dual hosting modes** | Supports password-free bounded **Live** mode (via server-side Secrets + `PublicLiveLedger`) and zero-credential **Demo** mode. |

---

## How Scout Works

1. **Intake & scope reconciliation:** `intake` calls Gemini with structured output (`Intent`), reconciles work arrangement and affirmative geographic scope (`resolve_geography`), and checks whether role, country, and location/country-wide scope are resolved.
2. **Conditional clarification pause:** If unresolved (up to 2 rounds), `prepare_questions` generates a `question_id`, `await_answer` calls `interrupt()`, and the thread suspends in SQLite until resumed with `Command(resume=...)`.
3. **Plan & bounded tool selection:** `prepare_plan` constructs a `SearchPlan`. `choose_tool` binds the `search_adzuna` `@tool` and `checked_call()` verifies country, title, scope, `max_days_old`, and non-repetition before `fetch_page` sends an Adzuna request.
4. **Deduplication & parallel extraction:** `deduplicate` assigns `adzuna:<country>:<id>` keys and isolates new postings. `prepare_analysis` partitions new IDs into size- and byte-bounded batches dispatched via `Send("analyse_batch", ...)`.
5. **Relevance check & bounded broadening:** `validate_analysis` verifies quotes and relevance; `evaluate_relevance` stops on target reached, analysis failure, budget exhaustion, or scope exhaustion—otherwise paginates (`next_page`) or broadens (`broaden`, at most 2 expansion rounds).
6. **Metrics, narration & verified export:** `compute_metrics` calculates all ratios, percentiles, and confidence caps deterministically. `generate_brief` calls `writer.choose()` to select verified fact keys (falling back deterministically if unavailable), and `validate_brief` runs `verify_brief()` before export.

---

## System Architecture

The diagram below depicts the compiled `StateGraph` across [`src/scout/graph.py`](src/scout/graph.py), [`src/scout/search.py`](src/scout/search.py), and [`src/scout/analysis.py`](src/scout/analysis.py). See [`docs/architecture.md#compiled-graph`](docs/architecture.md#compiled-graph) for the raw graph generated directly via `draw_mermaid()`.

```mermaid
flowchart TD
    START(["START"]) --> intake["intake<br/>(Gemini Intent + scope checks)"]
    intake -->|unresolved, rounds &lt; 2| prep_q["prepare_questions"]
    intake -->|unresolved, rounds &ge; 2| unresolved(["unresolved"])
    intake -->|ready| prep_plan["prepare_plan<br/>(SearchPlan + budgets)"]

    prep_q --> await_ans["await_answer<br/>interrupt() → SQLite checkpoint"]
    await_ans -->|"Command(resume=...)"| merge_ans["merge_answer"]
    merge_ans --> intake

    prep_plan --> prep_search["prepare_search"]
    prep_search --> choose_tool["choose_tool<br/>(LangChain @tool + checked_call)"]
    choose_tool --> fetch_page["fetch_page<br/>(Adzuna HTTP GET)"]
    fetch_page -->|success| dedup["deduplicate<br/>(new posting IDs)"]
    fetch_page -->|provider / budget stop| summarize

    dedup --> prep_ana["prepare_analysis<br/>(&le;20 ads, &le;24 KB batches)"]
    prep_ana -->|"LangGraph Send()"| batch["analyse_batch<br/>(parallel Gemini extraction)"]
    batch --> val_ana["validate_analysis<br/>(quote &amp; ID verification)"]
    val_ana --> eval_rel["evaluate_relevance"]

    eval_rel -->|more pages in budget| next_page["next_page"] --> fetch_page
    eval_rel -->|broaden &le; 2 retries| broaden["broaden"] --> choose_tool
    eval_rel -->|target met / exhausted / failed| summarize["summarize_search"]

    summarize --> metrics["compute_metrics<br/>(Decimal pay &amp; confidence)"]
    metrics --> gen_brief["generate_brief<br/>(fact-key writer / fallback)"]
    gen_brief --> val_brief["validate_brief<br/>(verify_brief Pydantic check)"]
    val_brief --> END(["END · JSON &amp; Markdown"])

    classDef stage fill:#f2f0ff,stroke:#7049e8,color:#202035
    classDef gate fill:#ebe6ff,stroke:#6844de,color:#202035
    classDef term fill:#bfb6fc,stroke:#4c28c2,color:#202035
    class intake,prep_q,merge_ans,prep_plan,prep_search,choose_tool,fetch_page,dedup,prep_ana,batch,val_ana,next_page,broaden,summarize,metrics,gen_brief,val_brief stage
    class await_ans,eval_rel gate
    class START,END,unresolved term
```

---

## Core Engineering Decisions

- **Typed `StateGraph` with replay-safe interrupts:** `IntakeState` (`src/scout/graph.py`) holds the request, fixed UTC `as_of`, clarification history, `SearchPlan`, query/page history, normalized `postings`, `analysis_rows`, `metrics`, and validated `brief`. `prepare_questions` persists the `question_id` before `await_answer` calls `interrupt()`, and `IntakeRunner.resume()` validates the pending ID under a SQLite `resume_lock` before invoking `Command(resume=...)` so replaying `await_answer` never duplicates model calls.
- **Model selection isolated from execution limits:** `choose_tool` binds the `search_adzuna` LangChain `@tool`, while Python (`checked_call` and `SearchLimits`) enforces country, title allowlist, geographic scope, `max_days_old`, deduplicated query signatures, and `http_budget` / `page_budget` / `retries` before Adzuna is contacted. Broadening is capped at two expansion rounds (title variants and a 60-day window when unconstrained; max 3 rounds total).
- **Untrusted postings & bounded parallel `Send`:** `prepare_analysis` partitions only newly seen IDs into batches (`<=20` rows and `<=24,000` UTF-8 bytes) via LangGraph `Send("analyse_batch", ...)`. Every extracted role, geography, skill, and salary span is verified against the stored title, location, or description snippet; invalid rows receive one targeted repair call (`analyse_batch`) while partial valid fields remain usable (`status="partial"`). Provider 503s get at most one bounded transport retry (`_RetryTransport`); 401/403/429 stop queued batches immediately.
- **Strict vs. contextual pay & confidence caps:** `src/scout/compensation.py` separates *pay disclosure* from *strict comparable annual pay* (explicit currency and period, range midpoint, `month × 12`, `week × 52`, explicit full-time hourly) and *contextual pay* (limited explicit US dollar inference, capped at `Medium` confidence). Predicted salaries, open-ended ranges, conflicting figures, and mixed currencies are excluded. A starting band requires `>= 5` strict observations. Confidence (`src/scout/metrics.py`) requires `>= 30` supporting ads and `>= 80%` usable coverage for `High`, `>= 10` and `>= 50%` for `Medium`, and `Low` otherwise, with metric-specific caps for truncated snippets, partial analysis, conflicts, and thin pay samples.
- **Fact-ID writer & verified dual exports:** `src/scout/writer.py` constrains Gemini (`NarrativePlan`) to selecting 1–2 emphasis keys and up to 3 skill keys from the verified catalogue; all numeric values come from `MarketMetrics` in Python, with deterministic fallback (`OFFLINE_WRITER` / `default_plan`) on writer unavailability or budget exhaustion. `verify_brief()` validates every insight, count invariant, and `evidence_index` key before `brief_export.py` writes atomic `brief.json` and `brief.md`.
- **Execution-driven UI without parallel orchestration:** `IntakeRunner._run_graph()` uses `stream(..., stream_mode="tasks")` when a UI `ProgressObserver` is supplied and `invoke()` when `on_progress=None` (CLI). `AnalysisSession` drives `st.empty()` slots synchronously on the Streamlit thread after admission, catching observer failures so UI errors never trigger retries.
- **Hosted Live vs. Demo isolation:** In public mode (`src/streamlit_app.py`), `.env` is ignored; `PublicLiveLedger` (`src/scout/public_live.py`) atomically enforces cumulative budgets, per-run caps (`1` Adzuna, `10` Gemini), 12 RPM Gemini pacing, 1 active execution lease, 60-second per-session cooldown, and session-owned resume verification, while each visitor's graph checkpoint lives in an isolated `TemporaryDirectory`.

---

## Real-World Sample Results

The repository includes two published sample runs retrieved from [The Adzuna API](https://www.adzuna.co.uk/) (plus an additional historical Austin example under [`examples/austin/`](examples/austin/brief.md)). Both published samples cover a **capped first page of 50 fetched ads** (49 unique after deduplication) over a **30-day window**.

| Market & Route | Provider Query Estimate | Observed Sample | Pay Disclosures & Comparable Pay | Files |
| --- | --- | --- | --- | --- |
| **Data Analyst, Bangalore** (Clear — no clarification) | 211 matches | 49 unique analysed → **46 matching**, 41 known employers, 15 in past 7 days | **0/46** disclosed pay; **0** comparable annual observations; no band recommended | [Brief](samples/clear/brief.md) · [JSON](samples/clear/brief.json) · [Questions](samples/clear/questions.json) |
| **Engineer, Manchester** (Clarified → *Software Engineer*, GBP) | 186 matches | 49 unique analysed → **45 matching**, 24 known employers, 8 in past 7 days | **12/45** disclosed pay; **4** strict annual GBP observations (**P25 £73,125 · Median £78,750 · P75 £93,750**); band withheld (`<5`) | [Brief](samples/ambiguous/brief.md) · [JSON](samples/ambiguous/brief.json) · [Questions](samples/ambiguous/questions.json) |

- **Estimated demand vs. observed ads:** Provider match counts (`211` in Bangalore, `186` in Manchester) are query-level estimates returned by Adzuna, not verified postings. Scout computes every metric strictly from the `49` deduplicated postings it inspected.
- **Disclosure vs. comparability:** In Manchester, 12 matching ads disclosed pay, but 8 lacked a verified pay period (including 4 one-sided ranges), leaving 4 strict annual GBP figures—enough for descriptive quartiles (`Low` confidence), but below the 5-observation minimum required for a recommended starting band.
- **Sample provenance & caveats:** See [`samples/README.md`](samples/README.md) and [`docs/architecture.md`](docs/architecture.md) for the Manchester manual checkpoint recovery note (following initial HTTP 504 extraction timeouts) and advertiser-concentration caveat (all 5 ads supporting `"Java Software Engineer"` normalized to one advertiser, with two clipped 500-character snippets repeated across different IDs).

---

## Quick Start Without API Credentials

Launch the interactive **Demo** locally with zero API keys (runs the compiled graph against fixed synthetic fixtures; `.env` is not loaded):

1. Install [uv](https://docs.astral.sh/uv/) and Python 3.12.
2. Clone and run the public entrypoint:

```powershell
git clone https://github.com/AbhishekTiwari14/talent-market-scout.git
cd talent-market-scout
uv python install 3.12
uv sync --locked
uv run streamlit run src/streamlit_app.py
```

3. Try the three fixed synthetic journeys (`Data Analyst, Bangalore`, `Engineer · Texas` → clarify to `Software engineering, Austin`, and `Senior Backend Engineer, Bengaluru, India, hybrid`). Unlisted free-text prompts in Demo are explained without triggering live research.

---

## Local Live Research Configuration

Local Live mode calls Gemini and The Adzuna API only on explicit user action (`--live` in the CLI or selecting **Live** in `src/scout/app.py`).

### 1. Configure local `.env`

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

| Variable | Required for Live | Default / Example | Purpose |
| --- | --- | --- | --- |
| `ADZUNA_APP_ID` | Yes | — | Adzuna developer application ID |
| `ADZUNA_APP_KEY` | Yes | — | Adzuna developer application key |
| `GOOGLE_API_KEY` | Yes | — | Google AI Studio API key for Gemini |
| `SCOUT_MODEL` | No | `gemini-3.1-flash-lite` | Primary model for intake, tool selection, extraction, and writer |
| `SCOUT_ANALYSIS_MODEL` | No | *(unset)* | Optional extraction-only model override (e.g., `gemini-3.8-flash`, paced at 5 RPM) |
| `SCOUT_CHECKPOINT` | No | `runs/intake.sqlite` | SQLite checkpoint path for CLI runs |

### 2. Local Streamlit app (Demo + Live)

```powershell
uv run streamlit run src/scout/app.py --server.address=127.0.0.1
```

Starts in Synthetic demo; switch to **Live** to use local `.env` credentials with configurable budgets (`http_budget` `1..3`, `pages_per_round` `1..3`, `retries` `0..2`, `analysis_budget` `1..24`, `writer_budget` `0..2`).

### 3. CLI commands

```powershell
# Offline configuration & CLI checks (zero provider calls)
uv run scout --help
uv run scout config-check

# Bounded live search & brief export
uv run scout run "Engineer, Texas" --live --http-budget 3 --analysis-budget 9 --writer-budget 2

# Resume a paused clarification using the printed thread ID and question ID
uv run scout resume "<thread-id>" --question-id "<question-id>" --answer "Software engineering, Austin" --live
```

For Streamlit Community Cloud **Secrets**, hosted quota settings, and emergency shutoff instructions, see [`docs/hosting.md`](docs/hosting.md).

---

## Repository Structure

```text
talent-market-scout/
├── .github/workflows/ci.yml        # Offline CI workflow (Ruff, mypy, pytest, sample validator, CLI)
├── .streamlit/config.toml          # Light purple theme and safe client defaults
├── docs/
│   ├── architecture.md             # One-page architecture write-up & compiled Mermaid graph
│   ├── hosting.md                  # Streamlit Cloud Secrets & PublicLiveLedger guide
│   └── assets/                     # Optimized synthetic screenshots & video thumbnails
├── examples/austin/                # Additional historical Austin sample brief & questions
├── samples/
│   ├── README.md                   # Guide to selected samples, caveats & validation
│   ├── clear/                      # Data Analyst, Bangalore (brief.md, brief.json, questions.json)
│   └── ambiguous/                  # Engineer → Software Engineer, Manchester
├── src/
│   ├── streamlit_app.py            # Public Community Cloud entrypoint (Demo + bounded hosted Live)
│   └── scout/
│       ├── app.py, app_progress.py # Streamlit conversation UI & live research progress state
│       ├── app_results.py, app_session.py
│       ├── public_live.py          # Hosted Live config validation & SQLite PublicLiveLedger
│       ├── graph.py, search.py, analysis.py
│       ├── intake.py, adzuna.py, postings.py, evidence.py
│       ├── compensation.py, metrics.py, brief.py, brief_export.py
│       ├── gemini.py, gemini_rate.py, gemini_retry.py, analysis_model.py, writer.py
│       ├── runner.py, cli.py, analysis_cli.py, probe.py, settings.py, demo.py, sample_validator.py
│       └── ui/                     # Local CSS and SVG assets (compass, orbit, waves)
├── tests/                          # 424 offline unit, graph, deploy, sample & AppTest tests
├── .env.example                    # Local credential & model template
├── pyproject.toml                  # Python 3.12 dependencies, Ruff, mypy & pytest config
└── uv.lock                         # Locked dependency graph
```

---

## Testing & Reliability

All checks run completely offline (`forbid_network` fixture blocks outbound sockets in `tests/conftest.py`):

```powershell
uv sync --locked
uv run ruff check .
uv run ruff format --check .
uv run mypy src
uv run pytest -q
uv run --offline python -m scout.sample_validator --clear-profile historical --ambiguous-profile manchester
uv run scout analyse --synthetic 201 --output runs/analysis-smoke.sqlite
uv run scout evidence "<thread-id>" --db runs/analysis-smoke.sqlite --id synthetic:0200
```

- **Test suite:** **424 offline tests** passing under `pytest`, covering graph routing, interrupt/resume locks, search broadening caps, out-of-order `Send` batching, compensation math, confidence caps, brief verification, `PublicLiveLedger` concurrency, and Streamlit `AppTest` UI flows.
- **Static checks & CI:** `ruff check`, `ruff format --check`, `mypy --strict` across all 31 source files, and GitHub Actions [`offline-ci`](https://github.com/AbhishekTiwari14/talent-market-scout/actions/workflows/ci.yml) pass on every push.
- **201-posting synthetic smoke:** `scout analyse --synthetic 201` validated all 201 postings across 11 batches with `0` Gemini and `0` Adzuna HTTP attempts.

---

## Known Limitations

- **Demand proxy only:** Job postings reflect observed employer advertising within a capped sample; candidate supply, applicant volume, and actual time-to-hire are unmeasured.
- **Sample caps & syndication:** A single page (`<=50` ads) cannot represent an entire market. Repeated advertiser names and clipped 500-character Adzuna snippets may reflect syndication or reposts rather than distinct vacancies.
- **Partial snippets & unmentioned skills:** Adzuna description snippets often truncate requirements; an unmentioned skill is recorded as `unknown`, not absent.
- **Strict pay exclusions & small-sample bands:** Predicted salaries (`salary_is_predicted`), open-ended bounds, unknown pay periods, conflicting values, and unconvertible currencies are excluded from strict comparability. No starting band is recommended when fewer than 5 strict comparable observations exist, and no FX conversion is performed.
- **Provider resilience limits:** Extraction allows one targeted schema repair per batch and one bounded transport-level 503 retry (`_RetryTransport`); 401/403/429 failures stop queued work without automatic model failover or automatic checkpoint replay.
- **Hosted quota durability:** As detailed in [`docs/hosting.md`](docs/hosting.md), the hosted `PublicLiveLedger` uses ephemeral container storage rather than a shared external database; restarts or horizontal replicas can reset or split counters.

Read the full [`docs/architecture.md`](docs/architecture.md) for a one-page walkthrough of these constraints and evidence traces.

---

## Future Improvements

- **Syndication & advertiser concentration guards:** Weight or cluster near-duplicate clipped descriptions from a single advertiser before ranking recommended job titles.
- **Durable external quota store:** Back `PublicLiveLedger` with a persistent shared store (e.g., managed Redis/Postgres) if scaling hosted Live across multiple replicas.
- **Explicit multi-market comparison:** Compare two target cities or seniority tiers side-by-side using the same evidence-indexed `MarketMetrics` contract.

---

## Author

**Abhishek Tiwari** — [GitHub](https://github.com/AbhishekTiwari14) · [YouTube](https://www.youtube.com/@Abhishek_Tiwari_Dev)

[Deployed App](https://talent-market-scoutai.streamlit.app/) · [Technical Walkthrough](https://youtu.be/RM-kibLwdnY) · [Live Product Demo](https://youtu.be/T6qAyF7pNxU)

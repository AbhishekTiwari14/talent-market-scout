# Hosted Deployment & Public Live Mode

The Streamlit Community Cloud entrypoint is `src/streamlit_app.py`. With empty Secrets, the hosted app runs **Demo** only (synthetic journeys with fictional ads and no provider calls).

## Streamlit Cloud Secrets

To enable password-free hosted **Live** mode, configure all variables below in Streamlit Community Cloud **App settings → Secrets**. Replace the three credential placeholders in the Cloud dashboard only and never commit real credentials:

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

| Variable | Allowed / Recommended | Purpose |
| --- | --- | --- |
| `SCOUT_PUBLIC_LIVE` | `true` / `false` | Master switch. Missing or `false` disables hosted Live and falls back to Demo. |
| `SCOUT_PUBLIC_LIVE_UNTIL` | Future UTC ISO-8601 timestamp (`Z` or `+00:00`) | Hard expiry deadline checked at startup and before every provider dispatch. |
| `SCOUT_PUBLIC_ADZUNA_BUDGET` | `1..6` (recommended `6`) | Cumulative Adzuna request allowance for the running deployment. |
| `SCOUT_PUBLIC_GEMINI_BUDGET` | `1..60` (recommended `60`) | Cumulative Gemini request allowance for the running deployment. |
| `ADZUNA_APP_ID`, `ADZUNA_APP_KEY`, `GOOGLE_API_KEY` | Non-empty server-side secrets | Provider credentials, never loaded from `.env` in public mode. |
| `SCOUT_MODEL`, `SCOUT_ANALYSIS_MODEL` | `"gemini-3.1-flash-lite"` | Optional primary and extraction-only model identifiers. |

## Quotas, Concurrency & Storage Caveats

- **Per-run limits (`PUBLIC_POLICY`):** Each hosted Live run is capped at 1 Adzuna HTTP attempt (1 page, up to 50 postings), 10 Gemini requests across intake, clarification, tool selection, extraction, repairs, and writing, `analysis_concurrency = 1`, and 0 Adzuna transport retries.
- **Admission & pacing:** `PublicLiveLedger` (`src/scout/public_live.py`) uses SQLite `BEGIN IMMEDIATE` transactions to enforce 1 active execution lease at a time, a 60-second per-session cooldown on new runs (clarification resumes are exempt and verified against the original `public_session_id`), a 2-second shared throttle between new runs, and a rolling 12 requests/minute Gemini pacing window.
- **Ephemeral storage caveat:** The shared usage ledger resides on the container filesystem (`$TMPDIR/talent-market-scout/public-budget.sqlite3`), while visitor checkpoints live in isolated per-session `TemporaryDirectory` folders. Streamlit Cloud storage is ephemeral; container restarts, filesystem replacement, or multiple replicas can reset or split ledger counters, so this is not a durable quota guarantee.
- **Emergency disable:** Set `SCOUT_PUBLIC_LIVE = false` (or remove Secrets) in Streamlit Cloud and save; missing, malformed, or expired configuration falls back immediately to Demo.

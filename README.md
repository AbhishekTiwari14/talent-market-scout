# Talent Market Scout

A local job market research tool with an opt-in Gemini and Adzuna feasibility probe.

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

## Live feasibility probes

```powershell
uv run scout probe --live --market bangalore
uv run scout probe --live --market austin
```

Each probe checks whether `SCOUT_MODEL` emits a valid search tool call before contacting
Adzuna. It requests one page of up to 20 postings and uses up to two posting snippets for
Gemini schema checks. Request reservations persist under `runs/p1-adzuna-budget/`;
the three-slot limit includes failed requests. The remaining slot is for diagnostics.

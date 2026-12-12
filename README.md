# Talent Market Scout

A small Python foundation for a local-first job market research tool. Phase 0 establishes reproducible development tooling and offline checks; it makes no provider API calls.

## Requirements

- Windows with PowerShell, Python 3.12, Git, and [uv](https://docs.astral.sh/uv/)

## Set up

```powershell
uv sync --locked
uv run scout --help
```

Copy `.env.example` to `.env` and fill in credentials locally when integrations are implemented. `.env` is ignored by Git. Never paste credentials into source, issues, or logs.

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

Tests and CI use local fixtures only. Provider integrations and application features belong to later phases.

"""Typed runtime settings with explicit validation and safe representations."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv


class SettingsError(ValueError):
    """Raised when required runtime settings are missing or invalid."""


@dataclass(frozen=True, repr=False)
class Settings:
    adzuna_app_id: str = field(repr=False)
    adzuna_app_key: str = field(repr=False)
    google_api_key: str = field(repr=False)
    scout_model: str = "gemini-3.5-flash-lite"

    @classmethod
    def from_env(cls, environ: dict[str, str] | None = None) -> Settings:
        """Load settings without exposing secret values in errors or repr output."""
        if environ is None:
            load_dotenv(Path.cwd() / ".env", override=False)
        source = os.environ if environ is None else environ
        names = {
            "adzuna_app_id": "ADZUNA_APP_ID",
            "adzuna_app_key": "ADZUNA_APP_KEY",
            "google_api_key": "GOOGLE_API_KEY",
        }
        missing = [env_name for env_name in names.values() if not source.get(env_name, "").strip()]
        if missing:
            joined = ", ".join(missing)
            raise SettingsError(
                f"Missing required configuration: {joined}. Set these in your local .env."
            )
        return cls(
            adzuna_app_id=source["ADZUNA_APP_ID"].strip(),
            adzuna_app_key=source["ADZUNA_APP_KEY"].strip(),
            google_api_key=source["GOOGLE_API_KEY"].strip(),
            scout_model=source.get("SCOUT_MODEL", "gemini-3.5-flash-lite").strip()
            or "gemini-3.5-flash-lite",
        )

    def __repr__(self) -> str:
        return f"Settings(scout_model={self.scout_model!r}, credentials=<redacted>)"

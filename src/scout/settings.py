"""Typed runtime settings with explicit validation and safe representations."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import dotenv_values

DEFAULT_MODEL = "gemini-3.5-flash-lite"


def runtime_values() -> dict[str, str]:
    values = dotenv_values(Path.cwd() / ".env")
    return {**{name: value for name, value in values.items() if value is not None}, **os.environ}


def model_names(values: Mapping[str, str]) -> tuple[str, str | None]:
    primary = values.get("SCOUT_MODEL", "").strip() or DEFAULT_MODEL
    override = values.get("SCOUT_ANALYSIS_MODEL", "").strip() or None
    return primary, override


class SettingsError(ValueError):
    """Raised when required runtime settings are missing or invalid."""


@dataclass(frozen=True, repr=False)
class Settings:
    adzuna_app_id: str = field(repr=False)
    adzuna_app_key: str = field(repr=False)
    google_api_key: str = field(repr=False)
    scout_model: str = DEFAULT_MODEL
    scout_analysis_model: str | None = None

    @property
    def analysis_model(self) -> str:
        return self.scout_analysis_model or self.scout_model

    @classmethod
    def from_env(cls, environ: dict[str, str] | None = None) -> Settings:
        """Load settings without exposing secret values in errors or repr output."""
        source = runtime_values() if environ is None else environ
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
        primary, override = model_names(source)
        return cls(
            adzuna_app_id=source["ADZUNA_APP_ID"].strip(),
            adzuna_app_key=source["ADZUNA_APP_KEY"].strip(),
            google_api_key=source["GOOGLE_API_KEY"].strip(),
            scout_model=primary,
            scout_analysis_model=override,
        )

    def __repr__(self) -> str:
        return f"Settings(scout_model={self.scout_model!r}, credentials=<redacted>)"

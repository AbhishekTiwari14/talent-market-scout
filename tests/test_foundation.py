from __future__ import annotations

import pytest

from scout.cli import main
from scout.settings import Settings, SettingsError


def test_cli_help_runs_offline(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["--help"])
    assert exit_info.value.code == 0
    assert "config-check" in capsys.readouterr().out


def test_settings_report_missing_names_without_values() -> None:
    with pytest.raises(SettingsError) as error:
        Settings.from_env({"ADZUNA_APP_ID": "private-value"})
    message = str(error.value)
    assert "ADZUNA_APP_KEY" in message
    assert "GOOGLE_API_KEY" in message
    assert "private-value" not in message


def test_settings_mask_credentials_in_repr() -> None:
    values = {
        "ADZUNA_APP_ID": "secret-id",
        "ADZUNA_APP_KEY": "secret-key",
        "GOOGLE_API_KEY": "secret-google-key",
    }
    settings = Settings.from_env(values)
    representation = repr(settings)
    assert "<redacted>" in representation
    assert all(secret not in representation for secret in values.values())


def test_settings_load_local_env_without_overriding_process_values(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ADZUNA_APP_ID", "process-id")
    monkeypatch.delenv("ADZUNA_APP_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    (tmp_path / ".env").write_text(
        "ADZUNA_APP_ID=file-id\nADZUNA_APP_KEY=file-key\nGOOGLE_API_KEY=file-google\n",
        encoding="utf-8",
    )

    settings = Settings.from_env()

    assert settings.adzuna_app_id == "process-id"
    assert settings.adzuna_app_key == "file-key"
    assert settings.google_api_key == "file-google"


def test_offline_cli_startup_needs_no_credentials(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([]) == 0
    assert "ready" in capsys.readouterr().out

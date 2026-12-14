"""Explicit public Live configuration and atomic, ephemeral usage accounting."""

from __future__ import annotations

import os
import re
import sqlite3
import tempfile
from collections.abc import Callable, Iterator, Mapping
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal

from scout.settings import Settings

Provider = Literal["adzuna", "gemini"]
CONFIG_NAMES = (
    "SCOUT_PUBLIC_LIVE",
    "SCOUT_PUBLIC_LIVE_UNTIL",
    "SCOUT_PUBLIC_ADZUNA_BUDGET",
    "SCOUT_PUBLIC_GEMINI_BUDGET",
    "ADZUNA_APP_ID",
    "ADZUNA_APP_KEY",
    "GOOGLE_API_KEY",
    "SCOUT_MODEL",
    "SCOUT_ANALYSIS_MODEL",
)
PUBLIC_ADZUNA_LIMIT = 1
PUBLIC_GEMINI_LIMIT = 10
PUBLIC_GEMINI_RPM = 12
PUBLIC_SESSION_COOLDOWN = 60
PUBLIC_SHARED_THROTTLE = 2
PUBLIC_EXECUTION_LEASE = 15 * 60
DEFAULT_LEDGER_PATH = Path(tempfile.gettempdir()) / "talent-market-scout" / "public-budget.sqlite3"


@dataclass(frozen=True, repr=False)
class PublicLiveConfig:
    settings: Settings = field(repr=False)
    expires_at: datetime
    adzuna_budget: int
    gemini_budget: int

    def __repr__(self) -> str:
        return "PublicLiveConfig(credentials=<redacted>)"

    def active(self, *, now: datetime | None = None) -> bool:
        return self.expires_at > (now or datetime.now(UTC))


class PublicLiveDenied(RuntimeError):
    """A public run was stopped by host policy or shared usage limits."""

    MESSAGES = {
        "unavailable": "Live research is temporarily unavailable. You can still use Demo.",
        "budget": "The hosted Live usage allowance is exhausted. You can still use Demo.",
        "busy": "Another Live request is running. Please try again shortly.",
        "cooldown": "Please wait before starting another Live research run.",
        "throttle": "Live research is busy. Please try again shortly.",
        "ledger": "Live research is temporarily unavailable. You can still use Demo.",
    }

    def __init__(self, reason: str) -> None:
        self.reason = reason if reason in self.MESSAGES else "unavailable"
        super().__init__(self.MESSAGES[self.reason])

    @property
    def user_message(self) -> str:
        return self.MESSAGES[self.reason]


def _boolean(value: object) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        folded = value.strip().casefold()
        if folded in {"true", "false"}:
            return folded == "true"
    return None


def _positive_int(value: object, maximum: int) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        result = value
    elif isinstance(value, str) and re.fullmatch(r"[0-9]+", value.strip()):
        result = int(value.strip())
    else:
        return None
    return result if 1 <= result <= maximum else None


def _utc_deadline(value: object) -> datetime | None:
    if not isinstance(value, str):
        return None
    raw = value.strip()
    if not re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?(?:Z|\+00:00)", raw):
        return None
    try:
        result = datetime.fromisoformat(raw[:-1] + "+00:00" if raw.endswith("Z") else raw)
    except ValueError:
        return None
    return result if result.tzinfo is not None and result.utcoffset() == timedelta(0) else None


def public_live_config(
    secrets: Mapping[str, object] | None = None,
    environ: Mapping[str, object] | None = None,
    *,
    now: datetime | None = None,
) -> PublicLiveConfig | None:
    """Load root-level Secrets or process environment without consulting `.env`."""
    try:
        values = {name: secrets[name] for name in CONFIG_NAMES if secrets and name in secrets}
        process = os.environ if environ is None else environ
        values.update({name: process[name] for name in CONFIG_NAMES if name in process})
        enabled = _boolean(values.get("SCOUT_PUBLIC_LIVE"))
        if enabled is not True:
            return None
        deadline = _utc_deadline(values.get("SCOUT_PUBLIC_LIVE_UNTIL"))
        adzuna_budget = _positive_int(values.get("SCOUT_PUBLIC_ADZUNA_BUDGET"), 6)
        gemini_budget = _positive_int(values.get("SCOUT_PUBLIC_GEMINI_BUDGET"), 60)
        if (
            deadline is None
            or deadline <= (now or datetime.now(UTC))
            or adzuna_budget is None
            or gemini_budget is None
        ):
            return None
        credentials: dict[str, str] = {}
        for name in ("ADZUNA_APP_ID", "ADZUNA_APP_KEY", "GOOGLE_API_KEY"):
            value = values.get(name)
            if not isinstance(value, str):
                return None
            credentials[name] = value
        if len(credentials) != 3:
            return None
        if any(
            not value.strip() or len(value) > 4096 or "\n" in value or "\r" in value
            for value in credentials.values()
        ):
            return None
        model_values: dict[str, str] = {}
        for name in ("SCOUT_MODEL", "SCOUT_ANALYSIS_MODEL"):
            value = values.get(name)
            if value is not None:
                if not isinstance(value, str) or len(value) > 128:
                    return None
                if value and not re.fullmatch(r"[A-Za-z0-9._/-]+", value.strip()):
                    return None
                model_values[name] = value
        model_values.update(credentials)
        settings = Settings.from_env(model_values)
        return PublicLiveConfig(settings, deadline, adzuna_budget, gemini_budget)
    except (KeyError, TypeError, ValueError, OverflowError):
        return None


class PublicLiveLedger:
    """Shared SQLite usage ledger. Rows contain counters and opaque UUIDs only."""

    def __init__(
        self,
        path: Path = DEFAULT_LEDGER_PATH,
        *,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self.path = path
        self._now = now
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS provider_usage (
                    provider TEXT PRIMARY KEY,
                    used INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS run_usage (
                    run_id TEXT PRIMARY KEY,
                    session_id TEXT,
                    gemini_used INTEGER NOT NULL DEFAULT 0,
                    adzuna_used INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS session_starts (
                    session_id TEXT PRIMARY KEY,
                    last_started REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS public_state (
                    key TEXT PRIMARY KEY,
                    value REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS active_execution (
                    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
                    run_id TEXT NOT NULL,
                    expires REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS gemini_starts (
                    started REAL NOT NULL
                );
                """
            )
            columns = {row[1] for row in connection.execute("PRAGMA table_info(run_usage)")}
            if "session_id" not in columns:
                connection.execute("ALTER TABLE run_usage ADD COLUMN session_id TEXT")

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.path, timeout=10, isolation_level=None)
        try:
            connection.execute("PRAGMA busy_timeout=10000")
            connection.execute("PRAGMA journal_mode=WAL")
            yield connection
        finally:
            connection.close()

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        with self._connect() as connection:
            try:
                connection.execute("BEGIN IMMEDIATE")
                yield connection
                connection.commit()
            except BaseException:
                connection.rollback()
                raise

    def remaining(self, config: PublicLiveConfig) -> tuple[int, int]:
        try:
            with self._connect() as connection:
                usage = dict(connection.execute("SELECT provider, used FROM provider_usage"))
            return (
                max(0, config.adzuna_budget - usage.get("adzuna", 0)),
                max(0, config.gemini_budget - usage.get("gemini", 0)),
            )
        except sqlite3.Error:
            raise PublicLiveDenied("ledger") from None

    def usage(self) -> tuple[int, int]:
        """Return aggregate counters for sanitized operator/test reporting."""
        try:
            with self._connect() as connection:
                usage = dict(connection.execute("SELECT provider, used FROM provider_usage"))
            return usage.get("adzuna", 0), usage.get("gemini", 0)
        except sqlite3.Error:
            raise PublicLiveDenied("ledger") from None

    def acquire(self, session_id: str, run_id: str, *, new_run: bool) -> None:
        now = self._now().timestamp()
        try:
            with self._transaction() as connection:
                current = connection.execute(
                    "SELECT run_id, expires FROM active_execution WHERE singleton=1"
                ).fetchone()
                if current and current[1] > now:
                    raise PublicLiveDenied("busy")
                connection.execute("DELETE FROM active_execution WHERE singleton=1")
                if new_run:
                    session_start = connection.execute(
                        "SELECT last_started FROM session_starts WHERE session_id=?", (session_id,)
                    ).fetchone()
                    if session_start and now - session_start[0] < PUBLIC_SESSION_COOLDOWN:
                        raise PublicLiveDenied("cooldown")
                    global_start = connection.execute(
                        "SELECT value FROM public_state WHERE key='last_new_run'"
                    ).fetchone()
                    if global_start and now - global_start[0] < PUBLIC_SHARED_THROTTLE:
                        raise PublicLiveDenied("throttle")
                    connection.execute(
                        "INSERT INTO session_starts(session_id,last_started) VALUES(?,?) "
                        "ON CONFLICT(session_id) DO UPDATE SET last_started=excluded.last_started",
                        (session_id, now),
                    )
                    connection.execute(
                        "INSERT INTO public_state(key,value) VALUES('last_new_run',?) "
                        "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                        (now,),
                    )
                    connection.execute(
                        "INSERT INTO run_usage(run_id,session_id) VALUES(?,?)",
                        (run_id, session_id),
                    )
                else:
                    owner = connection.execute(
                        "SELECT session_id FROM run_usage WHERE run_id=?", (run_id,)
                    ).fetchone()
                    if owner is None or owner[0] != session_id:
                        raise PublicLiveDenied("unavailable")
                connection.execute(
                    "INSERT INTO active_execution(singleton,run_id,expires) VALUES(1,?,?)",
                    (run_id, now + PUBLIC_EXECUTION_LEASE),
                )
        except PublicLiveDenied:
            raise
        except sqlite3.Error:
            raise PublicLiveDenied("ledger") from None

    def release(self, run_id: str) -> None:
        try:
            with self._transaction() as connection:
                connection.execute(
                    "DELETE FROM active_execution WHERE singleton=1 AND run_id=?", (run_id,)
                )
        except sqlite3.Error:
            raise PublicLiveDenied("ledger") from None

    @contextmanager
    def execution(self, session_id: str, run_id: str, *, new_run: bool) -> Iterator[None]:
        self.acquire(session_id, run_id, new_run=new_run)
        try:
            yield
        finally:
            self.release(run_id)

    def reserve(
        self,
        provider: Provider,
        run_id: str,
        config: PublicLiveConfig,
    ) -> None:
        now = self._now().timestamp()
        run_limit = PUBLIC_ADZUNA_LIMIT if provider == "adzuna" else PUBLIC_GEMINI_LIMIT
        shared_limit = config.adzuna_budget if provider == "adzuna" else config.gemini_budget
        try:
            with self._transaction() as connection:
                active = connection.execute(
                    "SELECT run_id, expires FROM active_execution WHERE singleton=1"
                ).fetchone()
                if not active or active[0] != run_id or active[1] <= now:
                    raise PublicLiveDenied("unavailable")
                if provider == "gemini":
                    connection.execute("DELETE FROM gemini_starts WHERE started <= ?", (now - 60,))
                    count = connection.execute("SELECT COUNT(*) FROM gemini_starts").fetchone()[0]
                    if count >= PUBLIC_GEMINI_RPM:
                        raise PublicLiveDenied("throttle")
                connection.execute(
                    "INSERT INTO provider_usage(provider,used) VALUES(?,0) "
                    "ON CONFLICT(provider) DO NOTHING",
                    (provider,),
                )
                connection.execute(
                    "INSERT INTO run_usage(run_id) VALUES(?) ON CONFLICT(run_id) DO NOTHING",
                    (run_id,),
                )
                shared_used = connection.execute(
                    "SELECT used FROM provider_usage WHERE provider=?", (provider,)
                ).fetchone()[0]
                column = "adzuna_used" if provider == "adzuna" else "gemini_used"
                run_used = connection.execute(
                    f"SELECT {column} FROM run_usage WHERE run_id=?", (run_id,)
                ).fetchone()[0]
                if shared_used >= shared_limit or run_used >= run_limit:
                    raise PublicLiveDenied("budget")
                connection.execute(
                    "UPDATE provider_usage SET used=used+1 WHERE provider=?", (provider,)
                )
                connection.execute(
                    f"UPDATE run_usage SET {column}={column}+1 WHERE run_id=?", (run_id,)
                )
                if provider == "gemini":
                    connection.execute("INSERT INTO gemini_starts(started) VALUES(?)", (now,))
        except PublicLiveDenied:
            raise
        except sqlite3.Error:
            raise PublicLiveDenied("ledger") from None


class PublicRunMeter:
    """A run-scoped counter facade that never stores credentials or user prompts."""

    def __init__(
        self,
        ledger: PublicLiveLedger,
        session_id: str,
        run_id: str,
        config: PublicLiveConfig,
        load_config: Callable[[], PublicLiveConfig | None],
    ) -> None:
        self.ledger = ledger
        self.session_id = session_id
        self.run_id = run_id
        self._config = config
        self._load_config = load_config

    def start(self, *, new_run: bool) -> AbstractContextManager[None]:
        return self.ledger.execution(self.session_id, self.run_id, new_run=new_run)

    def _reserve(self, provider: Provider) -> None:
        config = self._load_config()
        if config is None or not config.active() or config.settings != self._config.settings:
            raise PublicLiveDenied("unavailable")
        self.ledger.reserve(provider, self.run_id, config)

    def reserve_gemini(self) -> None:
        self._reserve("gemini")

    def reserve_adzuna(self) -> None:
        self._reserve("adzuna")

    def analysis_dispatch(self) -> None:
        from scout.analysis import AnalysisModelError

        try:
            self.reserve_gemini()
        except PublicLiveDenied:
            raise AnalysisModelError("model_budget") from None

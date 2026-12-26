import os
import re
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

if os.name == "nt":
    import msvcrt
else:
    import fcntl

SCHEMA_VERSION = 1
BUSY_TIMEOUT_MS = 1000
_MAX_SQLITE_INT = (1 << 63) - 1

ALLOWED_MODES = frozenset({
    "cli_mock",
    "cli_live",
    "preview_mock",
    "preview_live",
    "experiment_mock",
    "experiment_live",
})
ALLOWED_VARIANTS = frozenset({"a", "b"})
ALLOWED_OPS = frozenset({
    "git_status",
    "git_log",
    "list_files",
    "read_text",
    "create_file",
    "api_status",
})
ALLOWED_IPC_KINDS = frozenset({"llm", "api_status"})
ALLOWED_LOCAL_KINDS = frozenset({"git_status", "git_log", "list_files", "read_text", "create_file"})
ALLOWED_CALL_KINDS = frozenset({"llm", *ALLOWED_OPS})
ALLOWED_TERMINAL_RUN_STATUSES = frozenset({"ok", "blocked", "error", "cancelled"})
ALLOWED_CALL_TERMINAL_STATUSES = frozenset({"ok", "blocked", "error", "cancelled"})
ALLOWED_REASONS = frozenset({
    "refused",
    "policy",
    "input",
    "schema",
    "truncated",
    "io",
    "exists",
    "git_ownership",
    "git_exit",
    "timeout",
    "limit",
    "upstream",
    "storage",
    "internal",
    "interrupted",
    "preview",
    "ipc_unknown",
    "rate_limit",
    "context_limit",
})
ALLOWED_HTTP_CLASSES = frozenset({"2xx", "3xx", "4xx", "5xx", "network", "timeout", "tls"})
ALLOWED_BLOCK_PHASES = frozenset({"input", "plan", "confirm", "execute", "gateway"})

_MODEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}$")
_CASE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_POLICY_CODE_RE = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
_UTC_ISO_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?Z$")

_EXPECTED_COLUMNS: dict[str, tuple[str, ...]] = {
    "runs": (
        "run_id", "started_utc", "ended_utc", "duration_ms", "wait_ms",
        "mode", "model", "variant", "case_id", "repeat_no", "status", "reason",
    ),
    "steps": ("run_id", "seq", "op", "started_utc", "duration_ms", "status", "reason"),
    "calls": (
        "call_id", "run_id", "seq", "kind", "attempt", "started_utc",
        "duration_ms", "status", "reason", "http_class", "bytes_out",
        "truncated", "exit_code",
    ),
    "llm_usage": ("call_id", "actual_model", "input_tokens", "output_tokens", "provider_ms"),
    "blocks": ("block_id", "run_id", "seq", "phase", "policy_code", "at_utc"),
}

_SCHEMA_SQL = """
CREATE TABLE runs (
    run_id TEXT PRIMARY KEY NOT NULL,
    started_utc TEXT NOT NULL,
    ended_utc TEXT,
    duration_ms INTEGER CHECK (duration_ms IS NULL OR duration_ms >= 0),
    wait_ms INTEGER NOT NULL DEFAULT 0 CHECK (wait_ms >= 0),
    mode TEXT NOT NULL CHECK (mode IN (
        'cli_mock', 'cli_live', 'preview_mock', 'preview_live',
        'experiment_mock', 'experiment_live'
    )),
    model TEXT NOT NULL,
    variant TEXT NOT NULL CHECK (variant IN ('a', 'b')),
    case_id TEXT,
    repeat_no INTEGER CHECK (repeat_no IS NULL OR repeat_no >= 1),
    status TEXT NOT NULL CHECK (status IN ('running', 'ok', 'blocked', 'error', 'cancelled')),
    reason TEXT CHECK (reason IS NULL OR reason IN (
        'refused', 'policy', 'input', 'schema', 'truncated', 'io', 'exists',
        'git_ownership', 'git_exit', 'timeout', 'limit', 'upstream', 'storage',
        'internal', 'interrupted', 'preview', 'ipc_unknown', 'rate_limit', 'context_limit'
    ))
);

CREATE TABLE steps (
    run_id TEXT NOT NULL REFERENCES runs(run_id),
    seq INTEGER NOT NULL CHECK (seq >= 1),
    op TEXT NOT NULL CHECK (op IN (
        'git_status', 'git_log', 'list_files', 'read_text', 'create_file', 'api_status'
    )),
    started_utc TEXT,
    duration_ms INTEGER CHECK (duration_ms IS NULL OR duration_ms >= 0),
    status TEXT NOT NULL CHECK (status IN (
        'pending', 'running', 'ok', 'blocked', 'error', 'cancelled', 'skipped'
    )),
    reason TEXT CHECK (reason IS NULL OR reason IN (
        'refused', 'policy', 'input', 'schema', 'truncated', 'io', 'exists',
        'git_ownership', 'git_exit', 'timeout', 'limit', 'upstream', 'storage',
        'internal', 'interrupted', 'preview', 'ipc_unknown', 'rate_limit', 'context_limit'
    )),
    PRIMARY KEY (run_id, seq)
);

CREATE TABLE calls (
    call_id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL REFERENCES runs(run_id),
    seq INTEGER CHECK (seq IS NULL OR seq >= 1),
    kind TEXT NOT NULL CHECK (kind IN (
        'llm', 'git_status', 'git_log', 'list_files', 'read_text', 'create_file', 'api_status'
    )),
    attempt INTEGER NOT NULL CHECK (attempt >= 0),
    started_utc TEXT NOT NULL,
    duration_ms INTEGER CHECK (duration_ms IS NULL OR duration_ms >= 0),
    status TEXT NOT NULL CHECK (status IN ('running', 'ok', 'blocked', 'error', 'cancelled')),
    reason TEXT CHECK (reason IS NULL OR reason IN (
        'refused', 'policy', 'input', 'schema', 'truncated', 'io', 'exists',
        'git_ownership', 'git_exit', 'timeout', 'limit', 'upstream', 'storage',
        'internal', 'interrupted', 'preview', 'ipc_unknown', 'rate_limit', 'context_limit'
    )),
    http_class TEXT CHECK (http_class IS NULL OR http_class IN (
        '2xx', '3xx', '4xx', '5xx', 'network', 'timeout', 'tls'
    )),
    bytes_out INTEGER CHECK (bytes_out IS NULL OR bytes_out >= 0),
    truncated INTEGER NOT NULL DEFAULT 0 CHECK (truncated IN (0, 1)),
    exit_code INTEGER,
    FOREIGN KEY (run_id, seq) REFERENCES steps(run_id, seq),
    UNIQUE (run_id, seq, attempt),
    CHECK ((kind = 'llm' AND seq IS NULL) OR (kind != 'llm' AND seq IS NOT NULL)),
    CHECK (exit_code IS NULL OR kind IN ('git_status', 'git_log')),
    CHECK (kind != 'list_files' OR bytes_out IS NULL)
);

CREATE UNIQUE INDEX idx_calls_llm_attempt
    ON calls (run_id, attempt)
    WHERE seq IS NULL;

CREATE INDEX idx_calls_run_seq ON calls (run_id, seq);

CREATE TABLE llm_usage (
    call_id INTEGER PRIMARY KEY REFERENCES calls(call_id),
    actual_model TEXT NOT NULL,
    input_tokens INTEGER CHECK (input_tokens IS NULL OR input_tokens >= 0),
    output_tokens INTEGER CHECK (output_tokens IS NULL OR output_tokens >= 0),
    provider_ms INTEGER CHECK (provider_ms IS NULL OR provider_ms >= 0)
);

CREATE TABLE blocks (
    block_id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL REFERENCES runs(run_id),
    seq INTEGER CHECK (seq IS NULL OR seq >= 1),
    phase TEXT NOT NULL CHECK (phase IN ('input', 'plan', 'confirm', 'execute', 'gateway')),
    policy_code TEXT NOT NULL,
    at_utc TEXT NOT NULL
);

CREATE INDEX idx_blocks_run_seq ON blocks (run_id, seq);
"""


class MetricsError(Exception):
    """Base error for metrics storage and validation failures."""


class SessionLockError(MetricsError):
    """Raised when another writer process holds the state lock."""


class SchemaVersionError(MetricsError):
    """Raised when the SQLite database has an unsupported or unexpected schema."""


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _require_non_neg_int(value: Any, name: str, *, allow_none: bool = False) -> int | None:
    if value is None:
        if allow_none:
            return None
        raise ValueError(f"{name} must be an integer")
    if isinstance(value, bool) or not isinstance(value, int) or value < 0 or value > _MAX_SQLITE_INT:
        raise ValueError(f"{name} must be a non-negative 64-bit integer")
    return value


def _require_pos_int(value: Any, name: str, *, allow_none: bool = False) -> int | None:
    if value is None:
        if allow_none:
            return None
        raise ValueError(f"{name} must be a positive integer")
    if isinstance(value, bool) or not isinstance(value, int) or value < 1 or value > _MAX_SQLITE_INT:
        raise ValueError(f"{name} must be a positive 64-bit integer")
    return value


def _require_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool")
    return value


def _require_utc(value: Any, name: str) -> str:
    if not isinstance(value, str) or not _UTC_ISO_RE.fullmatch(value):
        raise ValueError(f"{name} must be a valid UTC ISO-8601 timestamp")
    try:
        datetime.fromisoformat(value[:-1] + "+00:00")
    except ValueError as error:
        raise ValueError(f"{name} must be a valid UTC calendar timestamp") from error
    return value


def _require_model(
    value: Any,
    name: str,
    allowed_models: set[str] | frozenset[str] | None = None,
) -> str:
    if not isinstance(value, str) or not _MODEL_RE.fullmatch(value):
        raise ValueError(f"{name} has invalid model identifier format")
    if allowed_models is not None and value not in allowed_models:
        raise ValueError(f"{name} is not in allowed models catalog")
    return value


def _require_reason(value: Any, name: str = "reason") -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or value not in ALLOWED_REASONS:
        raise ValueError(f"{name} is not an allowed reason code")
    return value


def _require_run_id(value: Any) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError("run_id must be a non-empty string")
    try:
        parsed = uuid.UUID(value)
    except ValueError as error:
        raise ValueError("run_id must be a valid UUID") from error
    if str(parsed) != value:
        raise ValueError("run_id must be a canonical lowercase UUID")
    return value


def _acquire_lock_fd(lock_path: Path) -> int:
    flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_BINARY", 0)
    try:
        fd = os.open(lock_path, flags, 0o600)
    except OSError as error:
        raise SessionLockError("Cannot open state lock file") from error

    acquired = False
    try:
        if os.fstat(fd).st_size == 0:
            os.write(fd, b"\x00")
        os.lseek(fd, 0, os.SEEK_SET)
        if os.name == "nt":
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        else:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        acquired = True
    except OSError as error:
        raise SessionLockError("State directory is already locked by another writer") from error
    finally:
        if not acquired:
            os.close(fd)
    return fd


def _release_lock_fd(fd: int) -> None:
    try:
        os.lseek(fd, 0, os.SEEK_SET)
        if os.name == "nt":
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        else:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def configure_connection(db: sqlite3.Connection) -> None:
    db.execute("PRAGMA foreign_keys = ON")
    db.execute(f"PRAGMA busy_timeout = {BUSY_TIMEOUT_MS}")
    db.execute("PRAGMA journal_mode = DELETE")


@contextmanager
def _transaction(db: sqlite3.Connection) -> Iterator[None]:
    if db.in_transaction:
        raise sqlite3.OperationalError("Nested transaction is not supported")
    db.execute("BEGIN IMMEDIATE")
    committed = False
    try:
        yield
        db.execute("COMMIT")
        committed = True
    finally:
        if not committed and db.in_transaction:
            db.execute("ROLLBACK")


def _verify_v1_structure(db: sqlite3.Connection) -> None:
    for table_name, expected_cols in _EXPECTED_COLUMNS.items():
        cols = tuple(row[1] for row in db.execute(f"PRAGMA table_info({table_name})").fetchall())
        if cols != expected_cols:
            raise SchemaVersionError(f"Database table '{table_name}' does not match schema v1")

    # Verify required indexes, columns, uniqueness, and partial flag.
    calls_indexes = {
        row[1]: (row[2], row[4])
        for row in db.execute("PRAGMA index_list(calls)").fetchall()
    }
    if "idx_calls_llm_attempt" not in calls_indexes or "idx_calls_run_seq" not in calls_indexes:
        raise SchemaVersionError("Database table 'calls' is missing required indexes")
    is_unique, is_partial = calls_indexes["idx_calls_llm_attempt"]
    llm_idx_cols = tuple(row[2] for row in db.execute("PRAGMA index_info(idx_calls_llm_attempt)").fetchall())
    run_seq_cols = tuple(row[2] for row in db.execute("PRAGMA index_info(idx_calls_run_seq)").fetchall())
    if is_unique != 1 or is_partial != 1 or llm_idx_cols != ("run_id", "attempt"):
        raise SchemaVersionError("Index 'idx_calls_llm_attempt' does not match schema v1")
    if run_seq_cols != ("run_id", "seq"):
        raise SchemaVersionError("Index 'idx_calls_run_seq' does not match schema v1")

    blocks_indexes = {row[1] for row in db.execute("PRAGMA index_list(blocks)").fetchall()}
    if "idx_blocks_run_seq" not in blocks_indexes:
        raise SchemaVersionError("Database table 'blocks' is missing required indexes")
    blocks_idx_cols = tuple(row[2] for row in db.execute("PRAGMA index_info(idx_blocks_run_seq)").fetchall())
    if blocks_idx_cols != ("run_id", "seq"):
        raise SchemaVersionError("Index 'idx_blocks_run_seq' does not match schema v1")

    # Verify composite foreign key (run_id, seq) -> steps(run_id, seq) by shared fk_id.
    fk_groups: dict[int, tuple[str, set[tuple[str, str]]]] = {}
    for row in db.execute("PRAGMA foreign_key_list(calls)").fetchall():
        fk_id, target_table, from_col, to_col = row[0], row[2], row[3], row[4]
        entry = fk_groups.setdefault(fk_id, (target_table, set()))
        entry[1].add((from_col, to_col))
    has_composite_steps_fk = any(
        table == "steps" and pairs == {("run_id", "run_id"), ("seq", "seq")}
        for table, pairs in fk_groups.values()
    )
    if not has_composite_steps_fk:
        raise SchemaVersionError("Database table 'calls' is missing composite foreign key to 'steps'")


def _check_or_init_schema(db: sqlite3.Connection) -> bool:
    """Validate database schema without mutating foreign files. Returns True if newly initialized."""
    version_row = db.execute("PRAGMA user_version").fetchone()
    version = int(version_row[0]) if version_row is not None else -1
    all_objects = [
        (obj_type, name)
        for obj_type, name in db.execute("SELECT type, name FROM sqlite_master").fetchall()
        if not name.startswith("sqlite_")
    ]

    if version == 0:
        if all_objects:
            raise SchemaVersionError("Refusing to initialize non-empty database with user_version=0")
        configure_connection(db)
        with _transaction(db):
            for statement in _SCHEMA_SQL.strip().split(";"):
                stmt = statement.strip()
                if stmt:
                    db.execute(stmt)
            db.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        return True

    if version != SCHEMA_VERSION:
        raise SchemaVersionError(f"Unsupported metrics schema version: {version}")

    _verify_v1_structure(db)
    configure_connection(db)
    return False


class MetricsSession:
    """Owns the exclusive state lock and SQLite connection for a single writer session."""

    def __init__(self, db_path: Path, db: sqlite3.Connection, lock_fd: int) -> None:
        self.db_path = db_path
        self.db = db
        self._lock_fd: int | None = lock_fd
        self._closed = False

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            try:
                if self.db.in_transaction:
                    self.db.rollback()
            finally:
                self.db.close()
        finally:
            if self._lock_fd is not None:
                fd = self._lock_fd
                self._lock_fd = None
                _release_lock_fd(fd)

    def __enter__(self) -> "MetricsSession":
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()


def open_metrics(db_path: Path | str) -> MetricsSession:
    if not isinstance(db_path, (Path, str)) or not str(db_path).strip():
        raise ValueError("db_path must be a non-empty Path or string")
    path = Path(db_path).resolve()
    if not path.parent.exists() or not path.parent.is_dir():
        raise OSError("State directory does not exist")

    lock_path = path.parent / ".metrics.lock"
    lock_fd = _acquire_lock_fd(lock_path)
    db: sqlite3.Connection | None = None
    succeeded = False
    try:
        existed_before = path.exists()
        db = sqlite3.connect(str(path), timeout=BUSY_TIMEOUT_MS / 1000.0, isolation_level=None)
        db.execute(f"PRAGMA busy_timeout = {BUSY_TIMEOUT_MS}")
        initialized = _check_or_init_schema(db)
        if initialized and not existed_before and os.name != "nt":
            os.chmod(path, 0o600)
        recover_stale_runs(db)
        succeeded = True
    finally:
        if not succeeded:
            try:
                if db is not None:
                    try:
                        if db.in_transaction:
                            db.rollback()
                    finally:
                        db.close()
            finally:
                _release_lock_fd(lock_fd)

    assert db is not None
    return MetricsSession(path, db, lock_fd)


def recover_stale_runs(db: sqlite3.Connection) -> int:
    ended_utc = utc_now()
    with _transaction(db):
        db.execute(
            "UPDATE calls SET status = 'error', reason = 'interrupted' WHERE status = 'running'"
        )
        db.execute(
            "UPDATE steps SET status = 'error', reason = 'interrupted' WHERE status = 'running'"
        )
        db.execute(
            "UPDATE steps SET status = 'skipped', reason = NULL "
            "WHERE status = 'pending' AND run_id IN (SELECT run_id FROM runs WHERE status = 'running')"
        )
        cursor = db.execute(
            "UPDATE runs SET status = 'error', reason = 'interrupted', ended_utc = ? "
            "WHERE status = 'running'",
            (ended_utc,),
        )
        return cursor.rowcount


def start_run(
    db: sqlite3.Connection,
    mode: str,
    model: str,
    variant: str,
    case_id: str | None = None,
    repeat_no: int | None = None,
    *,
    allowed_models: set[str] | frozenset[str] | None = None,
) -> str:
    if not isinstance(mode, str) or mode not in ALLOWED_MODES:
        raise ValueError("Invalid run mode")
    valid_model = _require_model(model, "model", allowed_models=allowed_models)
    if not isinstance(variant, str) or variant not in ALLOWED_VARIANTS:
        raise ValueError("Invalid prompt variant")
    if case_id is not None and (not isinstance(case_id, str) or not _CASE_ID_RE.fullmatch(case_id)):
        raise ValueError("Invalid case_id")
    valid_repeat = _require_pos_int(repeat_no, "repeat_no", allow_none=True)

    run_id = str(uuid.uuid4())
    started_utc = utc_now()
    with _transaction(db):
        db.execute(
            "INSERT INTO runs "
            "(run_id, started_utc, ended_utc, duration_ms, wait_ms, mode, model, variant, "
            "case_id, repeat_no, status, reason) "
            "VALUES (?, ?, NULL, NULL, 0, ?, ?, ?, ?, ?, 'running', NULL)",
            (run_id, started_utc, mode, valid_model, variant, case_id, valid_repeat),
        )
    return run_id


def record_plan(db: sqlite3.Connection, run_id: str, ops: tuple[str, ...]) -> None:
    valid_run_id = _require_run_id(run_id)
    if not isinstance(ops, tuple) or not ops:
        raise ValueError("ops must be a non-empty tuple")
    for op in ops:
        if not isinstance(op, str) or op not in ALLOWED_OPS:
            raise ValueError("Unsupported operation in plan")

    with _transaction(db):
        run_row = db.execute("SELECT status FROM runs WHERE run_id = ?", (valid_run_id,)).fetchone()
        if run_row is None:
            raise sqlite3.IntegrityError("run_id does not exist")
        if run_row[0] != "running":
            raise ValueError("Cannot record plan for a non-running run")
        for seq, op in enumerate(ops, start=1):
            db.execute(
                "INSERT INTO steps (run_id, seq, op, started_utc, duration_ms, status, reason) "
                "VALUES (?, ?, ?, NULL, NULL, 'pending', NULL)",
                (valid_run_id, seq, op),
            )


def begin_call(
    db: sqlite3.Connection,
    run_id: str,
    seq: int | None,
    kind: str,
    attempt: int,
    started_utc: str | None = None,
) -> int:
    valid_run_id = _require_run_id(run_id)
    if not isinstance(kind, str) or kind not in ALLOWED_CALL_KINDS:
        raise ValueError("Invalid call kind")
    valid_seq = _require_pos_int(seq, "seq", allow_none=True)
    if kind == "llm" and valid_seq is not None:
        raise ValueError("Planning call (kind='llm') must have seq=None")
    if kind != "llm" and valid_seq is None:
        raise ValueError("Step call must have positive seq")
    valid_attempt = _require_non_neg_int(attempt, "attempt")
    if kind in ALLOWED_IPC_KINDS and valid_attempt != 0:
        raise ValueError("IPC placeholder call must start with attempt=0")
    if kind in ALLOWED_LOCAL_KINDS and valid_attempt != 1:
        raise ValueError("Local tool call must start with attempt=1")
    valid_started = utc_now() if started_utc is None else _require_utc(started_utc, "started_utc")

    with _transaction(db):
        run_row = db.execute("SELECT status FROM runs WHERE run_id = ?", (valid_run_id,)).fetchone()
        if run_row is None:
            raise sqlite3.IntegrityError("run_id does not exist")
        if run_row[0] != "running":
            raise ValueError("Cannot begin call for a non-running run")

        if kind == "llm" and db.execute(
            "SELECT 1 FROM calls WHERE run_id = ? AND kind = 'llm'", (valid_run_id,)
        ).fetchone():
            raise ValueError("Planning call already exists for this run")

        if valid_seq is not None:
            step_row = db.execute(
                "SELECT op, status FROM steps WHERE run_id = ? AND seq = ?",
                (valid_run_id, valid_seq),
            ).fetchone()
            if step_row is None:
                raise sqlite3.IntegrityError("Step does not exist for call")
            step_op, step_status = step_row
            if step_op != kind:
                raise ValueError("Call kind does not match planned step operation")
            if step_status != "pending":
                raise ValueError("Cannot begin call for a non-pending step")
            db.execute(
                "UPDATE steps SET status = 'running', started_utc = COALESCE(started_utc, ?) "
                "WHERE run_id = ? AND seq = ?",
                (valid_started, valid_run_id, valid_seq),
            )
        cursor = db.execute(
            "INSERT INTO calls "
            "(run_id, seq, kind, attempt, started_utc, duration_ms, status, reason, "
            "http_class, bytes_out, truncated, exit_code) "
            "VALUES (?, ?, ?, ?, ?, NULL, 'running', NULL, NULL, NULL, 0, NULL)",
            (valid_run_id, valid_seq, kind, valid_attempt, valid_started),
        )
        call_id = cursor.lastrowid
        if call_id is None:
            raise sqlite3.OperationalError("Failed to obtain call_id")
        return int(call_id)


def _insert_usage(
    db: sqlite3.Connection,
    call_id: int,
    usage: dict[str, Any],
    *,
    allowed_models: set[str] | frozenset[str] | None = None,
) -> None:
    if not isinstance(usage, dict):
        raise ValueError("usage must be a dict")
    actual_model = _require_model(
        usage.get("actual_model"),
        "actual_model",
        allowed_models=allowed_models,
    )
    input_tokens = _require_non_neg_int(usage.get("input_tokens"), "input_tokens", allow_none=True)
    output_tokens = _require_non_neg_int(usage.get("output_tokens"), "output_tokens", allow_none=True)
    provider_ms = _require_non_neg_int(usage.get("provider_ms"), "provider_ms", allow_none=True)
    db.execute(
        "INSERT INTO llm_usage (call_id, actual_model, input_tokens, output_tokens, provider_ms) "
        "VALUES (?, ?, ?, ?, ?)",
        (call_id, actual_model, input_tokens, output_tokens, provider_ms),
    )


def _validate_outcome(
    outcome: dict[str, Any],
    kind: str,
) -> tuple[str, str | None, int | None, str | None, int | None, int, int | None, bool]:
    if not isinstance(outcome, dict):
        raise ValueError("outcome must be a dict")
    status = outcome.get("status")
    if not isinstance(status, str) or status not in ALLOWED_CALL_TERMINAL_STATUSES:
        raise ValueError("Invalid call status")
    reason = _require_reason(outcome.get("reason"))
    duration_ms = _require_non_neg_int(outcome.get("duration_ms"), "duration_ms", allow_none=True)
    http_class = outcome.get("http_class")
    if http_class is not None and (not isinstance(http_class, str) or http_class not in ALLOWED_HTTP_CLASSES):
        raise ValueError("Invalid http_class")
    bytes_out = _require_non_neg_int(outcome.get("bytes_out"), "bytes_out", allow_none=True)
    if kind == "list_files" and bytes_out is not None:
        raise ValueError("bytes_out must be None for list_files")
    truncated = 1 if _require_bool(outcome.get("truncated", False), "truncated") else 0
    exit_code = outcome.get("exit_code")
    if exit_code is not None:
        if isinstance(exit_code, bool) or not isinstance(exit_code, int) or abs(exit_code) > _MAX_SQLITE_INT:
            raise ValueError("exit_code must be a 64-bit integer or None")
        if kind not in {"git_status", "git_log"}:
            raise ValueError("exit_code is only allowed for Git calls")
    is_final = _require_bool(outcome.get("is_final", True), "is_final")
    return status, reason, duration_ms, http_class, bytes_out, truncated, exit_code, is_final


def finish_call(
    db: sqlite3.Connection,
    call_id: int,
    outcome: dict[str, Any],
    usage: dict[str, Any] | None = None,
    step_duration_ms: int | None = None,
    *,
    allowed_models: set[str] | frozenset[str] | None = None,
) -> None:
    valid_call_id = _require_pos_int(call_id, "call_id")
    assert valid_call_id is not None
    valid_step_ms = _require_non_neg_int(step_duration_ms, "step_duration_ms", allow_none=True)

    with _transaction(db):
        row = db.execute(
            "SELECT run_id, seq, kind, attempt, status FROM calls WHERE call_id = ?",
            (valid_call_id,),
        ).fetchone()
        if row is None:
            raise ValueError("call_id does not exist")
        run_id, seq, kind, call_attempt, call_status = row
        if call_status != "running":
            raise ValueError("Cannot finish a call that is not running")

        (
            status,
            reason,
            duration_ms,
            http_class,
            bytes_out,
            truncated,
            exit_code,
            is_final,
        ) = _validate_outcome(outcome, kind)

        if call_attempt == 0 and (status == "ok" or reason is None or usage is not None):
            raise ValueError("Attempt 0 call cannot finish as ok, without reason, or with usage")
        if usage is not None and kind != "llm":
            raise ValueError("usage is only allowed for kind='llm'")

        db.execute(
            "UPDATE calls SET duration_ms = ?, status = ?, reason = ?, http_class = ?, "
            "bytes_out = ?, truncated = ?, exit_code = ? WHERE call_id = ?",
            (duration_ms, status, reason, http_class, bytes_out, truncated, exit_code, valid_call_id),
        )

        if usage is not None:
            _insert_usage(db, valid_call_id, usage, allowed_models=allowed_models)

        if is_final and seq is not None:
            step_ms = valid_step_ms if valid_step_ms is not None else duration_ms
            db.execute(
                "UPDATE steps SET status = ?, reason = ?, duration_ms = ? "
                "WHERE run_id = ? AND seq = ?",
                (status, reason, step_ms, run_id, seq),
            )


def record_ipc_attempts(
    db: sqlite3.Connection,
    call_id: int,
    attempts: list[dict[str, Any]],
    *,
    step_duration_ms: int | None = None,
    final_status: str,
    final_reason: str | None = None,
    usage: dict[str, Any] | None = None,
    allowed_models: set[str] | frozenset[str] | None = None,
) -> None:
    valid_call_id = _require_pos_int(call_id, "call_id")
    assert valid_call_id is not None
    if not isinstance(attempts, list):
        raise ValueError("attempts must be a list")
    valid_step_ms = _require_non_neg_int(step_duration_ms, "step_duration_ms", allow_none=True)
    if not isinstance(final_status, str) or final_status not in ALLOWED_CALL_TERMINAL_STATUSES:
        raise ValueError("Invalid final_status")
    valid_final_reason = _require_reason(final_reason, "final_reason")

    if not attempts:
        if final_status == "ok":
            raise ValueError("Empty IPC attempts cannot finish with final_status='ok'")
        if valid_final_reason is None:
            raise ValueError("Empty IPC attempts require a non-null final_reason")
        if usage is not None:
            raise ValueError("Empty IPC attempts cannot record llm_usage")

    validated_attempts: list[tuple[int, str, int | None, str, str | None, str | None, int | None, int]] = []
    expected_num = 1
    for item in attempts:
        if not isinstance(item, dict):
            raise ValueError("Each attempt must be a dict")
        num = _require_pos_int(item.get("attempt"), "attempt")
        if num != expected_num:
            raise ValueError("Attempt numbers must be sequential starting from 1")
        expected_num += 1
        started = _require_utc(item.get("started_utc"), "started_utc")
        dur_ms = _require_non_neg_int(item.get("duration_ms"), "duration_ms", allow_none=True)
        status = item.get("status")
        if not isinstance(status, str) or status not in ALLOWED_CALL_TERMINAL_STATUSES:
            raise ValueError("Invalid attempt status")
        reason = _require_reason(item.get("reason"))
        http_class = item.get("http_class")
        if http_class is not None and (not isinstance(http_class, str) or http_class not in ALLOWED_HTTP_CLASSES):
            raise ValueError("Invalid http_class")
        bytes_out = _require_non_neg_int(item.get("bytes_out"), "bytes_out", allow_none=True)
        truncated = 1 if _require_bool(item.get("truncated", False), "truncated") else 0
        validated_attempts.append((num, started, dur_ms, status, reason, http_class, bytes_out, truncated))

    with _transaction(db):
        row = db.execute(
            "SELECT run_id, seq, kind, attempt, status FROM calls WHERE call_id = ?",
            (valid_call_id,),
        ).fetchone()
        if row is None:
            raise ValueError("call_id does not exist")
        run_id, seq, kind, placeholder_attempt, call_status = row
        if kind not in ALLOWED_IPC_KINDS:
            raise ValueError("record_ipc_attempts is only valid for IPC calls (llm, api_status)")
        if placeholder_attempt != 0 or call_status != "running":
            raise ValueError("IPC placeholder call must be running with attempt=0")
        if kind == "llm" and len(validated_attempts) > 1:
            raise ValueError("LLM calls allow at most 1 attempt")
        if kind == "api_status" and len(validated_attempts) > 2:
            raise ValueError("api_status calls allow at most 2 attempts")
        if usage is not None and kind != "llm":
            raise ValueError("usage is only allowed for kind='llm'")

        if not validated_attempts:
            db.execute(
                "UPDATE calls SET duration_ms = ?, status = ?, reason = ?, truncated = 0 "
                "WHERE call_id = ?",
                (valid_step_ms, final_status, valid_final_reason, valid_call_id),
            )
        else:
            first = validated_attempts[0]
            db.execute(
                "UPDATE calls SET attempt = ?, started_utc = ?, duration_ms = ?, status = ?, "
                "reason = ?, http_class = ?, bytes_out = ?, truncated = ?, exit_code = NULL "
                "WHERE call_id = ?",
                (first[0], first[1], first[2], first[3], first[4], first[5], first[6], first[7], valid_call_id),
            )
            for extra in validated_attempts[1:]:
                db.execute(
                    "INSERT INTO calls "
                    "(run_id, seq, kind, attempt, started_utc, duration_ms, status, reason, "
                    "http_class, bytes_out, truncated, exit_code) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)",
                    (run_id, seq, kind, extra[0], extra[1], extra[2], extra[3], extra[4], extra[5], extra[6], extra[7]),
                )

        if usage is not None:
            _insert_usage(db, valid_call_id, usage, allowed_models=allowed_models)

        if seq is not None:
            db.execute(
                "UPDATE steps SET status = ?, reason = ?, duration_ms = ? "
                "WHERE run_id = ? AND seq = ?",
                (final_status, valid_final_reason, valid_step_ms, run_id, seq),
            )


def record_block(
    db: sqlite3.Connection,
    run_id: str,
    seq: int | None,
    phase: str,
    policy_code: str,
) -> int:
    valid_run_id = _require_run_id(run_id)
    valid_seq = _require_pos_int(seq, "seq", allow_none=True)
    if not isinstance(phase, str) or phase not in ALLOWED_BLOCK_PHASES:
        raise ValueError("Invalid block phase")
    if not isinstance(policy_code, str) or not _POLICY_CODE_RE.fullmatch(policy_code):
        raise ValueError("Invalid policy_code")

    at_utc = utc_now()
    with _transaction(db):
        run_row = db.execute("SELECT status FROM runs WHERE run_id = ?", (valid_run_id,)).fetchone()
        if run_row is None or run_row[0] != "running":
            raise ValueError("Cannot record a block for an inactive run")
        if valid_seq is not None:
            step = db.execute(
                "SELECT status FROM steps WHERE run_id = ? AND seq = ?",
                (valid_run_id, valid_seq),
            ).fetchone()
            if db.execute(
                "SELECT 1 FROM calls WHERE run_id = ? AND seq = ? AND status = 'running'",
                (valid_run_id, valid_seq),
            ).fetchone():
                raise ValueError("Cannot block a step with an active call")
            # A rejected plan can refer to a step before the plan is recorded.
            if step is None:
                if phase != "plan":
                    raise ValueError("Step does not exist for block")
            elif step[0] == "pending":
                db.execute(
                    "UPDATE steps SET status = 'blocked', reason = 'policy' "
                    "WHERE run_id = ? AND seq = ? AND status = 'pending'",
                    (valid_run_id, valid_seq),
                )
            elif step[0] != "blocked":
                raise ValueError("Cannot block a running or finished step")

        cursor = db.execute(
            "INSERT INTO blocks (run_id, seq, phase, policy_code, at_utc) VALUES (?, ?, ?, ?, ?)",
            (valid_run_id, valid_seq, phase, policy_code, at_utc),
        )
        block_id = cursor.lastrowid
        if block_id is None:
            raise sqlite3.OperationalError("Failed to obtain block_id")
        return int(block_id)


def finish_run(
    db: sqlite3.Connection,
    run_id: str,
    status: str,
    duration_ms: int,
    reason: str | None = None,
    wait_ms: int = 0,
) -> None:
    valid_run_id = _require_run_id(run_id)
    if not isinstance(status, str) or status not in ALLOWED_TERMINAL_RUN_STATUSES:
        raise ValueError("Invalid terminal run status")
    valid_duration = _require_non_neg_int(duration_ms, "duration_ms")
    valid_wait = _require_non_neg_int(wait_ms, "wait_ms")
    valid_reason = _require_reason(reason)

    ended_utc = utc_now()
    step_skip_reason = "preview" if valid_reason == "preview" else None
    with _transaction(db):
        run_row = db.execute("SELECT status, mode FROM runs WHERE run_id = ?", (valid_run_id,)).fetchone()
        if run_row is None:
            raise ValueError("run_id does not exist")
        if run_row[0] != "running":
            raise ValueError("Cannot finish a run that is already in a terminal state")

        active_calls = db.execute(
            "SELECT COUNT(*) FROM calls WHERE run_id = ? AND status = 'running'",
            (valid_run_id,),
        ).fetchone()[0]
        active_steps = db.execute(
            "SELECT COUNT(*) FROM steps WHERE run_id = ? AND status = 'running'",
            (valid_run_id,),
        ).fetchone()[0]
        if active_calls > 0 or active_steps > 0:
            raise ValueError("Cannot finish run while calls or steps are still running")

        if status == "ok":
            if valid_reason == "preview" and run_row[1] not in {
                "preview_mock", "preview_live", "experiment_mock", "experiment_live",
            }:
                raise ValueError("Preview completion is not allowed in this mode")
            failed_steps = db.execute(
                "SELECT COUNT(*) FROM steps WHERE run_id = ? AND status IN ('error', 'blocked', 'cancelled')",
                (valid_run_id,),
            ).fetchone()[0]
            if failed_steps > 0:
                raise ValueError("Cannot finish run as ok when steps failed or were blocked")
            if valid_reason != "preview":
                pending_steps = db.execute(
                    "SELECT COUNT(*) FROM steps WHERE run_id = ? AND status = 'pending'",
                    (valid_run_id,),
                ).fetchone()[0]
                if pending_steps > 0:
                    raise ValueError("Cannot finish non-preview run as ok while steps are still pending")

        db.execute(
            "UPDATE steps SET status = 'skipped', reason = ? "
            "WHERE run_id = ? AND status = 'pending'",
            (step_skip_reason, valid_run_id),
        )
        db.execute(
            "UPDATE runs SET ended_utc = ?, duration_ms = ?, wait_ms = ?, status = ?, reason = ? "
            "WHERE run_id = ?",
            (ended_utc, valid_duration, valid_wait, status, valid_reason, valid_run_id),
        )


def abort_run(
    db: sqlite3.Connection,
    run_id: str,
    status: str,
    duration_ms: int,
    reason: str | None = None,
    wait_ms: int = 0,
) -> None:
    """Roll back any open transaction and close all active calls/steps/run in a fresh transaction."""
    valid_run_id = _require_run_id(run_id)
    if status not in {"error", "cancelled"}:
        raise ValueError("abort_run status must be 'error' or 'cancelled'")
    valid_duration = _require_non_neg_int(duration_ms, "duration_ms")
    valid_wait = _require_non_neg_int(wait_ms, "wait_ms")
    valid_reason = _require_reason(reason)

    if db.in_transaction:
        db.rollback()

    ended_utc = utc_now()
    with _transaction(db):
        run_row = db.execute("SELECT status FROM runs WHERE run_id = ?", (valid_run_id,)).fetchone()
        if run_row is None:
            raise ValueError("run_id does not exist")
        if run_row[0] != "running":
            raise ValueError("Cannot abort a run that is already in a terminal state")

        db.execute(
            "UPDATE calls SET status = ?, reason = ? WHERE run_id = ? AND status = 'running'",
            (status, valid_reason, valid_run_id),
        )
        db.execute(
            "UPDATE steps SET status = ?, reason = ? WHERE run_id = ? AND status = 'running'",
            (status, valid_reason, valid_run_id),
        )
        db.execute(
            "UPDATE steps SET status = 'skipped', reason = NULL WHERE run_id = ? AND status = 'pending'",
            (valid_run_id,),
        )
        db.execute(
            "UPDATE runs SET ended_utc = ?, duration_ms = ?, wait_ms = ?, status = ?, reason = ? "
            "WHERE run_id = ?",
            (ended_utc, valid_duration, valid_wait, status, valid_reason, valid_run_id),
        )

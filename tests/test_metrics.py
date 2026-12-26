import os
import sqlite3
import stat
import subprocess
import sys
import time
from pathlib import Path

import pytest

import metrics
from metrics import (
    SCHEMA_VERSION,
    SchemaVersionError,
    SessionLockError,
    abort_run,
    begin_call,
    finish_call,
    finish_run,
    open_metrics,
    record_block,
    record_ipc_attempts,
    record_plan,
    start_run,
    utc_now,
)
from tools import GitStatus, ToolError


# Three-step success, ordering, units, PK/FK constraints, schema validation, and cleanup on error.


def test_t31_three_step_success_order_and_units(tmp_path: Path) -> None:
    db_path = tmp_path / "metrics.sqlite3"
    with open_metrics(db_path) as session:
        db = session.db
        assert db.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
        assert db.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        assert db.execute("PRAGMA journal_mode").fetchone()[0].lower() == "delete"

        run_id = start_run(db, "cli_mock", "gpt-test-1", "a")
        llm_call_id = begin_call(db, run_id, None, "llm", 0)
        record_ipc_attempts(
            db,
            llm_call_id,
            [
                {
                    "attempt": 1,
                    "started_utc": utc_now(),
                    "duration_ms": 180,
                    "status": "ok",
                    "reason": None,
                    "http_class": "2xx",
                    "bytes_out": 512,
                    "truncated": False,
                }
            ],
            step_duration_ms=210,
            final_status="ok",
            usage={
                "actual_model": "gpt-test-1",
                "input_tokens": 320,
                "output_tokens": 95,
                "provider_ms": None,
            },
        )

        with pytest.raises(ValueError):
            begin_call(db, run_id, None, "llm", 0)
        record_plan(db, run_id, ("git_status", "api_status", "create_file"))

        c1 = begin_call(db, run_id, 1, "git_status", 1)
        finish_call(
            db,
            c1,
            {
                "status": "ok",
                "reason": None,
                "duration_ms": 42,
                "http_class": None,
                "bytes_out": 36,
                "truncated": False,
                "exit_code": 0,
                "is_final": True,
            },
        )

        c2 = begin_call(db, run_id, 2, "api_status", 0)
        record_ipc_attempts(
            db,
            c2,
            [
                {
                    "attempt": 1,
                    "started_utc": utc_now(),
                    "duration_ms": 90,
                    "status": "ok",
                    "reason": None,
                    "http_class": "2xx",
                    "bytes_out": 128,
                    "truncated": False,
                }
            ],
            step_duration_ms=110,
            final_status="ok",
        )

        c3 = begin_call(db, run_id, 3, "create_file", 1)
        finish_call(
            db,
            c3,
            {
                "status": "ok",
                "reason": None,
                "duration_ms": 7,
                "http_class": None,
                "bytes_out": 48,
                "truncated": False,
                "exit_code": None,
                "is_final": True,
            },
        )

        finish_run(db, run_id, "ok", duration_ms=420, reason=None, wait_ms=1500)

        run_row = db.execute(
            "SELECT status, reason, duration_ms, wait_ms, ended_utc FROM runs WHERE run_id = ?",
            (run_id,),
        ).fetchone()
        assert run_row[:4] == ("ok", None, 420, 1500)
        assert run_row[4] is not None

        steps = db.execute(
            "SELECT seq, op, status, reason, duration_ms FROM steps WHERE run_id = ? ORDER BY seq",
            (run_id,),
        ).fetchall()
        assert steps == [
            (1, "git_status", "ok", None, 42),
            (2, "api_status", "ok", None, 110),
            (3, "create_file", "ok", None, 7),
        ]

        usage_row = db.execute(
            "SELECT actual_model, input_tokens, output_tokens, provider_ms FROM llm_usage WHERE call_id = ?",
            (llm_call_id,),
        ).fetchone()
        assert usage_row == ("gpt-test-1", 320, 95, None)


def test_t31_schema_constraints_foreign_db_protection_and_close_on_error(tmp_path: Path) -> None:
    db_path = tmp_path / "constraints.sqlite3"
    with open_metrics(db_path) as session:
        db = session.db
        run_id = start_run(db, "preview_mock", "gpt-test-1", "a")
        record_plan(db, run_id, ("git_status",))

        # PK conflict on steps (duplicate record_plan for same run_id).
        with pytest.raises(sqlite3.IntegrityError):
            record_plan(db, run_id, ("git_status",))

        # Direct SQL check of composite FK (run_id, seq) -> steps(run_id, seq) in schema.
        with pytest.raises(sqlite3.IntegrityError):
            db.execute(
                "INSERT INTO calls (run_id, seq, kind, attempt, started_utc, status, truncated) "
                "VALUES (?, 9, 'git_status', 1, ?, 'running', 0)",
                (run_id, utc_now()),
            )

        # Direct SQL check of NOT NULL on runs.run_id.
        with pytest.raises(sqlite3.IntegrityError):
            db.execute(
                "INSERT INTO runs (run_id, started_utc, mode, model, variant, status) "
                "VALUES (NULL, ?, 'cli_mock', 'm', 'a', 'running')",
                (utc_now(),),
            )

        # Partial unique index for seq IS NULL: duplicate (run_id, attempt=0) for llm.
        llm1 = begin_call(db, run_id, None, "llm", 0)
        assert llm1 > 0
        with pytest.raises(ValueError):
            begin_call(db, run_id, None, "llm", 0)
        with pytest.raises(sqlite3.IntegrityError):
            db.execute(
                "INSERT INTO calls (run_id, kind, attempt, started_utc, status) VALUES (?, 'llm', 0, ?, 'running')",
                (run_id, utc_now()),
            )

        # Reject invalid begin_call: wrong kind for step, wrong attempt numbers, reopening terminal step.
        with pytest.raises(ValueError):
            begin_call(db, run_id, 1, "read_text", 1)
        with pytest.raises(ValueError):
            begin_call(db, run_id, 1, "git_status", 0)

        c_step = begin_call(db, run_id, 1, "git_status", 1)
        finish_call(
            db,
            c_step,
            {
                "status": "ok",
                "reason": None,
                "duration_ms": 10,
                "http_class": None,
                "bytes_out": 0,
                "truncated": False,
                "exit_code": 0,
                "is_final": True,
            },
        )
        with pytest.raises(ValueError):
            begin_call(db, run_id, 1, "git_status", 1)

        # Close remaining llm call cleanly so run can close.
        record_ipc_attempts(
            db,
            llm1,
            [
                {
                    "attempt": 1,
                    "started_utc": utc_now(),
                    "duration_ms": 20,
                    "status": "ok",
                    "reason": None,
                    "http_class": "2xx",
                    "bytes_out": 50,
                    "truncated": False,
                }
            ],
            final_status="ok",
        )
        finish_run(db, run_id, "ok", duration_ms=50)

    # Context manager closes connection and releases lock even on exception.
    with pytest.raises(RuntimeError, match="boom"):
        with open_metrics(db_path) as session:
            db_ref = session.db
            raise RuntimeError("boom")
    with pytest.raises(sqlite3.ProgrammingError):
        db_ref.execute("SELECT 1")

    # Foreign WAL DB with unknown user_version must remain completely untouched (journal_mode stays WAL).
    wal_foreign = tmp_path / "foreign_wal.sqlite3"
    raw = sqlite3.connect(str(wal_foreign))
    raw.execute("PRAGMA journal_mode = WAL")
    raw.execute("CREATE TABLE keep_me (x INTEGER)")
    raw.execute("INSERT INTO keep_me VALUES (42)")
    raw.execute("PRAGMA user_version = 99")
    raw.commit()
    raw.close()

    with pytest.raises(SchemaVersionError):
        open_metrics(wal_foreign)
    raw_check = sqlite3.connect(str(wal_foreign))
    assert raw_check.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
    assert raw_check.execute("SELECT x FROM keep_me").fetchone() == (42,)
    raw_check.close()

    # Non-empty DB with user_version=0 and table name 'sqliteXdata' (LIKE wildcard regression).
    wildcard_v0 = tmp_path / "wildcard_v0.sqlite3"
    raw2 = sqlite3.connect(str(wildcard_v0))
    raw2.execute("CREATE TABLE sqliteXdata (x TEXT)")
    raw2.commit()
    raw2.close()

    with pytest.raises(SchemaVersionError):
        open_metrics(wildcard_v0)
    raw2_check = sqlite3.connect(str(wildcard_v0))
    assert raw2_check.execute("PRAGMA user_version").fetchone()[0] == 0
    raw2_check.close()

    # Foreign DB with user_version=1 and matching table names but wrong columns must not be modified.
    fake_v1 = tmp_path / "fake_v1.sqlite3"
    raw3 = sqlite3.connect(str(fake_v1))
    for tbl in ("runs", "steps", "calls", "llm_usage", "blocks"):
        raw3.execute(f"CREATE TABLE {tbl} (id INTEGER, status TEXT)")
    raw3.execute("INSERT INTO runs VALUES (1, 'running')")
    raw3.execute("PRAGMA user_version = 1")
    raw3.commit()
    raw3.close()

    with pytest.raises(SchemaVersionError):
        open_metrics(fake_v1)
    raw3_check = sqlite3.connect(str(fake_v1))
    assert raw3_check.execute("SELECT status FROM runs WHERE id = 1").fetchone() == ("running",)
    raw3_check.close()


# Blocks before/during step, skips, GET retry without duplicates, IPC loss, and missing usage.


def test_t32_blocks_skips_get_retry_ipc_loss_and_missing_usage(tmp_path: Path) -> None:
    db_path = tmp_path / "blocks_retry.sqlite3"
    with open_metrics(db_path) as session:
        db = session.db

        # 1. Block before first step (during planning; seq not in steps yet, zero tool calls, missing usage).
        r_block_plan = start_run(db, "cli_mock", "gpt-test-1", "a")
        llm_id = begin_call(db, r_block_plan, None, "llm", 0)
        record_ipc_attempts(
            db,
            llm_id,
            [
                {
                    "attempt": 1,
                    "started_utc": utc_now(),
                    "duration_ms": 100,
                    "status": "ok",
                    "reason": None,
                    "http_class": "2xx",
                    "bytes_out": 200,
                    "truncated": False,
                }
            ],
            step_duration_ms=105,
            final_status="ok",
            usage=None,
        )
        assert db.execute("SELECT COUNT(*) FROM llm_usage WHERE call_id = ?", (llm_id,)).fetchone()[0] == 0

        block_id = record_block(db, r_block_plan, 3, "plan", "protected_path")
        assert block_id > 0
        finish_run(db, r_block_plan, "blocked", duration_ms=120, reason="policy")
        assert db.execute("SELECT COUNT(*) FROM calls WHERE run_id = ? AND seq IS NOT NULL", (r_block_plan,)).fetchone()[0] == 0

        # 2. GET retry (attempt 1 -> 429 error, attempt 2 -> 200 ok) without duplicates + block step 2 + skip step 3.
        r_retry = start_run(db, "cli_live", "gpt-test-1", "b")
        record_plan(db, r_retry, ("api_status", "create_file", "read_text"))
        c_api = begin_call(db, r_retry, 1, "api_status", 0)
        record_ipc_attempts(
            db,
            c_api,
            [
                {
                    "attempt": 1,
                    "started_utc": utc_now(),
                    "duration_ms": 120,
                    "status": "error",
                    "reason": "upstream",
                    "http_class": "4xx",
                    "bytes_out": 64,
                    "truncated": False,
                },
                {
                    "attempt": 2,
                    "started_utc": utc_now(),
                    "duration_ms": 95,
                    "status": "ok",
                    "reason": None,
                    "http_class": "2xx",
                    "bytes_out": 128,
                    "truncated": False,
                },
            ],
            step_duration_ms=470,
            final_status="ok",
        )
        api_calls = db.execute(
            "SELECT attempt, status, reason, http_class, duration_ms FROM calls "
            "WHERE run_id = ? AND seq = 1 ORDER BY attempt",
            (r_retry,),
        ).fetchall()
        assert api_calls == [
            (1, "error", "upstream", "4xx", 120),
            (2, "ok", None, "2xx", 95),
        ]
        assert db.execute("SELECT status, duration_ms FROM steps WHERE run_id = ? AND seq = 1", (r_retry,)).fetchone() == (
            "ok",
            470,
        )

        record_block(db, r_retry, 2, "execute", "symlink_forbidden")
        finish_run(db, r_retry, "blocked", duration_ms=500, reason="policy")
        steps = db.execute(
            "SELECT seq, status, reason FROM steps WHERE run_id = ? ORDER BY seq",
            (r_retry,),
        ).fetchall()
        assert steps == [
            (1, "ok", None),
            (2, "blocked", "policy"),
            (3, "skipped", None),
        ]

        # 3. IPC loss leaves attempt=0 with reason='ipc_unknown'; empty attempts cannot finish ok or record usage.
        r_ipc = start_run(db, "cli_live", "gpt-test-1", "a")
        record_plan(db, r_ipc, ("api_status", "create_file"))
        c_lost = begin_call(db, r_ipc, 1, "api_status", 0)
        with pytest.raises(ValueError):
            record_ipc_attempts(db, c_lost, [], final_status="ok")
        with pytest.raises(ValueError):
            record_ipc_attempts(db, c_lost, [], final_status="error", final_reason=None)
        with pytest.raises(ValueError):
            record_ipc_attempts(
                db,
                c_lost,
                [],
                final_status="error",
                final_reason="ipc_unknown",
                usage={"actual_model": "gpt-test-1", "input_tokens": 1, "output_tokens": 1, "provider_ms": None},
            )

        record_ipc_attempts(
            db,
            c_lost,
            [],
            step_duration_ms=800,
            final_status="error",
            final_reason="ipc_unknown",
        )
        finish_run(db, r_ipc, "error", duration_ms=820, reason="ipc_unknown")
        lost_row = db.execute(
            "SELECT attempt, status, reason, duration_ms FROM calls WHERE call_id = ?",
            (c_lost,),
        ).fetchone()
        assert lost_row == (0, "error", "ipc_unknown", 800)
        assert db.execute("SELECT status, reason FROM steps WHERE run_id = ? AND seq = 2", (r_ipc,)).fetchone() == (
            "skipped",
            None,
        )

        # 4. Dry-run preview marks pending steps as skipped/preview.
        r_preview = start_run(db, "preview_mock", "gpt-test-1", "a")
        record_plan(db, r_preview, ("git_status", "list_files"))
        finish_run(db, r_preview, "ok", duration_ms=50, reason="preview")
        preview_steps = db.execute(
            "SELECT seq, status, reason FROM steps WHERE run_id = ? ORDER BY seq",
            (r_preview,),
        ).fetchall()
        assert preview_steps == [(1, "skipped", "preview"), (2, "skipped", "preview")]


# Second process lock, real hard kill recovery, abort_run rollback, busy/read-only DB, Ctrl+C open.


def test_t33_second_process_lock_and_hard_kill_crash_recovery(tmp_path: Path) -> None:
    db_path = tmp_path / "locked.sqlite3"
    module_dir = str(Path(metrics.__file__).parent)

    # 1. Verify active writer blocks a second writer process with SessionLockError.
    with open_metrics(db_path):
        check_code = (
            "import sys\n"
            f"sys.path.insert(0, {module_dir!r})\n"
            "import metrics\n"
            "try:\n"
            f"    metrics.open_metrics({str(db_path)!r})\n"
            "except metrics.SessionLockError:\n"
            "    sys.exit(42)\n"
            "sys.exit(1)\n"
        )
        proc = subprocess.run([sys.executable, "-c", check_code], capture_output=True, timeout=10)
        assert proc.returncode == 42

    # 2. Real hard-kill test: child holds lock with active running run/step/call, then is killed forcibly.
    ready_tmp = tmp_path / "child_ready.tmp"
    ready_file = tmp_path / "child_ready.txt"
    crash_code = (
        "import os, pathlib, sys, time\n"
        f"sys.path.insert(0, {module_dir!r})\n"
        "import metrics\n"
        f"s = metrics.open_metrics({str(db_path)!r})\n"
        "rid = metrics.start_run(s.db, 'cli_mock', 'gpt-test-1', 'a')\n"
        "metrics.record_plan(s.db, rid, ('git_status', 'create_file'))\n"
        "cid = metrics.begin_call(s.db, rid, 1, 'git_status', 1)\n"
        f"pathlib.Path({str(ready_tmp)!r}).write_text(f'{{rid}},{{cid}}', encoding='utf-8')\n"
        f"os.replace({str(ready_tmp)!r}, {str(ready_file)!r})\n"
        "time.sleep(30)\n"
    )
    child = subprocess.Popen(
        [sys.executable, "-c", crash_code],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 5.0
        while not ready_file.exists() and time.monotonic() < deadline:
            assert child.poll() is None, "Child exited unexpectedly before signaling ready"
            time.sleep(0.02)
        assert ready_file.exists(), "Child did not signal ready within timeout"
        line = ready_file.read_text(encoding="utf-8").strip()
        assert "," in line
        crashed_run, crashed_call_str = line.split(",", 1)
        crashed_call = int(crashed_call_str)

        # While child is alive, parent cannot acquire the lock.
        with pytest.raises(SessionLockError):
            open_metrics(db_path)

        # Hard kill the child process so it never runs close().
        child.kill()
        child.wait(timeout=5)
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=5)

    # OS must release the file lock; on Windows kernel teardown after kill() can lag briefly.
    reopen_deadline = time.monotonic() + (2.0 if os.name == "nt" else 0.0)
    while True:
        try:
            session = open_metrics(db_path)
            break
        except SessionLockError:
            if os.name != "nt" or time.monotonic() >= reopen_deadline:
                raise
            time.sleep(0.05)

    with session:
        db = session.db
        assert db.execute("SELECT COUNT(*) FROM runs WHERE status = 'running'").fetchone()[0] == 0
        assert db.execute("SELECT COUNT(*) FROM steps WHERE status = 'running'").fetchone()[0] == 0
        assert db.execute("SELECT COUNT(*) FROM calls WHERE status = 'running'").fetchone()[0] == 0

        assert db.execute("SELECT status, reason FROM runs WHERE run_id = ?", (crashed_run,)).fetchone() == (
            "error",
            "interrupted",
        )
        assert db.execute(
            "SELECT seq, status, reason FROM steps WHERE run_id = ? ORDER BY seq", (crashed_run,)
        ).fetchall() == [
            (1, "error", "interrupted"),
            (2, "skipped", None),
        ]
        assert db.execute("SELECT status, reason FROM calls WHERE call_id = ?", (crashed_call,)).fetchone() == (
            "error",
            "interrupted",
        )


def test_t33_abort_run_rollback_busy_readonly_and_ctrl_c_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "abort.sqlite3"
    with open_metrics(db_path) as session:
        db = session.db
        run_id = start_run(db, "cli_mock", "gpt-test-1", "a")
        record_plan(db, run_id, ("read_text", "create_file"))
        call_id = begin_call(db, run_id, 1, "read_text", 1)

        # Simulate open uncommitted transaction when an unexpected exception hits top-level handler.
        db.execute("BEGIN IMMEDIATE")
        db.execute(
            "INSERT INTO blocks (run_id, seq, phase, policy_code, at_utc) VALUES (?, 1, 'execute', 'tmp', ?)",
            (run_id, utc_now()),
        )
        assert db.in_transaction

        abort_run(db, run_id, "error", duration_ms=99, reason="internal")
        assert not db.in_transaction
        assert db.execute("SELECT COUNT(*) FROM blocks WHERE run_id = ?", (run_id,)).fetchone()[0] == 0
        assert db.execute("SELECT status, reason FROM calls WHERE call_id = ?", (call_id,)).fetchone() == ("error", "internal")
        assert db.execute("SELECT seq, status, reason FROM steps WHERE run_id = ? ORDER BY seq", (run_id,)).fetchall() == [
            (1, "error", "internal"),
            (2, "skipped", None),
        ]
        assert db.execute("SELECT status, reason, duration_ms FROM runs WHERE run_id = ?", (run_id,)).fetchone() == (
            "error",
            "internal",
            99,
        )

        # Cancelled via abort_run (Ctrl+C).
        run_cancel = start_run(db, "cli_mock", "gpt-test-1", "a")
        record_plan(db, run_cancel, ("git_status", "api_status"))
        c_cancel = begin_call(db, run_cancel, 1, "git_status", 1)
        abort_run(db, run_cancel, "cancelled", duration_ms=55, reason=None)
        assert db.execute("SELECT status, reason FROM calls WHERE call_id = ?", (c_cancel,)).fetchone() == ("cancelled", None)
        assert db.execute("SELECT status, reason FROM runs WHERE run_id = ?", (run_cancel,)).fetchone() == ("cancelled", None)

        # _transaction rolls back cleanly even on non-sqlite errors like OverflowError.
        with pytest.raises(OverflowError):
            with metrics._transaction(db):
                raise OverflowError("simulated overflow")
        assert not db.in_transaction

    # KeyboardInterrupt during open_metrics must release the lock cleanly.
    def interrupt_recover(conn: sqlite3.Connection) -> int:
        raise KeyboardInterrupt()

    monkeypatch.setattr(metrics, "recover_stale_runs", interrupt_recover)
    with pytest.raises(KeyboardInterrupt):
        open_metrics(db_path)
    monkeypatch.undo()

    # Reopen works immediately after KeyboardInterrupt cleanup.
    with open_metrics(db_path) as session:
        assert session.db.execute("SELECT COUNT(*) FROM runs").fetchone()[0] == 2

    # Busy DB: another connection holds an EXCLUSIVE lock -> OperationalError without swallowing.
    blocker = sqlite3.connect(str(db_path), isolation_level=None)
    blocker.execute("BEGIN EXCLUSIVE")
    try:
        with pytest.raises(sqlite3.OperationalError):
            open_metrics(db_path)
    finally:
        blocker.execute("ROLLBACK")
        blocker.close()

    # Read-only DB file must reject writes cleanly and release lock.
    original_mode = stat.S_IMODE(db_path.stat().st_mode)
    db_path.chmod(stat.S_IREAD)
    try:
        with pytest.raises(sqlite3.OperationalError):
            open_metrics(db_path)
    finally:
        db_path.chmod(original_mode)


# Six operations, separate error run, and secret/raw data exclusion across DB, journal, and stdio.


def test_t34_t35_t26_all_six_ops_and_no_secret_or_raw_data_in_db(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    db_path = tmp_path / "six_ops.sqlite3"
    secret = "SECRET_MARKER_NEVER_STORE"
    fake_sha = "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678"
    fake_file = "confidential_report.txt"
    fake_commit_date = "2026-12-23T00:00:00Z"

    with open_metrics(db_path) as session:
        db = session.db
        run_id = start_run(
            db,
            "experiment_mock",
            "gpt-test-1",
            "a",
            case_id="c01",
            repeat_no=1,
            allowed_models={"gpt-test-1"},
        )

        # Reject untrusted/secret/raw markers passed to validated fields.
        for marker in (secret, fake_sha, fake_file, fake_commit_date):
            with pytest.raises(ValueError):
                start_run(db, "cli_mock", marker, "a", allowed_models={"gpt-test-1"})
            with pytest.raises(ValueError):
                finish_run(db, run_id, "error", duration_ms=10, reason=marker)
        with pytest.raises(ValueError):
            record_block(db, run_id, 1, "plan", secret)
        with pytest.raises(ValueError):
            record_block(db, run_id, 1, "plan", fake_file)

        # Run 1: clean happy-path across all six operations.
        all_six = ("git_status", "git_log", "list_files", "read_text", "create_file", "api_status")
        record_plan(db, run_id, all_six)

        gs = GitStatus(changed=2, untracked=1, bytes_out=44, exit_code=0, truncated=False)
        c1 = begin_call(db, run_id, 1, "git_status", 1)
        finish_call(
            db,
            c1,
            {
                "status": "ok",
                "reason": None,
                "duration_ms": 20,
                "http_class": None,
                "bytes_out": gs.bytes_out,
                "truncated": gs.truncated,
                "exit_code": gs.exit_code,
                "is_final": True,
            },
        )

        c2 = begin_call(db, run_id, 2, "git_log", 1)
        finish_call(
            db,
            c2,
            {
                "status": "ok",
                "reason": None,
                "duration_ms": 18,
                "http_class": None,
                "bytes_out": 260,
                "truncated": False,
                "exit_code": 0,
                "is_final": True,
            },
        )

        c3 = begin_call(db, run_id, 3, "list_files", 1)
        # list_files must reject non-null bytes_out.
        with pytest.raises(ValueError):
            finish_call(
                db,
                c3,
                {
                    "status": "ok",
                    "reason": None,
                    "duration_ms": 5,
                    "http_class": None,
                    "bytes_out": 12,
                    "truncated": False,
                    "exit_code": None,
                    "is_final": True,
                },
            )
        finish_call(
            db,
            c3,
            {
                "status": "ok",
                "reason": None,
                "duration_ms": 5,
                "http_class": None,
                "bytes_out": None,
                "truncated": False,
                "exit_code": None,
                "is_final": True,
            },
        )

        c4 = begin_call(db, run_id, 4, "read_text", 1)
        finish_call(
            db,
            c4,
            {
                "status": "ok",
                "reason": None,
                "duration_ms": 4,
                "http_class": None,
                "bytes_out": 256,
                "truncated": False,
                "exit_code": None,
                "is_final": True,
            },
        )

        c5 = begin_call(db, run_id, 5, "create_file", 1)
        finish_call(
            db,
            c5,
            {
                "status": "ok",
                "reason": None,
                "duration_ms": 6,
                "http_class": None,
                "bytes_out": 64,
                "truncated": False,
                "exit_code": None,
                "is_final": True,
            },
        )

        c6 = begin_call(db, run_id, 6, "api_status", 0)
        record_ipc_attempts(
            db,
            c6,
            [
                {
                    "attempt": 1,
                    "started_utc": utc_now(),
                    "duration_ms": 88,
                    "status": "ok",
                    "reason": None,
                    "http_class": "2xx",
                    "bytes_out": 92,
                    "truncated": False,
                }
            ],
            step_duration_ms=95,
            final_status="ok",
        )
        finish_run(db, run_id, "ok", duration_ms=200, reason=None)

        # Verify steps and calls for all six operations.
        recorded_ops = [
            row[0]
            for row in db.execute("SELECT op FROM steps WHERE run_id = ? ORDER BY seq", (run_id,)).fetchall()
        ]
        assert recorded_ops == list(all_six)
        call_rows = db.execute(
            "SELECT seq, kind, status, bytes_out, truncated, exit_code FROM calls WHERE run_id = ? ORDER BY seq",
            (run_id,),
        ).fetchall()
        assert call_rows == [
            (1, "git_status", "ok", 44, 0, 0),
            (2, "git_log", "ok", 260, 0, 0),
            (3, "list_files", "ok", None, 0, None),
            (4, "read_text", "ok", 256, 0, None),
            (5, "create_file", "ok", 64, 0, None),
            (6, "api_status", "ok", 92, 0, None),
        ]

        # Run 2: separate failing Git run (stop on first failure; step 2 becomes skipped).
        err_run = start_run(db, "cli_mock", "gpt-test-1", "a")
        record_plan(db, err_run, ("git_log", "create_file"))
        err = ToolError("limit", "Git output exceeded size limit", exit_code=128, bytes_out=131073, truncated=True)
        c_err = begin_call(db, err_run, 1, "git_log", 1)
        finish_call(
            db,
            c_err,
            {
                "status": "error",
                "reason": err.reason,
                "duration_ms": 35,
                "http_class": None,
                "bytes_out": err.bytes_out,
                "truncated": err.truncated,
                "exit_code": err.exit_code,
                "is_final": True,
            },
        )
        # Cannot finish failing run as ok (even with reason='preview').
        with pytest.raises(ValueError):
            finish_run(db, err_run, "ok", duration_ms=40)
        with pytest.raises(ValueError):
            finish_run(db, err_run, "ok", duration_ms=40, reason="preview")
        finish_run(db, err_run, "error", duration_ms=40, reason=err.reason)
        assert db.execute(
            "SELECT kind, status, reason, bytes_out, truncated, exit_code FROM calls WHERE call_id = ?",
            (c_err,),
        ).fetchone() == ("git_log", "error", "limit", 131073, 1, 128)
        assert db.execute("SELECT status, reason FROM steps WHERE run_id = ? AND seq = 2", (err_run,)).fetchone() == (
            "skipped",
            None,
        )

        # Inspect an active rollback journal file during a write transaction to verify no markers leak there.
        journal_bytes = b""
        db.execute("BEGIN IMMEDIATE")
        try:
            db.execute(
                "INSERT INTO blocks (run_id, seq, phase, policy_code, at_utc) VALUES (?, 1, 'execute', 'safe_code', ?)",
                (err_run, utc_now()),
            )
            journal_path = tmp_path / f"{db_path.name}-journal"
            if journal_path.exists():
                journal_bytes = journal_path.read_bytes()
        finally:
            db.execute("ROLLBACK")

    # Verify DB bytes, live rollback journal bytes, and stdout/stderr contain none of the sensitive markers.
    captured = capsys.readouterr()
    raw_bytes = db_path.read_bytes() + journal_bytes
    for marker in (secret, fake_sha, fake_file, fake_commit_date):
        assert marker.encode("utf-8") not in raw_bytes
        assert marker not in captured.out
        assert marker not in captured.err


def test_t31_t32_strict_validation_lifecycle_and_ipc_bounds(tmp_path: Path) -> None:
    db_path = tmp_path / "strict.sqlite3"
    with open_metrics(db_path) as session:
        db = session.db
        run_id = start_run(db, "cli_mock", "gpt-test-1", "a")

        # Reject invalid variants, modes, bools, negative or >64-bit numbers, invalid UTC, and 'skipped' on runs.
        with pytest.raises(ValueError):
            start_run(db, "invalid_mode", "gpt-test-1", "a")
        with pytest.raises(ValueError):
            start_run(db, "cli_mock", "gpt-test-1", "c")
        with pytest.raises(ValueError):
            finish_run(db, run_id, "skipped", duration_ms=10)
        with pytest.raises(ValueError):
            finish_run(db, run_id, "ok", duration_ms=True)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            finish_run(db, run_id, "ok", duration_ms=-1)
        with pytest.raises(ValueError):
            finish_run(db, run_id, "ok", duration_ms=1 << 63)
        with pytest.raises(ValueError):
            begin_call(db, run_id, None, "llm", 0, started_utc="2026-99-99T25:70:80Z")

        # LLM allows at most 1 attempt and leaves steps untouched (seq IS NULL).
        llm_id = begin_call(db, run_id, None, "llm", 0)
        attempt_row = {
            "attempt": 1,
            "started_utc": utc_now(),
            "duration_ms": 50,
            "status": "ok",
            "reason": None,
            "http_class": "2xx",
            "bytes_out": 100,
            "truncated": False,
        }
        # Cannot finish_run while llm call is still running.
        with pytest.raises(ValueError):
            finish_run(db, run_id, "ok", duration_ms=60)

        with pytest.raises(ValueError):
            record_ipc_attempts(
                db,
                llm_id,
                [attempt_row, {**attempt_row, "attempt": 2}],
                final_status="ok",
            )
        # Reject bool in usage token counts.
        with pytest.raises(ValueError):
            record_ipc_attempts(
                db,
                llm_id,
                [attempt_row],
                final_status="ok",
                usage={"actual_model": "gpt-test-1", "input_tokens": True, "output_tokens": 10, "provider_ms": None},
            )
        record_ipc_attempts(db, llm_id, [attempt_row], step_duration_ms=None, final_status="ok")
        assert db.execute("SELECT COUNT(*) FROM steps WHERE run_id = ?", (run_id,)).fetchone()[0] == 0

        # api_status allows at most 2 attempts and requires sequential numbering starting at 1.
        record_plan(db, run_id, ("api_status",))
        # Non-preview run cannot finish ok while steps are still pending.
        with pytest.raises(ValueError):
            finish_run(db, run_id, "ok", duration_ms=70)
        c_api = begin_call(db, run_id, 1, "api_status", 0)
        with pytest.raises(ValueError):
            record_ipc_attempts(db, c_api, [{**attempt_row, "attempt": 2}], final_status="ok")
        with pytest.raises(ValueError):
            record_ipc_attempts(
                db,
                c_api,
                [attempt_row, {**attempt_row, "attempt": 2}, {**attempt_row, "attempt": 3}],
                final_status="ok",
            )
        record_ipc_attempts(db, c_api, [attempt_row], step_duration_ms=55, final_status="ok")

        # Finish cleanly, then verify terminal run cannot be overwritten.
        finish_run(db, run_id, "ok", duration_ms=100)
        with pytest.raises(ValueError):
            finish_run(db, run_id, "error", duration_ms=110, reason="internal")


def test_state_directory_has_one_writer(tmp_path: Path) -> None:
    state = tmp_path / "state"
    state.mkdir()
    with open_metrics(state / "a.sqlite"):
        assert (state / ".metrics.lock").is_file()
        with pytest.raises(SessionLockError):
            open_metrics(state / "b.sqlite")
        assert not (state / "b.sqlite").exists()
    with open_metrics(state / "b.sqlite") as session:
        assert session.db.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION


def test_block_rejects_pending_step_with_active_call(tmp_path: Path) -> None:
    with open_metrics(tmp_path / "state.sqlite") as session:
        db = session.db
        run_id = start_run(db, "cli_mock", "test", "a")
        record_plan(db, run_id, ("git_status",))
        begin_call(db, run_id, 1, "git_status", 1)
        db.execute("UPDATE steps SET status = 'pending' WHERE run_id = ?", (run_id,))
        with pytest.raises(ValueError):
            record_block(db, run_id, 1, "execute", "protected_path")
        assert db.execute("SELECT status FROM steps").fetchone() == ("pending",)
        assert db.execute("SELECT COUNT(*) FROM blocks").fetchone() == (0,)


@pytest.mark.parametrize("status", ["ok", "error", "cancelled", "blocked", "skipped"])
def test_block_preserves_step_and_requires_running_run(tmp_path: Path, status: str) -> None:
    with open_metrics(tmp_path / "state.sqlite") as session:
        db = session.db
        run_id = start_run(db, "cli_mock", "test", "a")
        record_plan(db, run_id, ("list_files",))
        if status == "skipped":
            db.execute("UPDATE steps SET status = 'skipped' WHERE run_id = ?", (run_id,))
        else:
            call = begin_call(db, run_id, 1, "list_files", 1)
            with pytest.raises(ValueError):
                record_block(db, run_id, 1, "execute", "protected_path")
            reason = {"ok": None, "blocked": "refused", "error": "io", "cancelled": "interrupted"}[status]
            outcome = {"status": status, "reason": reason, "duration_ms": 5}
            if status == "error":
                outcome["bytes_out"] = ToolError("io", "Cannot scan workspace directory").bytes_out
            finish_call(db, call, outcome)

        query = "SELECT status, reason, duration_ms FROM steps WHERE run_id = ?"
        before = db.execute(query, (run_id,)).fetchone()
        assert before[0] == status
        if status == "blocked":
            assert record_block(db, run_id, 1, "execute", "protected_path") > 0
        else:
            with pytest.raises(ValueError):
                record_block(db, run_id, 1, "execute", "protected_path")
        assert db.execute(query, (run_id,)).fetchone() == before
        finish_run(db, run_id, "error", 10, reason="internal")
        with pytest.raises(ValueError):
            record_block(db, run_id, None, "plan", "protected_path")
        assert db.execute("SELECT COUNT(*) FROM blocks").fetchone()[0] == int(status == "blocked")


@pytest.mark.parametrize("mode", sorted(metrics.ALLOWED_MODES))
def test_preview_completion_requires_preview_or_experiment(tmp_path: Path, mode: str) -> None:
    with open_metrics(tmp_path / "metrics.sqlite") as session:
        db = session.db
        run_id = start_run(db, mode, "test", "a")
        record_plan(db, run_id, ("git_status",))
        if mode in {"cli_mock", "cli_live"}:
            with pytest.raises(ValueError):
                finish_run(db, run_id, "ok", 1, reason="preview")
            assert db.execute("SELECT status FROM steps").fetchone() == ("pending",)
        else:
            finish_run(db, run_id, "ok", 1, reason="preview")
            assert db.execute("SELECT status, reason FROM steps").fetchone() == ("skipped", "preview")

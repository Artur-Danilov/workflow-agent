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
    recover_stale_runs,
    start_run,
    utc_now,
)
from tools import GitStatus, ToolError


# --- T31: 3-step success, ordering, units, PK/FK conflicts, user_version, close on exception ---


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


def test_t31_pk_fk_partial_unique_schema_version_and_close_on_exception(tmp_path: Path) -> None:
    db_path = tmp_path / "constraints.sqlite3"
    with open_metrics(db_path) as session:
        db = session.db
        run_id = start_run(db, "preview_mock", "gpt-test-1", "a")
        record_plan(db, run_id, ("git_status",))

        # PK conflict on steps (duplicate record_plan for same run_id).
        with pytest.raises(sqlite3.IntegrityError):
            record_plan(db, run_id, ("git_status",))

        # FK conflict: call referencing non-existent step seq=9.
        with pytest.raises(sqlite3.IntegrityError):
            begin_call(db, run_id, 9, "git_status", 1)

        # Partial unique index for seq IS NULL: duplicate (run_id, attempt=1) for llm.
        llm1 = begin_call(db, run_id, None, "llm", 1)
        assert llm1 > 0
        with pytest.raises(sqlite3.IntegrityError):
            begin_call(db, run_id, None, "llm", 1)

        # Non-Git call must reject non-null exit_code.
        c_step = begin_call(db, run_id, 1, "git_status", 1)
        assert c_step > 0
        with pytest.raises(ValueError):
            finish_call(
                db,
                llm1,
                {
                    "status": "ok",
                    "reason": None,
                    "duration_ms": 10,
                    "http_class": "2xx",
                    "bytes_out": 10,
                    "truncated": False,
                    "exit_code": 0,
                    "is_final": True,
                },
            )

    # Context manager closes connection and releases lock even on exception.
    with pytest.raises(RuntimeError, match="boom"):
        with open_metrics(db_path) as session:
            db_ref = session.db
            raise RuntimeError("boom")
    with pytest.raises(sqlite3.ProgrammingError):
        db_ref.execute("SELECT 1")

    # Can reopen cleanly after exception (lock was released).
    with open_metrics(db_path) as session:
        assert session.db.execute("SELECT COUNT(*) FROM runs").fetchone()[0] == 1

    # Unknown user_version must fail without overwriting existing data.
    bad_ver_db = tmp_path / "future.sqlite3"
    raw = sqlite3.connect(str(bad_ver_db))
    raw.execute("CREATE TABLE keep_me (x INTEGER)")
    raw.execute("INSERT INTO keep_me VALUES (42)")
    raw.execute("PRAGMA user_version = 99")
    raw.commit()
    raw.close()

    with pytest.raises(SchemaVersionError):
        open_metrics(bad_ver_db)
    raw_check = sqlite3.connect(str(bad_ver_db))
    assert raw_check.execute("SELECT x FROM keep_me").fetchone() == (42,)
    raw_check.close()

    # Non-empty DB with user_version=0 must fail without overwriting.
    nonempty_v0 = tmp_path / "nonempty_v0.sqlite3"
    raw2 = sqlite3.connect(str(nonempty_v0))
    raw2.execute("CREATE TABLE custom (x TEXT)")
    raw2.commit()
    raw2.close()

    with pytest.raises(SchemaVersionError):
        open_metrics(nonempty_v0)


# --- T32: blocks before/during step, skips, GET retry without duplicates, IPC loss, missing usage ---


def test_t32_blocks_skips_get_retry_ipc_loss_and_missing_usage(tmp_path: Path) -> None:
    db_path = tmp_path / "t32.sqlite3"
    with open_metrics(db_path) as session:
        db = session.db

        # 1. Block before first step (during planning; seq not in steps yet, zero tool calls).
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
            usage=None,  # Missing usage is allowed; llm_usage stays empty.
        )
        assert db.execute("SELECT COUNT(*) FROM llm_usage WHERE call_id = ?", (llm_id,)).fetchone()[0] == 0

        block_id = record_block(db, r_block_plan, 3, "plan", "protected_path")
        assert block_id > 0
        finish_run(db, r_block_plan, "blocked", duration_ms=120, reason="policy")
        assert db.execute("SELECT COUNT(*) FROM calls WHERE run_id = ? AND seq IS NOT NULL", (r_block_plan,)).fetchone()[0] == 0

        # 2. GET retry (attempt 1 -> 429 error, attempt 2 -> 200 ok) without duplicates + block during step 2 + step 3 skipped.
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

        # Block during step 2 marks step 2 blocked; step 3 becomes skipped on finish_run.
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

        # 3. IPC loss leaves attempt=0 with reason='ipc_unknown'.
        r_ipc = start_run(db, "cli_live", "gpt-test-1", "a")
        record_plan(db, r_ipc, ("api_status", "create_file"))
        c_lost = begin_call(db, r_ipc, 1, "api_status", 0)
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


# --- T33: busy DB, read-only DB, second process lock, abort_run on unexpected exception, crash recovery ---


def test_t33_second_process_lock_and_crash_recovery(tmp_path: Path) -> None:
    db_path = tmp_path / "locked.sqlite3"
    with open_metrics(db_path) as session:
        # Spawn a second Python process trying to open the same state DB -> must fail with SessionLockError.
        code = (
            "import sys\n"
            f"sys.path.insert(0, {str(Path(metrics.__file__).parent)!r})\n"
            "import metrics\n"
            "try:\n"
            f"    metrics.open_metrics({str(db_path)!r})\n"
            "except metrics.SessionLockError:\n"
            "    sys.exit(42)\n"
            "sys.exit(1)\n"
        )
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, timeout=10)
        assert proc.returncode == 42

        # Simulate hard crash: leave a run, step 1, and call 1 in 'running', step 2 in 'pending'.
        db = session.db
        crashed_run = start_run(db, "cli_mock", "gpt-test-1", "a")
        record_plan(db, crashed_run, ("git_status", "create_file"))
        crashed_call = begin_call(db, crashed_run, 1, "git_status", 1)
        assert crashed_call > 0

    # Reopen after hard crash -> recover_stale_runs must close all running rows and skip pending steps.
    with open_metrics(db_path) as session:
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


def test_t33_abort_run_rollback_and_busy_and_readonly_db(tmp_path: Path) -> None:
    db_path = tmp_path / "abort.sqlite3"
    with open_metrics(db_path) as session:
        db = session.db
        run_id = start_run(db, "cli_mock", "gpt-test-1", "a")
        record_plan(db, run_id, ("read_text", "create_file"))
        call_id = begin_call(db, run_id, 1, "read_text", 1)

        # Simulate open uncommitted transaction when an unexpected exception hits top-level handler.
        db.execute("BEGIN IMMEDIATE")
        db.execute("INSERT INTO blocks (run_id, seq, phase, policy_code, at_utc) VALUES (?, 1, 'execute', 'tmp', ?)", (run_id, utc_now()))
        assert db.in_transaction

        abort_run(db, run_id, "error", duration_ms=99, reason="internal")
        assert not db.in_transaction
        # Rolled-back block must not exist; running call/step/run closed as error/internal; step 2 skipped.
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

        # Also test cancelled via abort_run (Ctrl+C).
        run_cancel = start_run(db, "cli_mock", "gpt-test-1", "a")
        record_plan(db, run_cancel, ("git_status", "api_status"))
        c_cancel = begin_call(db, run_cancel, 1, "git_status", 1)
        abort_run(db, run_cancel, "cancelled", duration_ms=55, reason=None)
        assert db.execute("SELECT status, reason FROM calls WHERE call_id = ?", (c_cancel,)).fetchone() == ("cancelled", None)
        assert db.execute("SELECT status, reason FROM runs WHERE run_id = ?", (run_cancel,)).fetchone() == ("cancelled", None)

    # Busy DB: another connection holds an EXCLUSIVE lock -> write raises OperationalError without swallowing.
    blocker = sqlite3.connect(str(db_path), isolation_level=None)
    blocker.execute("BEGIN EXCLUSIVE")
    try:
        with open_metrics(db_path) as session:
            # busy_timeout=1000ms will fail while blocker holds EXCLUSIVE lock (wait: open_metrics calls recover_stale_runs).
            pass
    except sqlite3.OperationalError:
        pass
    else:
        pytest.fail("Expected OperationalError when DB is locked exclusively")
    finally:
        blocker.execute("ROLLBACK")
        blocker.close()

    # Read-only DB file must reject writes cleanly and release lock.
    db_path.chmod(stat.S_IREAD)
    try:
        with pytest.raises(sqlite3.OperationalError):
            open_metrics(db_path)
    finally:
        db_path.chmod(stat.S_IREAD | stat.S_IWRITE)


# --- T34, T35, T26: six operations, secret marker exclusion, Git metadata without stream text ---


def test_t34_t35_t26_all_six_ops_and_no_secret_or_raw_data_in_db(tmp_path: Path) -> None:
    db_path = tmp_path / "t35.sqlite3"
    secret = "SECRET_MARKER_T34_NEVER_STORE"
    fake_sha = "a" * 40
    fake_file = "confidential_report.txt"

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

        # Reject untrusted/secret strings in reason, policy_code, model, variant, case_id.
        with pytest.raises(ValueError):
            start_run(db, "cli_mock", secret, "a", allowed_models={"gpt-test-1"})
        with pytest.raises(ValueError):
            record_block(db, run_id, 1, "plan", secret)
        with pytest.raises(ValueError):
            finish_run(db, run_id, "error", duration_ms=10, reason=secret)  # type: ignore[arg-type]

        # Record all six operations.
        all_six = ("git_status", "git_log", "list_files", "read_text", "create_file", "api_status")
        record_plan(db, run_id, all_six)

        # 1. git_status success metadata (from GitStatus dataclass, no file names).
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

        # 2. git_log error metadata (from ToolError with limit/truncated, secret never passed or stored).
        err = ToolError("limit", "Git output exceeded size limit", exit_code=128, bytes_out=131073, truncated=True)
        c2 = begin_call(db, run_id, 2, "git_log", 1)
        finish_call(
            db,
            c2,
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

        # 3. list_files (bytes_out=NULL, exit_code=NULL).
        c3 = begin_call(db, run_id, 3, "list_files", 1)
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

        # 4. read_text (UTF-8 byte count, no file name or content).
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

        # 5. create_file (written UTF-8 bytes, no file name or content).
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

        # 6. api_status via IPC.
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

        # Verify all 6 operations recorded with exact Git metadata.
        recorded_ops = [
            row[0]
            for row in db.execute("SELECT op FROM steps WHERE run_id = ? ORDER BY seq", (run_id,)).fetchall()
        ]
        assert recorded_ops == list(all_six)
        git_rows = db.execute(
            "SELECT kind, bytes_out, truncated, exit_code FROM calls WHERE run_id = ? AND kind LIKE 'git_%' ORDER BY seq",
            (run_id,),
        ).fetchall()
        assert git_rows == [
            ("git_status", 44, 0, 0),
            ("git_log", 131073, 1, 128),
        ]

    # Raw SQLite file bytes must contain zero secrets, file names, or commit SHAs.
    raw_bytes = db_path.read_bytes()
    assert secret.encode("utf-8") not in raw_bytes
    assert fake_sha.encode("utf-8") not in raw_bytes
    assert fake_file.encode("utf-8") not in raw_bytes


def test_t31_t32_strict_validation_and_ipc_bounds(tmp_path: Path) -> None:
    db_path = tmp_path / "strict.sqlite3"
    with open_metrics(db_path) as session:
        db = session.db
        run_id = start_run(db, "cli_mock", "gpt-test-1", "a")

        # Reject invalid variants, modes, bools, negative numbers, and 'skipped' on runs.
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
        with pytest.raises(ValueError):
            record_ipc_attempts(
                db,
                llm_id,
                [attempt_row, {**attempt_row, "attempt": 2}],
                final_status="ok",
            )
        record_ipc_attempts(db, llm_id, [attempt_row], step_duration_ms=None, final_status="ok")
        assert db.execute("SELECT COUNT(*) FROM steps WHERE run_id = ?", (run_id,)).fetchone()[0] == 0

        # api_status allows at most 2 attempts and requires sequential attempt numbering starting at 1.
        record_plan(db, run_id, ("api_status",))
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

        # Reject bool in usage token counts.
        llm2 = begin_call(db, run_id, None, "llm", 2)
        with pytest.raises(ValueError):
            finish_call(
                db,
                llm2,
                {
                    "status": "ok",
                    "reason": None,
                    "duration_ms": 10,
                    "http_class": "2xx",
                    "bytes_out": 50,
                    "truncated": False,
                    "exit_code": None,
                    "is_final": True,
                },
                usage={"actual_model": "gpt-test-1", "input_tokens": True, "output_tokens": 10, "provider_ms": None},
            )
        finish_run(db, run_id, "ok", duration_ms=100)


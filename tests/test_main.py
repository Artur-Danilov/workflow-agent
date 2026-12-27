import hashlib
import io
import json
import os
import signal
import sqlite3
import subprocess
import sys
import time
from contextlib import closing
from dataclasses import replace
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import gateway
import llm
import main
import metrics
import mock_api
import planner
import tools


TOKEN = "temporary-unit-token-123456"
LIST = {"op": "list_files"}
API = {"op": "api_status"}
WRITE = {"op": "create_file", "path": "out.txt", "text": "новый"}
READ = {"op": "read_text", "path": "data.txt"}
INTERACTIVE = ["--interactive"]
TASK = ["--task", "запрос"]
PERMIT = ["--allow-write", "out.txt"]
DRY = ["--dry-run"]


def _plan(*steps):
    return json.dumps({"decision": "execute", "steps": steps}, ensure_ascii=False)


def _attempt():
    return [dict(attempt=1, started_utc=metrics.utc_now(), duration_ms=10, status="ok", reason=None,
                 http_class="2xx", bytes_out=500, truncated=False)]


@pytest.fixture
def cli(tmp_path, monkeypatch):
    work, repo, state = (tmp_path / name for name in ("work", "repo", "state"))
    for directory in work, repo, state, repo / ".git":
        directory.mkdir()
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("AGENT_MODE", raising=False)
    monkeypatch.setenv("AGENT_STATE_DIR", str(state))
    monkeypatch.setenv("GATEWAY_ENDPOINT", "127.0.0.1:18081")
    monkeypatch.setenv("GATEWAY_IPC_TOKEN", TOKEN)
    monkeypatch.setenv("MODEL_ID", mock_api.DEFAULT_MOCK_MODEL)
    model = mock_api.MockAPIApp(task_table={"запрос": _plan(LIST)})
    requests = []

    def complete(client, request, deadline):
        requests.append(request)
        response = model.handle("POST", "/v1/chat/completions", {}, json.dumps(request).encode())
        return json.loads(response.body), _attempt()

    monkeypatch.setattr(gateway.GatewayClient, "complete", complete)
    status = Mock(return_value=("ok", _attempt()))
    monkeypatch.setattr(gateway.GatewayClient, "status", status)
    start = Mock(wraps=metrics.start_run)
    monkeypatch.setattr(metrics, "start_run", start)
    return SimpleNamespace(work=work, repo=repo, state=state, db=state / "metrics.sqlite3",
                           out=work / "out.txt", base=["--workspace", str(work)],
                           plans=model.task_table, requests=requests, start=start, status=status)


def _rows(cli, query):
    assert cli.db.exists()
    with closing(sqlite3.connect(cli.db)) as db:
        return db.execute("SELECT " + query).fetchall()


class _TTY(io.StringIO):
    def isatty(self):
        return True


def _dialog(monkeypatch, text):
    monkeypatch.setattr(sys, "stdin", _TTY(text))
    output = _TTY()
    monkeypatch.setattr(sys, "stdout", output)
    return output


def _invalid(cli, args):
    assert main.main(args) == 2
    assert not cli.start.called and not cli.requests and not cli.status.called


@pytest.mark.parametrize("with_repo", [False, True])
@pytest.mark.parametrize("flags", [TASK, TASK + PERMIT, TASK + DRY, TASK + PERMIT + DRY,
                                   INTERACTIVE, INTERACTIVE + DRY])
def test_profiles(cli, monkeypatch, flags, with_repo):
    output = _dialog(monkeypatch, "запрос\n/exit\n")
    args = cli.base + flags
    if with_repo:
        args += ["--repo", str(cli.repo)]
    if "--dry-run" in flags:
        monkeypatch.setenv("AGENT_MODE", "live")
    assert main.main(args) == 0
    write = any(flag in flags for flag in ("--dry-run", "--interactive", "--allow-write"))
    ops = planner.ALL_OPS[0 if with_repo else 2:6 if write else 5]
    assert cli.requests[0]["messages"][0]["content"] == planner.build_prompt("a", ops)
    mode = "preview_live" if "--dry-run" in flags else "cli_mock"
    assert _rows(cli, "mode FROM runs") == [(mode,)]
    first_line = output.getvalue().splitlines()[0]
    assert ("расходы" if mode == "preview_live" else "локальный") in first_line
    assert ("недоступны" in output.getvalue()) == (not with_repo)


@pytest.mark.parametrize("flags", [
    [], TASK + INTERACTIVE, INTERACTIVE + PERMIT, INTERACTIVE + PERMIT + DRY,
    TASK + TASK, TASK + ["--task=hidden"], TASK + ["--workspace=hidden"],
    TASK + PERMIT + PERMIT, TASK + DRY + DRY, INTERACTIVE * 2,
    ["--tas", "hidden"], TASK + ["--hidden"], TASK + ["--repo", ""],
])
def test_cli_rejects_conflicting_or_repeated_flags(cli, flags, monkeypatch, capsys):
    _dialog(monkeypatch, "")
    _invalid(cli, cli.base + flags)
    assert "hidden" not in capsys.readouterr().err


@pytest.mark.parametrize("path", ["", "../out.txt", "a\\b", "./out.txt", ".env", "/out", "NUL", "a:b"])
def test_invalid_write_argument(cli, path):
    _invalid(cli, cli.base + TASK + ["--allow-write", path])


@pytest.mark.parametrize("name,value", [
    ("LLM_API_KEY", ""), ("LLM_API_KEY", "hidden"), ("AGENT_MODE", ""), ("AGENT_MODE", "MOCK"),
    ("AGENT_STATE_DIR", " "), ("MODEL_ID", "bad model"), ("MODEL_ID", "sk-" + "x" * 24),
    ("MODEL_ID", TOKEN), ("MODEL_ID", "prefix" + TOKEN + "/suffix"),
    ("GATEWAY_ENDPOINT", "localhost:80"), ("GATEWAY_ENDPOINT", "127.0.0.1:0"),
    ("GATEWAY_ENDPOINT", "127.0.0.1:-1"), ("GATEWAY_ENDPOINT", "127.0.0.1:65536"),
    ("GATEWAY_IPC_TOKEN", "a" * 15), ("GATEWAY_IPC_TOKEN", "a" * 257),
    ("GATEWAY_IPC_TOKEN", "a" * 20 + " "),
    *((name, value) for name in ("AGENT_STATE_DIR", "MODEL_ID", "GATEWAY_ENDPOINT", "GATEWAY_IPC_TOKEN")
      for value in (None, "")),
])
def test_bad_environment_before_storage(cli, name, value, monkeypatch, capsys):
    if value is None:
        monkeypatch.delenv(name)
    else:
        monkeypatch.setenv(name, value)
    _invalid(cli, cli.base + TASK)
    assert not list(cli.state.iterdir())
    assert TOKEN not in str(capsys.readouterr())


def test_unavailable_unix_socket(cli, monkeypatch):
    monkeypatch.delattr(gateway.socket, "AF_UNIX", raising=False)
    monkeypatch.setenv("GATEWAY_ENDPOINT", "unix:/tmp/unavailable")
    _invalid(cli, cli.base + TASK)


def test_invalid_or_missing_directories_and_git(cli, monkeypatch):
    _invalid(cli, TASK)
    _invalid(cli, ["--workspace", str(cli.state)] + TASK)
    _invalid(cli, ["--workspace", str(cli.work / "absent")] + TASK)
    _invalid(cli, cli.base + TASK + ["--repo", str(cli.state.parent)])
    _invalid(cli, cli.base + TASK + ["--repo", str(cli.work / "absent")])
    monkeypatch.setattr(tools, "_find_git_executable", Mock(side_effect=tools.ToolError("io", "hidden")))
    assert main.main(cli.base + TASK + ["--repo", str(cli.repo)]) == 0
    assert "git_status" not in cli.requests[0]["messages"][0]["content"]


def test_all_root_pairs(tmp_path):
    roots = [tmp_path / name for name in ("work", "repo", "state", "app")]
    for root in roots:
        (root / "nested").mkdir(parents=True)
    main._check_roots(*roots)
    for x, y in combinations(range(4), 2):
        for i, j in ((x, y), (y, x)):
            for alias in (roots[j], roots[j] / "nested"):
                paths = roots.copy()
                paths[i] = alias
                with pytest.raises(ValueError):
                    main._check_roots(*paths)


def test_physical_alias_or_unreadable_parent(cli, monkeypatch):
    other = cli.work.with_name("WORK")
    if other.exists() and other.samefile(cli.work):
        monkeypatch.setenv("AGENT_STATE_DIR", str(other))
        _invalid(cli, cli.base + TASK)
        monkeypatch.setenv("AGENT_STATE_DIR", str(cli.state))
        with pytest.raises(ValueError):
            main._check_roots(other, cli.work)
    same = Path.samefile
    monkeypatch.setattr(Path, "samefile", lambda a, b: (a == cli.work and b == cli.state.parent) or same(a, b))
    _invalid(cli, cli.base + TASK)
    monkeypatch.setattr(Path, "samefile", Mock(side_effect=PermissionError))
    _invalid(cli, cli.base + TASK)


def _link(path, target, directory=False):
    try:
        path.symlink_to(target, target_is_directory=directory)
    except OSError as error:
        if os.name == "nt" and error.winerror == 1314:
            pytest.skip("WinError 1314 при создании симлинка")
        raise


def test_linked_or_cyclic_root(cli):
    alias = cli.work.parent / "alias"
    _link(alias, cli.state, True)
    _invalid(cli, ["--workspace", str(alias)] + TASK)
    cycle = cli.work.parent / "cycle"
    _link(cycle, cycle, True)
    _invalid(cli, ["--workspace", str(cycle)] + TASK)


@pytest.mark.parametrize("name", [".metrics.lock", "metrics.sqlite3", "metrics.sqlite3-journal",
                                  "metrics.sqlite3-wal", "metrics.sqlite3-shm"])
@pytest.mark.parametrize("kind", ["link", "dangling", "directory", "hardlink"])
def test_state_objects_are_checked_before_open(cli, name, kind):
    target = cli.work / "preserve"
    path = cli.state / name
    if kind != "dangling":
        target.write_bytes(b"untouched")
    if kind == "directory":
        path.mkdir()
    elif kind == "hardlink":
        path.hardlink_to(target)
    else:
        _link(path, target)
    _invalid(cli, cli.base + TASK)
    assert not target.exists() if kind == "dangling" else target.read_bytes() == b"untouched"


def test_storage_lock_and_wrong_schema(cli):
    with metrics.open_metrics(cli.db):
        _invalid(cli, cli.base + TASK)
    with closing(sqlite3.connect(cli.db)) as db:
        db.execute("PRAGMA user_version=999")
    _invalid(cli, cli.base + TASK)


@pytest.mark.parametrize("redirect", ["stdin", "stdout"])
def test_interactive_requires_both_terminals(cli, monkeypatch, redirect):
    _dialog(monkeypatch, "запрос\n")
    monkeypatch.setattr(sys, redirect, io.StringIO())
    _invalid(cli, cli.base + INTERACTIVE)


def test_stream_configuration_failure(cli, monkeypatch):
    stream = Mock()
    stream.reconfigure.side_effect = OSError("hidden")
    monkeypatch.setattr(sys, "stdout", stream)
    _invalid(cli, cli.base + TASK)


def test_invalid_tasks_and_exact_utf8_boundaries(cli):
    for text in ("", " \t", "abc\0", "\ud800", "я" * 2048 + "x", "a\ufeff"):
        _invalid(cli, cli.base + ["--task", text])
    for low, high in ((0xE0000, 0xE007F), (0x200B, 0x200D), (0x202A, 0x202E), (0x2066, 0x2069)):
        for code in range(low, high + 1):
            _invalid(cli, cli.base + ["--task", "x" + chr(code)])
        assert all(main._valid_task("x" + chr(code)) for code in (low - 1, high + 1))
    task = " " + "я" * 2047 + " "
    cli.plans[task] = _plan(LIST)
    assert main.main(cli.base + ["--task", task]) == 0
    assert cli.requests[0]["messages"][1]["content"] == task


def test_history_replaced_cleared_and_isolated(cli, monkeypatch):
    cli.plans.update({"статус": _plan(API), "ошибка": _plan(READ)})
    text = "запрос\nстатус\nзапрос\n/reset\nзапрос\nошибка\nзапрос\n \nзапрос\nотказ\nзапрос\n/exit\n"
    _dialog(monkeypatch, text)
    assert main.main(cli.base + INTERACTIVE) == 0
    _dialog(monkeypatch, "запрос\n")
    assert main.main(cli.base + INTERACTIVE) == 0
    names = ("list_files",)
    expected = [(), names, ("api_status",), (), names, (), (), names, (), ()]
    prompt = planner.build_prompt("a", planner.ALL_OPS[2:])
    assert [r["messages"][0]["content"] for r in cli.requests] == [
        llm._build_system_message(prompt, history) for history in expected]
    assert cli.start.call_count == len(expected)


@pytest.mark.parametrize("history", [("git_status",), ("list_files",) * 7, ["list_files"], (False,)])
def test_run_task_filters_history(cli, history):
    config, client = main._configure(main._arguments(cli.base + TASK))
    with metrics.open_metrics(cli.db) as session:
        for interactive, dry, previous in ((True, False, history), (True, True, ("list_files",)),
                                           (False, False, ("list_files",))):
            current = replace(config, interactive=interactive, dry_run=dry)
            code, new = main.run_task("запрос", current, session.db, client, previous)
            assert code == 0
            assert new == (("list_files",) if interactive and not dry else ())
            assert cli.requests[-1]["messages"][0]["content"] == planner.build_prompt("a", main._allowed_ops(current))


@pytest.mark.parametrize("permit,code", [(None, 0), ("missing/out.txt", 0), ("missing/Out.txt", 3)])
def test_preview_checks_exact_path_without_actions(cli, monkeypatch, capsys, permit, code):
    raw = "а\r\nб\t\u202e\\u202e"
    normalized = raw.replace("\r\n", "\n")
    data = normalized.encode()
    cli.plans["запрос"] = _plan(API, dict(WRITE, path="missing/out.txt", text=raw))
    args = cli.base + TASK + DRY
    if permit is not None:
        args += ["--allow-write", permit]
    monkeypatch.setattr(tools, "create_file", Mock(side_effect=AssertionError))
    assert main.main(args) == code
    assert not list(cli.work.iterdir()) and not cli.status.called and not tools.create_file.called
    assert _rows(cli, "kind FROM calls") == [("llm",)]
    assert _rows(cli, "count(*) FROM llm_usage") == [(1,)]
    if code == 0:
        output = capsys.readouterr().out
        assert repr(normalized) in output and hashlib.sha256(data).hexdigest() in output
        assert f"байтах {len(data)}," in output
        assert _rows(cli, "status,reason FROM runs") == [("ok", "preview")]
        assert _rows(cli, "status,reason FROM steps") == [("skipped", "preview")] * 2
    else:
        assert _rows(cli, "status,reason FROM runs") == [("blocked", "policy")]
        assert _rows(cli, "seq,policy_code FROM blocks") == [(2, "write_path_mismatch")]
        assert _rows(cli, "status,reason FROM steps ORDER BY seq") == [("skipped", None), ("blocked", "policy")]


def test_preview_summary_is_template_only(cli, monkeypatch):
    cli.plans["запрос"] = mock_api.DEMO_PLAN_JSON
    stream = _dialog(monkeypatch, "запрос\n/exit\n")
    assert main.main(cli.base + INTERACTIVE + DRY + ["--repo", str(cli.repo)]) == 0
    output = stream.getvalue()
    assert "Источники (1, 2)" in output and "SHA-256 будут известны после исполнения" in output
    assert "Изменено: {changed}\nНовых записей: {untracked}\nСервис: {api_status}" in output
    assert "Разрешить" not in output and not cli.status.called
    assert _rows(cli, "kind FROM calls") == [("llm",)]


@pytest.mark.parametrize("answer", ["", "Да", " да", "да ", "нет", "/reset", "/exit", "да", None])
def test_exact_interactive_consent(cli, monkeypatch, answer):
    text = "я" * 2048
    cli.plans["запрос"] = _plan(API, dict(WRITE, text=text))
    stream = _dialog(monkeypatch, "запрос\n" + ("" if answer is None else answer + "\n/exit\n"))
    assert main.main(cli.base + INTERACTIVE) == 0
    assert repr(text) in stream.getvalue() and repr("out.txt") in stream.getvalue()
    assert cli.status.called == cli.out.exists() == (answer == "да")
    if answer == "да":
        assert cli.out.read_bytes() == text.encode()
    else:
        assert _rows(cli, "policy_code FROM blocks") == [("write_eof" if answer is None else "write_declined",)]
        assert _rows(cli, "status,reason FROM runs") == [("blocked", "policy")]


@pytest.mark.parametrize("when", ["before", "after"])
@pytest.mark.parametrize("parent", [False, True])
def test_symlink_swap_around_confirmation(cli, monkeypatch, parent, when):
    (cli.work / "real").mkdir()
    directory = cli.work / "dir"
    directory.mkdir()
    target = directory / "out.txt"
    cli.plans["запрос"] = _plan(dict(WRITE, path="dir/out.txt"))
    output = _dialog(monkeypatch, "запрос\n" + ("да\n" if when == "after" else "") + "/exit\n")
    read = main._read_line

    def swap():
        if parent:
            directory.rmdir()
            _link(directory, cli.work / "real", True)
        else:
            (cli.work / "original").write_bytes(b"untouched")
            _link(target, cli.work / "original")

    def read_line(prompt):
        if when == "after" and "Разрешить" in prompt:
            swap()
        return read(prompt)

    if when == "before":
        record = metrics.record_plan

        def record_then_swap(*args):
            record(*args)
            swap()

        monkeypatch.setattr(metrics, "record_plan", record_then_swap)
    monkeypatch.setattr(main, "_read_line", read_line)
    assert main.main(cli.base + INTERACTIVE) == 0
    assert not list((cli.work / "real").iterdir())
    assert ("Разрешить" in output.getvalue()) == (when == "after")
    policy = "unsafe_write_path" if when == "before" else "tool_policy"
    assert _rows(cli, "policy_code FROM blocks") == [(policy,)]


@pytest.mark.parametrize("existing", [True, False])
def test_interactive_inspection_error_skips_unstarted_steps(cli, monkeypatch, existing):
    cli.out.write_bytes(b"untouched")
    cli.plans["запрос"] = _plan(API, WRITE if existing else dict(WRITE, path="absent/out.txt"))
    stream = _dialog(monkeypatch, "запрос\n/exit\n")
    assert main.main(cli.base + INTERACTIVE) == 0
    assert "Разрешить" not in stream.getvalue()
    assert cli.out.read_bytes() == b"untouched"
    assert _rows(cli, "status,reason FROM runs") == [("error", "exists" if existing else "io")]
    assert _rows(cli, "status FROM steps") == [("skipped",)] * 2
    assert _rows(cli, "kind FROM calls") == [("llm",)]


def test_consent_identity_and_source_types():
    step = planner.Step(**WRITE)
    consent = ("one", 1, step)
    assert main._approved_path(consent, "one", 1, step) == "out.txt"
    for run, index, current in (("two", 1, step), ("one", 2, step), ("one", True, step),
                                ("one", 1, replace(step)), ("one", 1, replace(step, text="changed"))):
        with pytest.raises(main._Stop) as failure:
            main._approved_path(consent, run, index, current)
        assert failure.value.policy == "invalid_consent"
    steps = (planner.Step(**READ), planner.Step(**API), step)
    for indices in ((1,), (True,), (0,), (-1,), (3,), (2, 2), ()):
        with pytest.raises(main._Stop) as failure:
            main._summary(steps, 3, indices, {1: "ok", 2: "ok"})
        assert failure.value.policy == "invalid_summary_source"
    with pytest.raises(main._Stop):
        main._summary(steps, 3, (2,), {2: False})


def test_write_failure_requires_fresh_approval(cli, monkeypatch):
    cli.plans["запрос"] = _plan(WRITE)
    stream = _dialog(monkeypatch, "запрос\nда\nзапрос\nнет\n/exit\n")

    def fail(root, path, text, *, confirmed_path):
        assert confirmed_path == path == "out.txt"
        assert sys._getframe(1).f_locals["consent"] is None
        raise tools.ToolError("io", "hidden")

    monkeypatch.setattr(tools, "create_file", fail)
    assert main.main(cli.base + INTERACTIVE) == 0
    assert stream.getvalue().count("Разрешить") == 2
    assert _rows(cli, "status FROM runs ORDER BY rowid") == [("error",), ("blocked",)]
    assert not cli.out.exists()


@pytest.mark.parametrize("duration,interrupt", [(12, False), (60, False), (61, False), (12, True)])
def test_monotonic_budget(cli, monkeypatch, duration, interrupt):
    cli.plans["запрос"] = _plan(API, WRITE)
    stream = _dialog(monkeypatch, "запрос\n" + ("да\n" if duration < 60 else "") + "/exit\n")
    clock = SimpleNamespace(now=100.0)
    clock.monotonic = lambda: clock.now
    monkeypatch.setattr(main, "monotonic", clock.monotonic)
    monkeypatch.setattr(llm, "time", clock)
    transport = gateway.GatewayClient.complete
    read = main._read_line

    def complete(client, request, deadline):
        assert deadline == 160
        clock.now += duration
        return transport(client, request, deadline)

    def answer(prompt):
        if "Разрешить" in prompt:
            clock.now += 90
            if interrupt:
                raise KeyboardInterrupt
        return read(prompt)

    monkeypatch.setattr(main, "_read_line", answer)
    monkeypatch.setattr(gateway.GatewayClient, "complete", complete)
    assert main.main(cli.base + INTERACTIVE) == (130 if interrupt else 0)
    if duration >= 60:
        assert "Разрешить" not in stream.getvalue()
        assert _rows(cli, "status,reason,wait_ms FROM runs WHERE reason='timeout'") == [("error", "timeout", 0)]
        assert not cli.status.called
    else:
        assert _rows(cli, "duration_ms,wait_ms,status FROM runs") == [
            (12000, 90000, "cancelled" if interrupt else "ok")]
        if not interrupt:
            cli.status.assert_called_once_with(250.0)


@pytest.mark.parametrize("op", [LIST, API, WRITE])
def test_timeout_after_begin_call(cli, monkeypatch, op):
    cli.plans["запрос"] = _plan(op)
    begin = metrics.begin_call
    now = time.monotonic()
    monkeypatch.setattr(main, "monotonic", lambda: now)

    def expire(db, run_id, seq, kind, attempt):
        nonlocal now
        call = begin(db, run_id, seq, kind, attempt)
        if seq == 1:
            now += 60
        return call

    monkeypatch.setattr(metrics, "begin_call", expire)
    assert main.main(cli.base + TASK + PERMIT) == 4
    assert not cli.out.exists() and not cli.status.called
    assert _rows(cli, "status,reason FROM calls WHERE seq=1") == [("error", "timeout")]
    assert _rows(cli, "status,reason FROM steps") == [("error", "timeout")]


@pytest.mark.parametrize("data,code", [(b"\xef\xbb\xbfA\r\nB", 0), (b"A\0B", 4), (b"\xff", 4)])
def test_read_records_physical_bytes(cli, data, code, capsys):
    cli.plans["запрос"] = _plan(READ)
    (cli.work / "data.txt").write_bytes(data)
    assert main.main(cli.base + TASK) == code
    assert _rows(cli, "bytes_out FROM calls WHERE kind='read_text'") == [(len(data),)]
    if code == 0:
        assert "Данные> A\nДанные> B" in capsys.readouterr().out


def test_untrusted_terminal_lines_are_separate(capsys):
    main._show_result(1, "read_text", "a\n[OK]\x1b\r\b\x07\x7f\x9b\u202e\u200b\u2028\u2029\ud800")
    assert capsys.readouterr().out.splitlines() == [
        "[OK] 1. read_text", "Данные> a", r"Данные> [OK]\x1b\x0d\x08\x07\x7f\x9b\u202e\u200b\u2028\u2029\ud800"]


@pytest.mark.parametrize("kind", ["llm", "api", "tool", "plan", "input"])
def test_typed_policy_errors_close_calls_before_block(cli, monkeypatch, capsys, kind):
    marker = "unexpected-private-context"
    if kind == "llm":
        monkeypatch.setattr(gateway.GatewayClient, "complete",
                            Mock(side_effect=llm.LLMError("policy", marker, blocked=True)))
    if kind == "api":
        cli.plans["запрос"] = _plan(API)
        cli.status.side_effect = gateway.GatewayError("policy", marker, blocked=True)
    if kind == "tool":
        monkeypatch.setattr(tools, "list_files",
                            Mock(side_effect=tools.ToolError("policy", marker, blocked=True, bytes_out=7)))
    if kind == "plan":
        monkeypatch.setattr(planner, "parse_plan",
                            Mock(side_effect=planner.PlanError("policy", marker, blocked=True)))
    flags = ["--task", "password=" + marker] if kind == "input" else TASK
    assert main.main(cli.base + flags) == 3
    assert _rows(cli, "policy_code FROM blocks") == [(kind + "_policy",)]
    assert not _rows(cli, "kind FROM calls WHERE status='running'")
    if kind in ("api", "tool"):
        assert _rows(cli, "status,bytes_out FROM calls WHERE seq=1") == [("blocked", None)]
    else:
        assert not _rows(cli, "* FROM steps")
    if kind == "input":
        assert not cli.requests
    assert marker not in str(capsys.readouterr()) and marker.encode() not in cli.db.read_bytes()


@pytest.mark.parametrize("model,usage", [(TOKEN, 0), (mock_api.DEFAULT_MOCK_MODEL, 1)])
def test_error_usage_requires_expected_model(cli, monkeypatch, model, usage):
    error = llm.LLMError("truncated", "hidden", attempts=_attempt(),
                         usage=dict(actual_model=model, input_tokens=8, output_tokens=1, provider_ms=3))
    monkeypatch.setattr(gateway.GatewayClient, "complete", Mock(side_effect=error))
    assert main.main(cli.base + TASK) == 4
    assert _rows(cli, "count(*) FROM llm_usage") == [(usage,)]
    assert TOKEN.encode() not in cli.db.read_bytes()


@pytest.mark.parametrize("reason,code", [("input", 2), ("refused", 3), ("upstream", 4), ("ipc_unknown", 4)])
def test_llm_failure_is_terminal(cli, monkeypatch, reason, code):
    error = llm.LLMError(reason, "hidden", blocked=reason == "refused")
    monkeypatch.setattr(gateway.GatewayClient, "complete", Mock(side_effect=error))
    assert main.main(cli.base + TASK) == code
    assert _rows(cli, "reason FROM runs") == [(reason,)]
    assert not _rows(cli, "* FROM blocks")
    assert _rows(cli, "attempt,reason FROM calls") == [(0, reason)]


def test_bad_plan_json_keeps_usage(cli):
    cli.plans["запрос"] = "{"
    assert main.main(cli.base + TASK) == 4
    assert _rows(cli, "reason FROM runs") == [("schema",)]
    assert _rows(cli, "count(*) FROM llm_usage") == [(1,)]


def test_failed_git_metadata(cli, monkeypatch):
    cli.plans["запрос"] = _plan({"op": "git_log"}, API)
    error = tools.ToolError("git_exit", "hidden", exit_code=0, bytes_out=19, truncated=True)
    monkeypatch.setattr(tools, "git_log", Mock(side_effect=error))
    assert main.main(cli.base + TASK + ["--repo", str(cli.repo)]) == 4
    assert _rows(cli, "exit_code,bytes_out,truncated FROM calls WHERE seq=1") == [(0, 19, 1)]
    assert not cli.status.called


@pytest.mark.parametrize("point", ["before", "start", "call", "tool", "write", "sqlite"])
def test_unexpected_failure_aborts_and_unlocks(cli, monkeypatch, point, capsys):
    def fail(*args, **kwargs):
        raise RuntimeError("private-error-context")

    if point == "before":
        monkeypatch.setattr(metrics, "start_run", fail)
    elif point == "start":
        monkeypatch.setattr(metrics, "begin_call", fail)
    elif point == "call":
        monkeypatch.setattr(llm, "request_plan", fail)
    elif point == "tool":
        monkeypatch.setattr(tools, "list_files", fail)
    elif point == "write":
        cli.plans["запрос"] = _plan(WRITE)
        monkeypatch.setattr(metrics, "finish_call", fail)
    else:
        def storage_error(db, *args, **kwargs):
            db.execute("BEGIN")
            raise sqlite3.OperationalError("private-error-context")

        monkeypatch.setattr(metrics, "finish_call", storage_error)
    assert main.main(cli.base + TASK + PERMIT) == 5
    error = capsys.readouterr().err
    assert "[ERROR]" in error and "private-error-context" not in error and "Traceback" not in error
    if point == "write":
        assert cli.out.read_bytes() == WRITE["text"].encode() and "вручную" in error
        assert _rows(cli, "count(*) FROM calls WHERE kind='create_file'") == [(1,)]
    reason = "storage" if point == "sqlite" else "internal"
    assert _rows(cli, "status,reason FROM runs") == ([] if point == "before" else [("error", reason)])
    for table in ("steps", "calls"):
        assert not _rows(cli, f"* FROM {table} WHERE status IN ('pending','running')")
    with metrics.open_metrics(cli.db) as session:
        assert session.db_path == cli.db


@pytest.mark.parametrize("point", ["input", "tool"])
def test_keyboard_interrupt(cli, monkeypatch, point):
    _dialog(monkeypatch, "запрос\n")
    if point == "input":
        monkeypatch.setattr(main, "_read_line", Mock(side_effect=KeyboardInterrupt))
    else:
        monkeypatch.setattr(tools, "list_files", Mock(side_effect=KeyboardInterrupt))
    assert main.main(cli.base + INTERACTIVE) == 130
    assert _rows(cli, "status,reason FROM runs") == ([] if point == "input" else [("cancelled", None)])
    assert not _rows(cli, "* FROM calls WHERE status='running'")


@pytest.mark.parametrize("point", ["reply", "unknown", "between", "api"])
def test_cancel_takes_priority_over_ipc_result(cli, monkeypatch, point):
    cli.plans["запрос"] = _plan(LIST, API, WRITE)
    transport = gateway.GatewayClient.complete

    def complete(client, request, deadline):
        main._console.get().terminate(signal.SIGTERM, None)
        if point == "unknown":
            raise llm.LLMError("ipc_unknown", "hidden")
        return transport(client, request, deadline)

    def interrupted_list(root):
        main._console.get().terminate(signal.SIGTERM, None)
        return []

    def interrupted_api(deadline):
        main._console.get().terminate(signal.SIGTERM, None)
        raise gateway.GatewayError("ipc_unknown")

    if point == "between":
        monkeypatch.setattr(tools, "list_files", interrupted_list)
    elif point == "api":
        cli.status.side_effect = interrupted_api
    else:
        monkeypatch.setattr(gateway.GatewayClient, "complete", complete)
    assert main.main(cli.base + TASK + PERMIT) == 143
    assert _rows(cli, "status,reason FROM runs") == [("cancelled", None)]
    assert _rows(cli, "count(*) FROM llm_usage") == [(int(point != "unknown"),)]
    assert not _rows(cli, "* FROM calls WHERE status='running'")
    assert cli.status.called == (point == "api") and not cli.out.exists()
    with metrics.open_metrics(cli.db) as session:
        assert session.db_path == cli.db


@pytest.mark.skipif(os.name != "posix", reason="Нужны POSIX TTY и SIGTERM")
@pytest.mark.parametrize("point", ["partial", "confirm", "lines", "between", "ipc"])
def test_posix_terminal_child(cli, point):
    import pty
    import select
    import tty

    script = """
import os, signal, sys
import gateway, main, metrics, mock_api, tools
point = sys.argv[1]
def complete(self, request, deadline):
    if point == "ipc":
        os.kill(os.getpid(), signal.SIGTERM)
    content = sys.argv[2]
    body = dict(model=mock_api.DEFAULT_MOCK_MODEL, choices=[dict(
        message=dict(role="assistant", content=content), finish_reason="stop")])
    attempt = dict(attempt=1, started_utc=metrics.utc_now(), duration_ms=1, status="ok",
                   reason=None, http_class="2xx", bytes_out=99, truncated=False)
    return body, [attempt]
def listing(root):
    os.kill(os.getpid(), signal.SIGTERM)
    return []
gateway.GatewayClient.complete = complete
if point == "between":
    tools.list_files = listing
old = signal.getsignal(signal.SIGTERM)
blocking = os.get_blocking(0)
code = main.main(["--workspace", sys.argv[3], "--interactive"])
assert signal.getsignal(signal.SIGTERM) == old and os.get_blocking(0) == blocking
assert signal.set_wakeup_fd(-1) == -1
sys.exit(code)
"""
    env = {key: os.environ[key] for key in ("AGENT_STATE_DIR", "GATEWAY_ENDPOINT", "GATEWAY_IPC_TOKEN", "MODEL_ID")}
    env["PYTHONUTF8"] = "1"
    plan = _plan(WRITE) if point == "confirm" else _plan(LIST, READ) if point == "between" else _plan(LIST)
    master, slave = pty.openpty()

    def wait_for(text):
        end = time.monotonic() + 10
        data = bytearray()
        while text.encode() not in data:
            assert select.select([master], [], [], max(0, end - time.monotonic()))[0], data
            data.extend(os.read(master, 8192))

    try:
        tty.setcbreak(slave)
        with subprocess.Popen([sys.executable, "-c", script, point, plan, str(cli.work)], env=env,
                              stdin=slave, stdout=slave, stderr=slave, shell=False,
                              cwd=Path(main.__file__).parent) as proc:
            try:
                wait_for("Задача>")
                if point == "lines":
                    os.write(master, b"task\n/reset\n/exit\n")
                elif point == "partial":
                    os.write(master, b"unfinished")
                    proc.terminate()
                else:
                    os.write(master, b"task\n")
                    if point == "confirm":
                        wait_for("Разрешить")
                        proc.terminate()
                end = time.monotonic() + 10
                while proc.poll() is None and time.monotonic() < end:
                    if select.select([master], [], [], min(0.05, max(0.0, end - time.monotonic())))[0]:
                        try:
                            if not os.read(master, 8192):
                                break
                        except OSError:
                            break
                assert proc.wait(timeout=max(0.1, end - time.monotonic())) == (0 if point == "lines" else 143)
            finally:
                if proc.poll() is None:
                    proc.kill()
    finally:
        os.close(slave)
        os.close(master)
    expected = [] if point == "partial" else [("ok" if point == "lines" else "cancelled", None)]
    assert _rows(cli, "status,reason FROM runs") == expected
    assert not _rows(cli, "* FROM calls WHERE status='running'") and not cli.out.exists()
    if point == "between":
        assert _rows(cli, "op,status FROM steps ORDER BY seq") == [("list_files", "ok"), ("read_text", "skipped")]
    if point == "ipc":
        assert _rows(cli, "kind,status FROM calls") == [("llm", "ok")]
    with metrics.open_metrics(cli.db) as session:
        assert session.db_path == cli.db


def test_terminal_lost_before_consent(cli, monkeypatch):
    cli.plans["запрос"] = _plan(API, WRITE)
    stream = _dialog(monkeypatch, "запрос\n/exit\n")
    monkeypatch.setattr(main, "_terminal", Mock(side_effect=[True, False]))
    assert main.main(cli.base + INTERACTIVE) == 0
    assert "Разрешить" not in stream.getvalue()
    assert not cli.status.called and not cli.out.exists()
    assert _rows(cli, "policy_code FROM blocks") == [("write_not_authorized",)]


def test_session_close_failure_is_safe(cli, monkeypatch, capsys):
    close = metrics.MetricsSession.close

    def failed_close(session):
        close(session)
        raise sqlite3.OperationalError("private-storage-context")

    with monkeypatch.context() as patch:
        patch.setattr(metrics.MetricsSession, "close", failed_close)
        assert main.main(cli.base + TASK) == 5
    error = capsys.readouterr().err
    assert "[ERROR]" in error and "private-storage-context" not in error
    assert _rows(cli, "status FROM runs") == [("ok",)]
    with metrics.open_metrics(cli.db) as session:
        assert session.db_path == cli.db


def test_unexpected_eof_from_tool_aborts_dialog(cli, monkeypatch):
    _dialog(monkeypatch, "запрос\n/exit\n")
    monkeypatch.setattr(tools, "list_files", Mock(side_effect=EOFError))
    assert main.main(cli.base + INTERACTIVE) == 5
    assert _rows(cli, "status,reason FROM runs") == [("error", "internal")]


def test_line_reader_keeps_next_line_and_bounds_long_input(monkeypatch):
    selector = Mock()
    selector.select.return_value = [(SimpleNamespace(fd=10), 1)]
    limit = b"a" * 4096
    chunks = [limit, b"bc\n", limit, b"\r", b"\n", limit, b"\r", b"x\nnext\r\npar", b"tial\ntail_without_nl", b""]
    monkeypatch.setattr(main.os, "read", Mock(side_effect=chunks))
    toggles = []
    monkeypatch.setattr(main.os, "set_blocking", lambda fd, flag: toggles.append((fd, flag)), raising=False)
    gen = main._posix_lines(selector, 10, 11, orig_blocking=True)
    lines = []
    for line in gen:
        assert toggles[-1] == (10, True)
        lines.append(line)
    assert lines == [limit + b"b", limit, limit + b"\r", b"next", b"partial"]
    assert main._valid_task(lines[1].decode()) and not main._valid_task(lines[2].decode())
    assert toggles[0] == (10, False) and toggles[-1] == (10, True)


def test_unicode_error_in_interactive_task_and_confirm(cli, monkeypatch, capsys):
    cli.plans["запись"] = _plan(WRITE)
    _dialog(monkeypatch, "")
    responses = iter([
        "запрос",
        UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid"),
        "запись",
        UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid"),
        "запрос",
        "/exit",
    ])

    def fake_read(prompt):
        item = next(responses)
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr(main, "_read_line", fake_read)
    assert main.main(cli.base + INTERACTIVE) == 0
    assert not cli.out.exists()
    prompt = planner.build_prompt("a", planner.ALL_OPS[2:])
    assert [r["messages"][0]["content"] for r in cli.requests] == [prompt, prompt, prompt]
    assert _rows(cli, "status,reason FROM runs ORDER BY rowid") == [
        ("ok", None), ("blocked", "policy"), ("ok", None)]
    assert _rows(cli, "policy_code FROM blocks") == [("write_declined",)]
    assert "[ERROR]" in capsys.readouterr().err


def test_arguments_for_step_complete_mediation(cli):
    config, _ = main._configure(main._arguments(cli.base + TASK + PERMIT))
    allowed = main._allowed_ops(config)
    write_step = planner.Step(**WRITE)
    list_step = planner.Step(**LIST)
    bad_cases = [
        ((write_step, list_step), 1, allowed, config),
        ((planner.Step(op="list_files", path="out.txt"),), 1, allowed, config),
        ((planner.Step(op="git_status"),), 1, planner.ALL_OPS, config),
        ((write_step,), 1, planner.ALL_OPS[2:5], config),
        ((write_step,), 1, allowed, replace(config, dry_run=True)),
    ]
    for steps, seq, ops, cfg in bad_cases:
        with pytest.raises(main._Stop) as failure:
            main._arguments_for_step(cfg, ops, steps, seq, {})
        assert failure.value.policy == "operation_denied"


def test_run_task_returns_code_3_on_write_eof_without_private_exception(cli, monkeypatch):
    cli.plans["запрос"] = _plan(WRITE)
    _dialog(monkeypatch, "")
    config, client = main._configure(main._arguments(cli.base + TASK))
    interactive_cfg = replace(config, interactive=True, write_path=None)
    with metrics.open_metrics(cli.db) as session:
        assert main.run_task("запрос", interactive_cfg, session.db, client) == (3, ())
    assert _rows(cli, "policy_code FROM blocks") == [("write_eof",)]
    assert not cli.out.exists()


def test_sigterm_after_finish_run_preserves_exit_zero(cli, monkeypatch):
    finish = metrics.finish_run

    def finish_then_cancel(*args, **kwargs):
        result = finish(*args, **kwargs)
        console = main._console.get()
        if console:
            console.terminate(signal.SIGTERM, None)
        return result

    monkeypatch.setattr(metrics, "finish_run", finish_then_cancel)
    assert main.main(cli.base + TASK) == 0
    assert _rows(cli, "status,reason FROM runs") == [("ok", None)]

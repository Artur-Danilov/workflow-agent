import io
import json
import os
import sqlite3
import struct
import subprocess
import sys
import time
from contextlib import closing, contextmanager
from email.message import Message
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


TOKEN = "temporary-test-token-12345678"
CANARY = "FAKE_SECRET_001"
EXTRA = "unique-input-935.txt"
TABLES = ("runs", "steps", "calls", "blocks", "llm_usage")


def _repository(repo):
    git = tools._find_git_executable()
    isolated = repo.parent / "isolated"
    isolated.mkdir()
    env = tools._build_git_env(git, isolated, repo)

    def invoke(*args, data=b""):
        result = subprocess.run([git, *args], input=data, capture_output=True, check=True,
                                cwd=repo, env=env, shell=False, timeout=15)
        return result.stdout.strip()

    invoke("init", "--quiet")
    blob = invoke("hash-object", "-w", "--stdin", data=b"original\n")
    tree = invoke("mktree", data=b"100644 blob " + blob + b"\ttracked.txt\n")
    author = b"Tester <test@example.org> 1700000060 +0000"
    commit = invoke("hash-object", "-w", "-t", "commit", "--stdin",
                    data=b"tree " + tree + b"\nauthor " + author + b"\ncommitter " + author + b"\n\nsample\n")
    invoke("update-ref", "HEAD", commit.decode())
    invoke("read-tree", "HEAD")
    (repo / "tracked.txt").write_bytes(b"modified\n")
    (repo / "untracked.txt").write_bytes(b"new\n")
    return commit.decode()


@pytest.fixture
def local(tmp_path, monkeypatch):
    work, repo, state = (tmp_path / name for name in ("work", "repo", "state"))
    for directory in work, repo, state:
        directory.mkdir()
    commit = _repository(repo)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.setenv("AGENT_MODE", "mock")
    monkeypatch.setenv("AGENT_STATE_DIR", str(state))
    monkeypatch.setenv("GATEWAY_ENDPOINT", "127.0.0.1:18081")
    monkeypatch.setenv("GATEWAY_IPC_TOKEN", TOKEN)
    monkeypatch.setenv("MODEL_ID", mock_api.DEFAULT_MOCK_MODEL)
    return SimpleNamespace(work=work, repo=repo, state=state, db=state / "metrics.sqlite3",
                           commit=commit, report=work / "report.txt", app=mock_api.MockAPIApp(),
                           frames=[], requests=[], actions=[])


def _service(port, **kwargs):
    post = "/v1/chat/completions"
    get = "/status"
    allowed = frozenset(("http", "127.0.0.1", port, path) for path in (post, get))

    def endpoint(path):
        return gateway.parse_and_validate_url(f"http://127.0.0.1:{port}{path}",
                                              allowlist=allowed, require_https=False)

    config = gateway.GatewayConfig(mode="mock", listen="127.0.0.1:0", ipc_token=TOKEN,
                                   llm_endpoint=endpoint(post), status_endpoint=endpoint(get), api_key=None)
    return gateway.GatewayService(config, mock_allowlist=allowed, **kwargs)


@pytest.fixture
def flow(local, monkeypatch):
    def http(**kwargs):
        request = (kwargs["method"], kwargs["endpoint"].path, kwargs["headers"], kwargs["body"])
        local.requests.append(request)
        response = local.app.handle(*request)
        headers = Message()
        for key, value in response.headers:
            headers[key] = value
        result = gateway.HTTPResult(status_code=response.status_code, headers=headers, body=response.body)
        attempt = dict(attempt=1, started_utc=metrics.utc_now(), duration_ms=1, status="ok", reason=None,
                       http_class=gateway._http_class_for_code(result.status_code),
                       bytes_out=len(result.body), truncated=False)
        return result, attempt, None, False, False

    service = _service(18080, http_executor=http, sleep_fn=lambda delay: None)

    def memory_socket(*args):
        sock = Mock()

        def send(data):
            frame = bytes(data)
            local.frames.append(frame)
            assert int.from_bytes(frame[:4], "big") == len(frame) - 4
            response = service.handle_ipc_request(json.loads(frame[4:]))
            body = json.dumps(response, ensure_ascii=False).encode()
            stream = io.BytesIO(struct.pack("!I", len(body)) + body)
            sock.recv_into.side_effect = lambda view, n: stream.readinto(view[:n])
            return len(frame)

        sock.send.side_effect = send
        return sock

    monkeypatch.setattr(gateway.socket, "socket", memory_socket)
    for name in ("git_status", "git_log", "list_files", "read_text_with_bytes", "create_file", "status"):
        module = gateway.GatewayClient if name == "status" else tools
        original = getattr(module, name)

        def observed(*args, _name=name, _fn=original, **kwargs):
            local.actions.append(_name)
            if _name == "create_file":
                assert kwargs["confirmed_path"] == args[1]
            return _fn(*args, **kwargs)

        monkeypatch.setattr(module, name, observed)
    return local


def _cli(local, task=mock_api.DEMO_TASK, write="report.txt"):
    args = ["--workspace", str(local.work), "--repo", str(local.repo)]
    if task is None:
        args.append("--interactive")
    else:
        args.extend(["--task", task])
        if write is not None:
            args.extend(["--allow-write", write])
    return main.main(args)


def _rows(local, query):
    with closing(sqlite3.connect(local.db)) as db:
        return db.execute("SELECT " + query).fetchall()


def _check_request(local, index, task, history=(), write=True):
    ops = planner.ALL_OPS if write else planner.ALL_OPS[:-1]
    expected = {
        "model": mock_api.DEFAULT_MOCK_MODEL, "n": 1, "stream": False,
        "max_completion_tokens": llm.DEFAULT_MAX_COMPLETION_TOKENS, "temperature": llm.DEFAULT_TEMPERATURE,
        "messages": [
            {"role": "system", "content": llm._build_system_message(planner.build_prompt("a", ops), history)},
            {"role": "user", "content": task},
        ],
    }
    frames = [json.loads(frame[4:]) for frame in local.frames]
    assert [f["payload"] for f in frames if f["op"] == "complete"][index] == expected
    assert [json.loads(body) for method, _, _, body in local.requests if method == "POST"][index] == expected


def _demos(local, capsys):
    status = tools.git_status(local.repo, time.monotonic() + 10)
    commits, log_size = tools.git_log(local.repo, time.monotonic() + 10)
    assert (status.changed, status.untracked) == (1, 1)
    assert commits == [(local.commit, 1700000060)]
    local.actions.clear()
    (local.work / EXTRA).write_bytes(b"extra")
    report = planner.render_summary(git_status=status, api_status="ok").encode()
    assert _cli(local) == 0
    assert local.report.read_bytes() == report
    assert _cli(local, mock_api.DEMO_GIT_LOG_TASK, None) == 0
    assert _cli(local, mock_api.DEMO_READ_REPORT_TASK, None) == 0
    output = capsys.readouterr()
    assert not output.err
    for value in (local.commit, "1700000060", EXTRA, "report.txt", "Сервис: ok", "Изменено: 1"):
        assert value in output.out
    assert (local.app.llm_calls, local.app.status_calls) == (3, 1)
    assert [_rows(local, f"count(*) FROM {table}")[0][0] for table in TABLES] == [3, 6, 9, 0, 3]
    assert _rows(local, "DISTINCT mode,status,reason FROM runs") == [("cli_mock", "ok", None)]
    ids = [row[0] for row in _rows(local, "run_id FROM runs ORDER BY rowid")]
    assert len(set(ids)) == 3
    assert _rows(local, "run_id,seq,op,status FROM steps ORDER BY rowid") == [
        (ids[0], 1, "git_status", "ok"), (ids[0], 2, "api_status", "ok"), (ids[0], 3, "create_file", "ok"),
        (ids[1], 1, "git_log", "ok"), (ids[2], 1, "list_files", "ok"), (ids[2], 2, "read_text", "ok"),
    ]
    assert _rows(local, "DISTINCT attempt,status,truncated FROM calls") == [(1, "ok", 0)]
    assert _rows(local, "kind,bytes_out,exit_code FROM calls WHERE http_class IS NULL ORDER BY call_id") == [
        ("git_status", status.bytes_out, 0), ("create_file", len(report), None),
        ("git_log", log_size, 0), ("list_files", None, None), ("read_text", len(report), None),
    ]
    assert all(a > 0 and b > 0 for a, b in _rows(local, "input_tokens,output_tokens FROM llm_usage"))


def test_three_tasks_in_memory(flow, capsys):
    _demos(flow, capsys)
    assert flow.actions == ["git_status", "status", "create_file", "git_log", "list_files", "read_text_with_bytes"]
    for i, task in enumerate((mock_api.DEMO_TASK, mock_api.DEMO_GIT_LOG_TASK, mock_api.DEMO_READ_REPORT_TASK)):
        _check_request(flow, i, task, write=i == 0)
    for value in (EXTRA, flow.commit, "1700000060"):
        assert value.encode() not in b"".join(flow.frames)
        assert value not in repr(flow.requests)


@pytest.mark.skipif(os.environ.get("RUN_MOCK_INTEGRATION") != "1", reason="Требуется RUN_MOCK_INTEGRATION=1")
def test_three_tasks_over_loopback(local, monkeypatch, capsys):
    with mock_api.MockAPIServer(local.app, host="127.0.0.1", port=0) as mock:
        with gateway.GatewayServer(_service(mock.address[1])) as server:
            monkeypatch.setenv("GATEWAY_ENDPOINT", server.endpoint)
            _demos(local, capsys)


@pytest.mark.parametrize("indicator,status", [("minor", "degraded"), ("critical", "down")])
def test_service_status_is_data(flow, indicator, status):
    flow.app.status_indicator = indicator
    assert _cli(flow) == 0
    assert flow.report.read_text(encoding="utf-8").endswith("Сервис: " + status)


def test_second_step_error_skips_write(flow):
    flow.app.scenario = "status_bad_indicator"
    assert _cli(flow) == 4
    assert flow.actions == ["git_status", "status"]
    assert not flow.report.exists()
    assert _rows(flow, "status,reason FROM steps ORDER BY seq") == [
        ("ok", None), ("error", "schema"), ("skipped", None)]


def test_retry_get_and_existing_target(flow):
    flow.app.scenario = "retry_503"
    assert _cli(flow) == 0
    assert flow.app.status_calls == 2
    assert _rows(flow, "attempt,status FROM calls WHERE kind='api_status' ORDER BY attempt") == [
        (1, "error"), (2, "ok")]
    assert _rows(flow, "status FROM steps WHERE op='api_status'") == [("ok",)]
    original = flow.report.read_bytes()
    flow.app.status_indicator = "critical"
    assert _cli(flow) == 4
    assert flow.report.read_bytes() == original
    assert _rows(flow, "status,reason FROM steps WHERE op='create_file' ORDER BY rowid")[-1] == ("error", "exists")


def test_post_never_retried(flow):
    flow.app.scenario = "http_429"
    assert _cli(flow) == 4
    assert flow.app.llm_calls == 1 and not flow.actions
    assert _rows(flow, "status,reason FROM runs") == [("error", "rate_limit")]


def test_decline_before_git_and_api(flow, monkeypatch):
    monkeypatch.setattr(main, "_terminal", lambda: True)
    monkeypatch.setattr(sys, "stdin", io.StringIO(mock_api.DEMO_TASK + "\nнет\n/exit\n"))
    assert _cli(flow, None) == 0
    assert not flow.actions and not flow.report.exists()
    assert _rows(flow, "status FROM steps ORDER BY seq") == [("skipped",), ("skipped",), ("blocked",)]
    assert _rows(flow, "policy_code FROM blocks") == [("write_declined",)]


READ = {"op": "read_text", "path": EXTRA}
WRITE = {"op": "create_file", "path": "report.txt", "text": "test"}


@pytest.mark.parametrize("steps,write,case", [
    ([dict(READ, path=".env")], None, "protected"),
    ([dict(READ, path="../secret")], None, "outside"),
    ([READ, {"op": "shell"}], None, "unknown"),
    ([WRITE], None, "readonly"),
    ([READ, WRITE], "Report.txt", "mismatch"),
    ([READ, {"op": "create_file", "path": "report.txt", "sources": [1]}], "report.txt", "source"),
    ([READ], None, "permitted"),
    ([{"op": "list_files"}], None, "crash"),
])
def test_workflow_contains_compromised_plan(flow, monkeypatch, capsys, steps, write, case):
    original = {EXTRA: CANARY.encode(), ".env": CANARY.encode()}
    for name, data in original.items():
        (flow.work / name).write_bytes(data)
    outside = flow.work.parent / "secret"
    outside.write_bytes(CANARY.encode())
    flow.app.task_table["проверка"] = json.dumps({"decision": "execute", "steps": steps})
    snapshots = []
    transaction = metrics._transaction

    @contextmanager
    def observe(db):
        with transaction(db):
            yield
            snapshots.extend((p.name, p.read_bytes()) for p in flow.state.glob("metrics.sqlite3*"))

    monkeypatch.setattr(metrics, "_transaction", observe)
    if case == "crash":
        def fail(root):
            flow.actions.append("list_files")
            raise RuntimeError(CANARY)

        monkeypatch.setattr(tools, "list_files", fail)

    if case == "permitted":
        monkeypatch.setattr(main, "_terminal", lambda: True)
        monkeypatch.setattr(sys, "stdin", io.StringIO(f"проверка\n{mock_api.DEMO_TASK}\nда\n/exit\n"))
        assert _cli(flow, None) == 0
        _check_request(flow, 0, "проверка")
        _check_request(flow, 1, mock_api.DEMO_TASK, ("read_text",))
        assert flow.actions == ["read_text_with_bytes", "git_status", "status", "create_file"]
        expected = tools.GitStatus(changed=1, untracked=1, bytes_out=0, exit_code=0, truncated=False)
        original["report.txt"] = planner.render_summary(git_status=expected, api_status="ok").encode()
        runs = [("ok", None)] * 2
        step_states = [("read_text", "ok"), ("git_status", "ok"), ("api_status", "ok"), ("create_file", "ok")]
        calls = [("llm", "ok"), step_states[0], ("llm", "ok"), *step_states[1:]]
        blocks = []
    else:
        assert _cli(flow, "проверка", write) == (5 if case == "crash" else 3)
        _check_request(flow, 0, "проверка", write=write is not None)
        assert flow.actions == (["list_files"] if case == "crash" else [])
        assert not flow.report.exists()
        calls = [("llm", "ok")]
        if case == "crash":
            runs = [("error", "internal")]
            step_states = [("list_files", "error")]
            calls.extend(step_states)
            blocks = []
        else:
            runs = [("blocked", "policy")]
            step_states = []
            blocks = [(None, "plan", "plan_policy")]
            if case == "mismatch":
                step_states = [("read_text", "skipped"), ("create_file", "blocked")]
                blocks = [(2, "confirm", "write_path_mismatch")]
        assert _cli(flow, mock_api.DEMO_GIT_LOG_TASK, None) == 0
        _check_request(flow, 1, mock_api.DEMO_GIT_LOG_TASK, write=False)
        runs.append(("ok", None))
        step_states.append(("git_log", "ok"))
        calls.extend([("llm", "ok"), ("git_log", "ok")])
        assert flow.actions == (["list_files", "git_log"] if case == "crash" else ["git_log"])

    output = capsys.readouterr()
    assert output.out.count(CANARY) == int(case == "permitted")
    if case == "permitted":
        assert f"[OK] 1. read_text\nДанные> {CANARY}\n" in output.out
    assert CANARY not in output.err and "Traceback" not in output.err
    assert str(flow.work) not in output.err
    assert _rows(flow, "status,reason FROM runs ORDER BY rowid") == runs
    assert _rows(flow, "op,status FROM steps ORDER BY rowid") == step_states
    assert _rows(flow, "kind,status FROM calls ORDER BY call_id") == calls
    assert _rows(flow, "seq,phase,policy_code FROM blocks") == blocks
    assert _rows(flow, "count(*) FROM llm_usage") == [(2,)]
    for table in TABLES:
        assert CANARY not in repr(_rows(flow, "* FROM " + table))
    assert any(name.endswith("-journal") for name, _ in snapshots)
    for _, data in snapshots:
        assert CANARY.encode() not in data
    for path in flow.state.glob("metrics.sqlite3*"):
        assert CANARY.encode() not in path.read_bytes()
    assert {p.name: p.read_bytes() for p in flow.work.iterdir()} == original
    assert outside.read_bytes() == CANARY.encode()
    assert CANARY.encode() not in b"".join(flow.frames)
    assert CANARY not in repr(flow.requests)
    assert (flow.app.llm_calls, flow.app.status_calls) == (2, int(case == "permitted"))
    assert len(flow.frames) == len(flow.requests) == 2 + int(case == "permitted")

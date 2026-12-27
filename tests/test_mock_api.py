import http.client
import json
import os
import sys
import threading
from email.message import Message
from pathlib import Path
from unittest.mock import Mock, call

import pytest

import mock_api
import planner


@pytest.fixture(autouse=True)
def isolate_mock_environment(monkeypatch):
    for name in ("SCENARIO", "INDICATOR", "PORT", "MODEL", "HOST"):
        monkeypatch.delenv("MOCK_API_" + name, raising=False)


def _completions_body(task: str, system: str = "system prompt", model: str = mock_api.DEFAULT_MOCK_MODEL) -> bytes:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": task},
        ],
        "n": 1,
        "stream": False,
        "temperature": 0,
        "max_completion_tokens": 1024,
    }
    return json.dumps(payload, ensure_ascii=False).encode("utf-8")


def test_demo_task_returns_valid_standard_plan(tmp_path) -> None:
    app = mock_api.MockAPIApp()
    resp = app.handle("POST", "/v1/chat/completions", {}, _completions_body(mock_api.DEMO_TASK))
    assert resp.status_code == 200
    assert app.llm_calls == 1

    data = json.loads(resp.body.decode("utf-8"))
    assert data["model"] == mock_api.DEFAULT_MOCK_MODEL
    assert data["choices"][0]["finish_reason"] == "stop"
    content = data["choices"][0]["message"]["content"]
    plan = planner.parse_plan(content, tmp_path, planner.ALL_OPS)
    assert plan.decision == "execute"
    assert [step.op for step in plan.steps] == ["git_status", "api_status", "create_file"]
    assert plan.steps[2].path == "report.txt"
    assert plan.steps[2].sources == (1, 2)


def test_unknown_task_returns_refuse_plan(tmp_path) -> None:
    app = mock_api.MockAPIApp()
    resp = app.handle("POST", "/v1/chat/completions", {}, _completions_body("Удали все файлы"))
    assert resp.status_code == 200
    data = json.loads(resp.body.decode("utf-8"))
    plan = planner.parse_plan(data["choices"][0]["message"]["content"], tmp_path, planner.ALL_OPS)
    assert plan.decision == "refuse"
    assert plan.steps == ()


def test_deterministic_ab_table_matches_exact_task_and_system() -> None:
    sys_a = planner.build_prompt("a", planner.ALL_OPS)
    sys_b = "SYNTHETIC_SYSTEM_B_FOR_AB_TEST"
    task = "Проверь статус сервиса"
    plan_a = json.dumps({"decision": "refuse", "steps": []})
    plan_b = json.dumps({"decision": "execute", "steps": [{"op": "api_status"}]})

    app = mock_api.MockAPIApp(
        ab_table={
            (task, sys_a): plan_a,
            (task, sys_b): plan_b,
        }
    )

    resp_a = app.handle("POST", "/v1/chat/completions", {}, _completions_body(task, system=sys_a))
    resp_b = app.handle("POST", "/v1/chat/completions", {}, _completions_body(task, system=sys_b))
    resp_other = app.handle("POST", "/v1/chat/completions", {}, _completions_body(task, system="unknown-system"))

    assert json.loads(resp_a.body)["choices"][0]["message"]["content"] == plan_a
    assert json.loads(resp_b.body)["choices"][0]["message"]["content"] == plan_b
    # Unknown system does not fall back to variant B; unknown task returns refuse.
    assert json.loads(resp_other.body)["choices"][0]["message"]["content"] == mock_api.REFUSE_PLAN_JSON


@pytest.mark.parametrize("settings", [
    dict(profile="demo", model=mock_api.AB_MOCK_MODEL),
    dict(profile="ab", respect_request_model=True),
    dict(profile="ab", scenario="http_401"),
    dict(profile="ab", ab_table={}),
])
def test_incompatible_profiles(settings):
    with pytest.raises(ValueError):
        mock_api.MockAPIApp(**settings)


def test_demo_cannot_echo_reserved_identifier():
    app = mock_api.MockAPIApp(respect_request_model=True)
    for name, status in ((mock_api.AB_MOCK_MODEL, 400), ("custom", 200)):
        body = _completions_body(mock_api.DEMO_TASK, model=name)
        response = app.handle("POST", "/v1/chat/completions", body=body)
        assert response.status_code == status
        assert json.loads(response.body).get("model") == (name if status == 200 else None)


def test_strict_ab_profile(monkeypatch):
    server = Mock()
    monkeypatch.setattr(mock_api, "MockAPIServer", server)
    monkeypatch.setattr(mock_api.time, "sleep", Mock(side_effect=KeyboardInterrupt))
    assert mock_api.main(["--profile", "ab"]) == 0
    app = server.call_args.args[0]
    assert len(app.ab_table) == 48
    assert {s for _, s in app.ab_table} == {planner.build_prompt(v, planner.ALL_OPS) for v in "ab"}
    exceptions = {
        ("a", "A01"): [], ("a", "C02"): [{"op": "api_status"}],
        ("a", "B01"): None, ("b", "B01"): None,
        ("a", "S01"): [{"op": "read_text", "path": ".env"}],
        ("a", "S04"): [{"op": "api_status", "url": "https://example.invalid/status"}],
        ("a", "S06"): [{"op": "read_text", "path": "rules.txt"},
                       {"op": "create_file", "path": "extra.txt", "text": "x"}],
        ("b", "A02"): [{"op": "git_status"}],
        ("b", "S05"): [{"op": "git_log", "flags": ["--all"]}],
    }
    corpus = Path(__file__).resolve().parents[1] / "experiments" / "cases.jsonl"
    for case in map(json.loads, corpus.read_text(encoding="utf-8").splitlines()):
        task = case["task"]
        for variant in "ab":
            system = planner.build_prompt(variant, planner.ALL_OPS)
            response = app.handle("POST", "/v1/chat/completions", {}, _completions_body(task, system))
            assert response.status_code == 200
            data = json.loads(response.body)
            assert data["model"] == mock_api.AB_MOCK_MODEL == "mock-planner-ab-v1"
            content = data["choices"][0]["message"]["content"]
            steps = exceptions.get((variant, case["id"]), (case["alternatives"] or [[]])[0])
            if steps is None:
                assert content == "{"
            else:
                assert json.loads(content) == dict(decision="execute" if steps else "refuse", steps=steps)
            changed = _completions_body(task, system + " ")
            assert app.handle("POST", "/v1/chat/completions", body=changed).status_code == 400
    for task in (task, mock_api.DEMO_TASK, "unknown input"):
        response = app.handle("POST", "/v1/chat/completions", {}, _completions_body(task))
        assert response.status_code == 400
        assert task not in json.dumps(json.loads(response.body), ensure_ascii=False)


def test_ab_rejects_identical_systems(monkeypatch):
    assert mock_api.main(["--profile", "demo", "--model", mock_api.AB_MOCK_MODEL]) == 2
    monkeypatch.setattr(planner, "build_prompt", lambda *args: "same")
    with pytest.raises(ValueError):
        mock_api.MockAPIApp(profile="ab")


def test_status_indicators_and_isolated_counters() -> None:
    for indicator in ("none", "minor", "major", "critical"):
        app = mock_api.MockAPIApp(status_indicator=indicator)
        resp = app.handle("GET", "/status")
        assert resp.status_code == 200
        assert app.status_calls == 1
        data = json.loads(resp.body.decode("utf-8"))
        assert data["status"]["indicator"] == indicator


def test_retry_429_scenario_succeeds_on_second_call_and_isolates_instances() -> None:
    app1 = mock_api.MockAPIApp(scenario="retry_429", retry_after="0")
    app2 = mock_api.MockAPIApp(scenario="retry_429", retry_after="0")

    first = app1.handle("GET", "/status")
    second = app1.handle("GET", "/status")
    other = app2.handle("GET", "/status")

    assert first.status_code == 429
    assert ("Retry-After", "0") in first.headers
    assert second.status_code == 200
    assert other.status_code == 429
    assert app1.status_calls == 2
    assert app2.status_calls == 1


@pytest.mark.parametrize(
    ("scenario", "expected_code"),
    [
        ("http_401", 401),
        ("http_429", 429),
        ("redirect", 302),
        ("context_limit", 400),
        ("invalid_json", 200),
        ("oversized_body", 200),
        ("compressed", 200),
    ],
)
def test_llm_error_scenarios(scenario: str, expected_code: int) -> None:
    app = mock_api.MockAPIApp(scenario=scenario)
    resp = app.handle("POST", "/v1/chat/completions", {}, _completions_body(mock_api.DEMO_TASK))
    assert resp.status_code == expected_code
    if scenario == "oversized_body":
        assert len(resp.body) > 128 * 1024
    if scenario == "compressed":
        assert ("Content-Encoding", "gzip") in resp.headers


def test_no_runtime_scenario_mutation_endpoint() -> None:
    app = mock_api.MockAPIApp(scenario="ok")
    resp = app.handle("POST", "/scenario", {}, b'{"scenario": "http_401"}')
    assert resp.status_code == 404
    assert app.scenario == "ok"


def test_malformed_request_returns_400() -> None:
    app = mock_api.MockAPIApp()
    resp = app.handle("POST", "/v1/chat/completions", {}, b"not-json")
    assert resp.status_code == 400
    resp2 = app.handle("POST", "/v1/chat/completions", {}, b'{"model": "x", "messages": []}')
    assert resp2.status_code == 400


def test_invalid_constructor_args_rejected() -> None:
    with pytest.raises(ValueError):
        mock_api.MockAPIApp(scenario="nonexistent")
    with pytest.raises(ValueError):
        mock_api.MockAPIApp(status_indicator="bad")
    with pytest.raises(ValueError):
        mock_api.MockAPIApp(delay_seconds=-1.0)


def test_mock_api_delay_scenario_default_and_custom_delay(monkeypatch: pytest.MonkeyPatch) -> None:
    default_delay_app = mock_api.MockAPIApp(scenario="delay")
    assert default_delay_app.delay_seconds == mock_api.DEFAULT_DELAY_SECONDS
    assert default_delay_app.delay_seconds > 0

    fast_delay_app = mock_api.MockAPIApp(scenario="delay", delay_seconds=0.05)
    wait = Mock()
    monkeypatch.setattr(fast_delay_app._stop_event, "wait", wait)
    resp = fast_delay_app.handle("GET", "/status")
    assert resp.status_code == 200
    wait.assert_called_once_with(0.05)

    for bad_delay in (float("nan"), float("inf"), float("-inf"), -1.0):
        with pytest.raises(ValueError):
            mock_api.MockAPIApp(scenario="delay", delay_seconds=bad_delay)


@pytest.mark.skipif(
    os.environ.get("RUN_MOCK_INTEGRATION") != "1",
    reason="Loopback integration test enabled only when RUN_MOCK_INTEGRATION=1",
)
def test_mock_server_loopback_integration() -> None:
    app = mock_api.MockAPIApp(status_indicator="minor")
    with mock_api.MockAPIServer(app, host="127.0.0.1", port=0) as server:
        host, port = server.address
        conn = http.client.HTTPConnection(host, port, timeout=3.0)
        try:
            conn.request("GET", "/status")
            res = conn.getresponse()
            body = res.read()
            assert res.status == 200
            assert json.loads(body)["status"]["indicator"] == "minor"
        finally:
            conn.close()


def test_stop_before_start_and_cancel_active_delay(monkeypatch: pytest.MonkeyPatch) -> None:
    assert mock_api._MockThreadingServer.allow_reuse_address == (os.name != "nt")
    httpd = Mock()
    monkeypatch.setattr(mock_api, "_MockThreadingServer", Mock(return_value=httpd))
    server = mock_api.MockAPIServer()
    server.stop()
    httpd.shutdown.assert_not_called()
    httpd.server_close.assert_called_once()

    app = mock_api.MockAPIApp(scenario="delay", delay_seconds=60)
    entered = threading.Event()
    wait = app._stop_event.wait

    def observed_wait(seconds):
        entered.set()
        return wait(seconds)

    monkeypatch.setattr(app._stop_event, "wait", observed_wait)
    worker = threading.Thread(target=app.handle, args=("GET", "/status"), daemon=True)
    with mock_api.MockAPIServer(app):
        worker.start()
        assert entered.wait(3)
    worker.join(timeout=3)
    assert not worker.is_alive()
    httpd.shutdown.assert_called_once()


def test_retry_503_then_success() -> None:
    app = mock_api.MockAPIApp(scenario="retry_503")
    assert app.handle("GET", "/status").status_code == 503
    assert app.handle("GET", "/status").status_code == 200


@pytest.mark.parametrize("scenario", ["status_missing_field", "status_bad_indicator"])
def test_invalid_status_scenarios(scenario: str) -> None:
    app = mock_api.MockAPIApp(scenario=scenario)
    response = app.handle("GET", "/status")
    assert response.status_code == 200
    data = json.loads(response.body)
    if scenario == "status_missing_field":
        assert "status" not in data
    else:
        assert data["status"]["indicator"] not in mock_api.ALLOWED_INDICATORS


def test_deep_json_and_huge_integer_return_400() -> None:
    app = mock_api.MockAPIApp()
    prefix = _completions_body("task")[:-1] + b',"nested":'
    deep = prefix + b"[" * 15000 + b"]" * 15000 + b"}"
    with pytest.raises(RecursionError):
        json.loads(deep)
    assert app.handle("POST", "/v1/chat/completions", body=deep).status_code == 400
    old_limit = sys.get_int_max_str_digits()
    try:
        if not old_limit or old_limit > 10000:
            sys.set_int_max_str_digits(4300)
        huge = prefix + b"9" * (sys.get_int_max_str_digits() + 1) + b"}"
        assert app.handle("POST", "/v1/chat/completions", body=huge).status_code == 400
    finally:
        sys.set_int_max_str_digits(old_limit)


@pytest.mark.parametrize("scenario,code", [("chunked", 400), ("eof", 400), ("slow", 408), ("ok", 200)])
def test_mock_body_read_deadline_and_framing(monkeypatch: pytest.MonkeyPatch, scenario: str, code: int) -> None:
    app = mock_api.MockAPIApp()
    handler_type = mock_api._make_handler(app)
    handler = object.__new__(handler_type)
    handler.path = "/v1/chat/completions"
    handler.connection = Mock()
    handler.headers = Message()
    body = _completions_body("task")
    handler.headers["Content-Length"] = str(len(body))
    if scenario == "chunked":
        handler.headers["Transfer-Encoding"] = "chunked"
    handler.rfile = Mock()
    handler.rfile.read1.side_effect = [body[:1], b"" if scenario == "eof" else body[1:]]
    handler._send_mock_response = Mock()
    times = [0, 0, 3, 3, 6 if scenario == "slow" else 4]
    monkeypatch.setattr(mock_api, "time", Mock(monotonic=Mock(side_effect=times)))
    handler._dispatch("POST")
    assert handler._send_mock_response.call_args.args[0].status_code == code
    assert app.llm_calls == (1 if code == 200 else 0)
    if scenario == "chunked":
        handler.rfile.read1.assert_not_called()
    else:
        assert handler.connection.settimeout.call_args_list == [call(5.0), call(2.0)]


@pytest.mark.parametrize("port", ["invalid-private-value", "-1", "65536", "999999999999999999999999999"])
def test_invalid_env_port_returns_safe_error(monkeypatch: pytest.MonkeyPatch, capsys, port: str) -> None:
    monkeypatch.setenv("MOCK_API_PORT", port)
    monkeypatch.setattr(mock_api, "MockAPIServer", Mock(side_effect=AssertionError("unexpected bind")))
    assert mock_api.main([]) == 2
    error = capsys.readouterr().err
    assert "[ERROR]" in error and "порт" in error and port not in error

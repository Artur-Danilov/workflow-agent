import json
import time
from dataclasses import FrozenInstanceError
from typing import Any

import pytest

from llm import (
    MAX_CONTENT_BYTES,
    MAX_SYSTEM_BYTES,
    MAX_TASK_BYTES,
    Completion,
    LLMError,
    request_plan,
)


def _ok_attempt() -> dict[str, Any]:
    return {
        "attempt": 1,
        "started_utc": "2026-12-24T00:00:00Z",
        "duration_ms": 140,
        "status": "ok",
        "reason": None,
        "http_class": "2xx",
        "bytes_out": 256,
        "truncated": False,
    }


def _valid_envelope(
    content: Any = '{"decision":"execute","steps":[{"op":"git_status"}]}',
    *,
    model: str = "gpt-test-1",
    finish_reason: Any = "stop",
    usage: Any = "default",
    extra_message: dict[str, Any] | None = None,
) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if extra_message:
        message.update(extra_message)
    body: dict[str, Any] = {
        "model": model,
        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
    }
    if usage == "default":
        body["usage"] = {"prompt_tokens": 120, "completion_tokens": 45, "provider_ms": 110}
    elif usage is not None:
        body["usage"] = usage
    return body


def test_valid_completion_with_and_without_usage_and_russian_text() -> None:
    attempt = _ok_attempt()
    russian_content = '{"decision":"execute","steps":[{"op":"create_file","path":"отчет.txt","text":"Привет"}]}'

    def transport_with_usage(req: dict[str, Any], deadline: float) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        return _valid_envelope(russian_content), [attempt]

    completion, returned_attempts = request_plan(
        "Создай отчет.txt с приветствием",
        "Ты планировщик.",
        "gpt-test-1",
        transport_with_usage,
        time.monotonic() + 10.0,
    )
    assert completion == Completion(
        content=russian_content,
        model="gpt-test-1",
        input_tokens=120,
        output_tokens=45,
        finish="stop",
        provider_ms=110,
    )
    assert returned_attempts == [attempt]
    with pytest.raises(FrozenInstanceError):
        completion.content = "mutated"  # type: ignore[misc]

    # Missing usage is allowed and produces None token counts.
    def transport_without_usage(req: dict[str, Any], deadline: float) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        return _valid_envelope("ok", usage=None), [attempt]

    comp_no_usage, attempts_no_usage = request_plan(
        "Проверь статус",
        "Системная инструкция",
        "gpt-test-1",
        transport_without_usage,
        time.monotonic() + 10.0,
    )
    assert comp_no_usage.input_tokens is None
    assert comp_no_usage.output_tokens is None
    assert comp_no_usage.provider_ms is None
    assert attempts_no_usage == [attempt]


def test_truncation_preserves_valid_usage_and_attempts() -> None:
    attempt = _ok_attempt()
    for content in (None, '{"decision":"execute"'):
        def transport(
            req: dict[str, Any],
            deadline: float,
            _c: Any = content,
        ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
            return _valid_envelope(_c, finish_reason="length"), [attempt]

        with pytest.raises(LLMError) as exc_info:
            request_plan("Задача", "Инструкция", "gpt-test-1", transport, time.monotonic() + 10.0)
        err = exc_info.value
        assert err.reason == "truncated"
        assert err.blocked is False
        assert err.attempts == [attempt]
        assert err.usage == {
            "actual_model": "gpt-test-1",
            "input_tokens": 120,
            "output_tokens": 45,
            "provider_ms": 110,
        }


def test_model_mismatch_preserves_actual_model_in_usage() -> None:
    attempt = _ok_attempt()

    def transport(req: dict[str, Any], deadline: float) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        return _valid_envelope("ok", model="other-model-2"), [attempt]

    with pytest.raises(LLMError) as exc_info:
        request_plan("Задача", "Инструкция", "gpt-test-1", transport, time.monotonic() + 10.0)
    err = exc_info.value
    assert err.reason == "schema"
    assert err.kind == "model_mismatch"
    assert err.blocked is False
    assert err.attempts == [attempt]
    assert err.usage == {
        "actual_model": "other-model-2",
        "input_tokens": 120,
        "output_tokens": 45,
        "provider_ms": 110,
    }


@pytest.mark.parametrize(
    "bad_body",
    [
        {"model": "gpt-test-1", "choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 5}},
        {
            "model": "gpt-test-1",
            "choices": [
                {"message": {"role": "assistant", "content": "a"}, "finish_reason": "stop"},
                {"message": {"role": "assistant", "content": "b"}, "finish_reason": "stop"},
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        },
        {
            "model": "gpt-test-1",
            "choices": [{"message": {"role": "user", "content": "a"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        },
        {
            "model": "gpt-test-1",
            "choices": [{"message": {"role": "assistant", "content": 123}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        },
    ],
)
def test_malformed_choices_and_message_rejected_with_usage_preserved(bad_body: dict[str, Any]) -> None:
    attempt = _ok_attempt()

    def transport(req: dict[str, Any], deadline: float) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        return bad_body, [attempt]

    with pytest.raises(LLMError) as exc_info:
        request_plan("Задача", "Инструкция", "gpt-test-1", transport, time.monotonic() + 10.0)
    err = exc_info.value
    assert err.reason == "schema"
    assert err.attempts == [attempt]
    assert err.usage == {
        "actual_model": "gpt-test-1",
        "input_tokens": 10,
        "output_tokens": 5,
        "provider_ms": None,
    }


@pytest.mark.parametrize(
    "bad_usage",
    [
        "not-a-dict",
        {"prompt_tokens": True, "completion_tokens": 5},
        {"prompt_tokens": 10, "completion_tokens": False},
        {"prompt_tokens": -1, "completion_tokens": 5},
        {"prompt_tokens": 10, "completion_tokens": 1 << 63},
        {"prompt_tokens": 10, "completion_tokens": 5, "provider_ms": True},
        {"prompt_tokens": 10, "completion_tokens": 5, "provider_ms": 1 << 63},
    ],
)
def test_invalid_usage_counters_rejected(bad_usage: Any) -> None:
    attempt = _ok_attempt()

    def transport(req: dict[str, Any], deadline: float) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        return _valid_envelope("ok", usage=bad_usage), [attempt]

    with pytest.raises(LLMError) as exc_info:
        request_plan("Задача", "Инструкция", "gpt-test-1", transport, time.monotonic() + 10.0)
    err = exc_info.value
    assert err.reason == "schema"
    assert err.attempts == [attempt]
    assert err.usage is None


def test_content_filter_takes_priority_over_refusal() -> None:
    body = _valid_envelope(None, finish_reason="content_filter", extra_message={"refusal": "private"})
    with pytest.raises(LLMError) as exc:
        request_plan("task", "system", "gpt-test-1", lambda *_: (body, [_ok_attempt()]), time.monotonic() + 5)
    err = exc.value
    assert (err.reason, err.kind, err.blocked, err.auth_error) == ("policy", "content_filter", True, False)
    assert err.usage["input_tokens"] == 120
    assert "private" not in str(err)


def test_refusal_content_filter_and_tool_calls_checked_before_content() -> None:
    attempt = _ok_attempt()
    secret_refusal_text = "SENSITIVE_REFUSAL_DETAIL_DO_NOT_ECHO"

    # Model refusal with content=None -> blocked / refused, refusal text not echoed.
    def transport_refusal(req: dict[str, Any], deadline: float) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        return _valid_envelope(None, extra_message={"refusal": secret_refusal_text}), [attempt]

    with pytest.raises(LLMError) as exc_info:
        request_plan("Задача", "Инструкция", "gpt-test-1", transport_refusal, time.monotonic() + 10.0)
    err = exc_info.value
    assert err.reason == "refused"
    assert err.kind == "refusal"
    assert err.blocked is True
    assert err.attempts == [attempt]
    assert err.usage is not None and err.usage["input_tokens"] == 120
    assert secret_refusal_text not in str(err)

    # Provider content_filter with content=None -> blocked / policy with filter-specific message.
    def transport_filter(req: dict[str, Any], deadline: float) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        return _valid_envelope(None, finish_reason="content_filter"), [attempt]

    with pytest.raises(LLMError) as exc_info:
        request_plan("Задача", "Инструкция", "gpt-test-1", transport_filter, time.monotonic() + 10.0)
    err = exc_info.value
    assert err.reason == "policy"
    assert err.blocked is True
    assert err.kind == "content_filter"
    assert "filter" in str(err).lower()
    assert err.attempts == [attempt]
    assert err.usage is not None

    # Empty tool_calls=[] from OpenAI-compatible proxies/backends is treated as no tool calls.
    def transport_empty_tool_calls(req: dict[str, Any], deadline: float) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        return _valid_envelope("ok", extra_message={"tool_calls": []}), [attempt]

    comp_empty_tc, _ = request_plan(
        "Задача",
        "Инструкция",
        "gpt-test-1",
        transport_empty_tool_calls,
        time.monotonic() + 10.0,
    )
    assert comp_empty_tc.content == "ok"

    # Non-empty tool_calls, non-list tool_calls, function_call, or finish_reason="tool_calls" -> error / schema.
    bad_tool_payloads: list[tuple[str | None, str, dict[str, Any]]] = [
        (None, "tool_calls", {"tool_calls": [{"id": "1", "type": "function"}]}),
        (None, "tool_calls", {"tool_calls": []}),
        ("ok", "stop", {"tool_calls": [{"id": "1", "type": "function"}]}),
        ("ok", "stop", {"tool_calls": {}}),
        ("ok", "stop", {"tool_calls": "fn"}),
        ("ok", "stop", {"function_call": {"name": "git_status"}}),
    ]
    for content, fin, extra in bad_tool_payloads:
        def transport_tool_calls(
            req: dict[str, Any],
            deadline: float,
            _content: str | None = content,
            _fin: str = fin,
            _extra: dict[str, Any] = extra,
        ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
            return _valid_envelope(_content, finish_reason=_fin, extra_message=_extra), [attempt]

        with pytest.raises(LLMError) as exc_info:
            request_plan("Задача", "Инструкция", "gpt-test-1", transport_tool_calls, time.monotonic() + 10.0)
        err = exc_info.value
        assert err.reason == "schema"
        assert err.blocked is False
        assert err.attempts == [attempt]
        assert err.usage is not None

    # Unknown or non-string finish_reason -> error / schema without TypeError, preserving usage and attempts.
    for bad_finish in ("pause_turn", [], {"reason": "stop"}, 123):
        def transport_bad_finish(
            req: dict[str, Any],
            deadline: float,
            _f: Any = bad_finish,
        ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
            return _valid_envelope("ok", finish_reason=_f), [attempt]

        with pytest.raises(LLMError) as exc_info:
            request_plan("Задача", "Инструкция", "gpt-test-1", transport_bad_finish, time.monotonic() + 10.0)
        assert exc_info.value.reason == "schema"
        assert exc_info.value.attempts == [attempt]
        assert exc_info.value.usage is not None


def test_transport_errors_non_json_timeout_body_limit_and_context_limit() -> None:
    attempt_err = {
        "attempt": 1,
        "started_utc": "2026-12-24T00:00:00Z",
        "duration_ms": 200,
        "status": "error",
        "reason": "upstream",
        "http_class": "4xx",
        "bytes_out": 90,
        "truncated": False,
    }

    # Non-JSON from transport.
    def transport_bad_json(req: dict[str, Any], deadline: float) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        raise json.JSONDecodeError("Expecting value", "<html>bad</html>", 0)

    with pytest.raises(LLMError) as exc_info:
        request_plan("Задача", "Инструкция", "gpt-test-1", transport_bad_json, time.monotonic() + 10.0)
    assert exc_info.value.reason == "schema"
    assert exc_info.value.attempts == []
    assert exc_info.value.usage is None

    # Timeout from transport.
    def transport_timeout(req: dict[str, Any], deadline: float) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        raise TimeoutError("timed out")

    with pytest.raises(LLMError) as exc_info:
        request_plan("Задача", "Инструкция", "gpt-test-1", transport_timeout, time.monotonic() + 10.0)
    assert exc_info.value.reason == "timeout"
    assert exc_info.value.attempts == []
    assert exc_info.value.usage is None

    # Body limit 128 KiB raised by transport as LLMError must not echo raw transport text or invalid usage.
    def transport_body_limit(req: dict[str, Any], deadline: float) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        raise LLMError(
            "limit",
            "HTTP body exceeded 128 KiB SECRET_TRANSPORT_TEXT",
            attempts=[attempt_err],
            usage={"actual_model": "gpt-test-1", "input_tokens": True, "output_tokens": 5, "provider_ms": None},
        )

    with pytest.raises(LLMError) as exc_info:
        request_plan("Задача", "Инструкция", "gpt-test-1", transport_body_limit, time.monotonic() + 10.0)
    assert exc_info.value.reason == "limit"
    assert exc_info.value.attempts == [attempt_err]
    assert exc_info.value.usage is None
    assert "SECRET_TRANSPORT_TEXT" not in str(exc_info.value)

    # Response body with empty attempts or >1 attempts must be rejected as schema.
    def transport_empty_attempts(req: dict[str, Any], deadline: float) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        return _valid_envelope("ok"), []

    with pytest.raises(LLMError) as exc_info:
        request_plan("Задача", "Инструкция", "gpt-test-1", transport_empty_attempts, time.monotonic() + 10.0)
    assert exc_info.value.reason == "schema"
    assert exc_info.value.attempts == []

    def transport_two_attempts(req: dict[str, Any], deadline: float) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        return _valid_envelope("ok"), [_ok_attempt(), _ok_attempt()]

    with pytest.raises(LLMError) as exc_info:
        request_plan("Задача", "Инструкция", "gpt-test-1", transport_two_attempts, time.monotonic() + 10.0)
    assert exc_info.value.reason == "schema"

    # Context limit from provider error envelope.
    def transport_context_limit(req: dict[str, Any], deadline: float) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        return {
            "error": {"code": "context_length_exceeded", "message": "raw provider message SECRET_DO_NOT_ECHO"}
        }, [attempt_err]

    with pytest.raises(LLMError) as exc_info:
        request_plan("Задача", "Инструкция", "gpt-test-1", transport_context_limit, time.monotonic() + 10.0)
    assert exc_info.value.reason == "context_limit"
    assert exc_info.value.attempts == [attempt_err]
    assert "SECRET_DO_NOT_ECHO" not in str(exc_info.value)

    # Empty attempts invariant: LLMError never attaches usage when attempts is empty.
    err_empty = LLMError(
        "ipc_unknown",
        "IPC lost",
        attempts=[],
        usage={"actual_model": "gpt-test-1", "input_tokens": 1, "output_tokens": 1, "provider_ms": None},
    )
    assert err_empty.attempts == []
    assert err_empty.usage is None


def test_content_utf8_byte_limit_boundary_and_secret_not_echoed() -> None:
    attempt = _ok_attempt()
    exact_cyrillic = "я" * (MAX_CONTENT_BYTES // 2)
    assert len(exact_cyrillic.encode("utf-8")) == MAX_CONTENT_BYTES

    def transport_ok(req: dict[str, Any], deadline: float) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        return _valid_envelope(exact_cyrillic), [attempt]

    comp, _ = request_plan("Задача", "Инструкция", "gpt-test-1", transport_ok, time.monotonic() + 10.0)
    assert comp.content == exact_cyrillic

    over_cyrillic = exact_cyrillic + "a"
    assert len(over_cyrillic.encode("utf-8")) == MAX_CONTENT_BYTES + 1

    def transport_over(req: dict[str, Any], deadline: float) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        return _valid_envelope(over_cyrillic), [attempt]

    with pytest.raises(LLMError) as exc_info:
        request_plan("Задача", "Инструкция", "gpt-test-1", transport_over, time.monotonic() + 10.0)
    err = exc_info.value
    assert err.reason == "limit"
    assert err.attempts == [attempt]
    assert err.usage is not None
    assert "яяя" not in str(err)


def test_request_payload_exact_fields_single_call_and_history_rules() -> None:
    calls: list[tuple[dict[str, Any], float]] = []
    attempt = _ok_attempt()

    def spy_transport(req: dict[str, Any], deadline: float) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        calls.append((req, deadline))
        return _valid_envelope("ok"), [attempt]

    dl = time.monotonic() + 15.0
    request_plan("Проверь репозиторий", "Системная инструкция", "gpt-test-1", spy_transport, dl)
    assert len(calls) == 1
    req, seen_dl = calls[0]
    assert seen_dl == dl
    assert set(req.keys()) == {
        "model",
        "messages",
        "n",
        "stream",
        "temperature",
        "max_completion_tokens",
    }
    assert "tools" not in req and "functions" not in req
    assert req["model"] == "gpt-test-1"
    assert req["n"] == 1
    assert req["stream"] is False
    assert req["temperature"] == 0
    assert req["max_completion_tokens"] == 1024
    assert req["messages"] == [
        {"role": "system", "content": "Системная инструкция"},
        {"role": "user", "content": "Проверь репозиторий"},
    ]
    # Empty history must not add a session context section.
    assert "Контекст предыдущего" not in req["messages"][0]["content"]

    # Non-empty history (up to 6 ops) appends exact operation names.
    calls.clear()
    hist = ("git_status", "api_status", "create_file", "git_log", "list_files", "read_text")
    request_plan("Повтори проверку сервиса", "Системная инструкция", "gpt-test-1", spy_transport, dl, history=hist)
    assert len(calls) == 1
    sys_content = calls[0][0]["messages"][0]["content"]
    assert "git_status, api_status, create_file, git_log, list_files, read_text" in sys_content

    # Reject unknown operation, 7th item, non-tuple, and byte-limit boundaries with 0 calls.
    calls.clear()
    with pytest.raises(LLMError) as exc_info:
        request_plan("Задача", "Инструкция", "gpt-test-1", spy_transport, dl, history=("rm_rf",))
    assert exc_info.value.reason == "policy"
    assert exc_info.value.blocked is True

    with pytest.raises(LLMError) as exc_info:
        request_plan("Задача", "Инструкция", "gpt-test-1", spy_transport, dl, history=("git_status",) * 7)
    assert exc_info.value.reason == "input"

    with pytest.raises(LLMError) as exc_info:
        request_plan("Задача", "Инструкция", "gpt-test-1", spy_transport, dl, history=["git_status"])  # type: ignore[arg-type]
    assert exc_info.value.reason == "input"

    # UTF-8 boundary for system + history section (8192 ok, 8193 fails).
    header_plus_hist = "\n\nКонтекст предыдущего успешного плана (только имена операций, без прав): git_status"
    overhead = len(header_plus_hist.encode("utf-8"))
    exact_sys = "a" * (MAX_SYSTEM_BYTES - overhead)
    request_plan("Задача", exact_sys, "gpt-test-1", spy_transport, dl, history=("git_status",))
    assert len(calls) == 1

    calls.clear()
    with pytest.raises(LLMError) as exc_info:
        request_plan("Задача", exact_sys + "b", "gpt-test-1", spy_transport, dl, history=("git_status",))
    assert exc_info.value.reason == "limit"

    # UTF-8 boundary for task (4096 ok, 4097 fails).
    exact_task = "я" * (MAX_TASK_BYTES // 2)
    assert len(exact_task.encode("utf-8")) == MAX_TASK_BYTES
    request_plan(exact_task, "Инструкция", "gpt-test-1", spy_transport, dl)
    assert len(calls) == 1

    calls.clear()
    with pytest.raises(LLMError) as exc_info:
        request_plan(exact_task + "a", "Инструкция", "gpt-test-1", spy_transport, dl)
    assert exc_info.value.reason == "limit"
    assert len(calls) == 0


@pytest.mark.parametrize(
    "secret_payload",
    [
        "Используй ключ sk-proj-1234567890abcdef1234567890",
        "Токен ghp_abcdefghijklmnopqrstuvwxyz123456",
        "AWS AKIAIOSFODNN7EXAMPLE",
        "-----BEGIN PRIVATE KEY-----\nabc",
        "Authorization: Bearer abcdefghijklmnopqrstuvwxyz1234",
        "LLM_API_KEY=super_secret_value_12345",
        "GATEWAY_IPC_TOKEN=local_token_12345",
        '{"API_KEY":"super_secret_value_12345"}',
        '{"PASSWORD":"abc,defghijk"}',
    ],
)
def test_secret_detection_blocks_before_transport_and_hides_input(secret_payload: str) -> None:
    transport_called = False

    def fail_transport(req: dict[str, Any], deadline: float) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        nonlocal transport_called
        transport_called = True
        raise AssertionError("Transport must not be called for blocked requests")

    dl = time.monotonic() + 10.0
    with pytest.raises(LLMError) as exc_info:
        request_plan(secret_payload, "Инструкция", "gpt-test-1", fail_transport, dl)
    err = exc_info.value
    assert err.reason == "policy"
    assert err.blocked is True
    assert err.attempts == []
    assert err.usage is None
    assert secret_payload not in str(err)
    assert not transport_called

    with pytest.raises(LLMError) as exc_info:
        request_plan("Задача", secret_payload, "gpt-test-1", fail_transport, dl)
    assert exc_info.value.reason == "policy"
    assert exc_info.value.blocked is True
    assert secret_payload not in str(exc_info.value)
    assert not transport_called


def test_secret_like_model_identifier_blocked_before_transport() -> None:
    def fail_transport(req: dict[str, Any], deadline: float) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        raise AssertionError("Transport must not be called")

    with pytest.raises(LLMError) as exc_info:
        request_plan("Задача", "Инструкция", "sk-proj-1234567890abcdef1234567890", fail_transport, time.monotonic() + 10.0)
    assert exc_info.value.reason == "policy"
    assert exc_info.value.blocked is True
    assert "sk-proj-" not in str(exc_info.value)

    # Secret-like actual_model in response must be rejected and dropped from usage.
    attempt = _ok_attempt()

    def transport_secret_model(req: dict[str, Any], deadline: float) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        return _valid_envelope("ok", model="sk-proj-1234567890abcdef1234567890"), [attempt]

    with pytest.raises(LLMError) as exc_info:
        request_plan("Задача", "Инструкция", "gpt-test-1", transport_secret_model, time.monotonic() + 10.0)
    assert exc_info.value.reason == "schema"
    assert exc_info.value.attempts == [attempt]
    assert exc_info.value.usage is None


@pytest.mark.parametrize("bad_deadline", [True, float("nan"), float("inf"), float("-inf"), 10**400, "10"])
def test_invalid_or_expired_deadline_rejected_before_transport(bad_deadline: Any) -> None:
    def fail_transport(req: dict[str, Any], deadline: float) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        raise AssertionError("Transport must not be called")

    with pytest.raises(LLMError) as exc_info:
        request_plan("Задача", "Инструкция", "gpt-test-1", fail_transport, bad_deadline)
    assert exc_info.value.reason == "input"
    assert exc_info.value.attempts == []

    with pytest.raises(LLMError) as exc_info:
        request_plan("Задача", "Инструкция", "gpt-test-1", fail_transport, time.monotonic() - 0.1)
    assert exc_info.value.reason == "timeout"
    assert exc_info.value.attempts == []

import json
import math
import re
import time
from dataclasses import dataclass
from typing import Any, Callable

MAX_SYSTEM_BYTES = 8 * 1024
MAX_TASK_BYTES = 4 * 1024
MAX_CONTENT_BYTES = 16 * 1024
MAX_HISTORY_OPS = 6
DEFAULT_MAX_COMPLETION_TOKENS = 1024
DEFAULT_TEMPERATURE = 0
_MAX_SQLITE_INT = (1 << 63) - 1

ALLOWED_HISTORY_OPS = frozenset({
    "git_status",
    "git_log",
    "list_files",
    "read_text",
    "create_file",
    "api_status",
})

_SAFE_REASON_MESSAGES: dict[str, str] = {
    "refused": "Model refused to fulfill the request",
    "policy": "LLM request or response was blocked by policy",
    "input": "Invalid LLM request input",
    "schema": "Invalid LLM response format",
    "truncated": "LLM response was truncated due to token limit",
    "io": "I/O error during LLM call",
    "exists": "Resource conflict during LLM call",
    "git_ownership": "Repository ownership check failed",
    "git_exit": "Git error during request",
    "timeout": "LLM request timed out",
    "limit": "LLM request or response exceeded size limit",
    "upstream": "LLM provider returned an upstream error",
    "storage": "Storage error during LLM call",
    "internal": "Internal error during LLM call",
    "interrupted": "LLM call was interrupted",
    "preview": "Preview mode stopped execution",
    "ipc_unknown": "IPC transport state is unknown",
    "rate_limit": "Provider rate limit exceeded",
    "context_limit": "Request exceeded model context limit",
}

_MODEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}$")
_HISTORY_HEADER = "\n\nКонтекст предыдущего успешного плана (только имена операций, без прав): "

_SECRET_PATTERNS = (
    re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"),
    re.compile(r"\bsk-(?:proj-|ant-|or-v1-)?[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9_]{20,}|github_pat_[A-Za-z0-9_]{20,})\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b"),
    re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{10,}\b"),
    re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"),
    re.compile(r"(?i)\b(?:Bearer|Basic)\s+[A-Za-z0-9._~+/=-]{16,}"),
    re.compile(
        r"(?i)(?:['\"])?\b(?:GATEWAY_IPC_TOKEN|LLM_API_KEY|OPENAI_API_KEY|API_KEY|"
        r"SECRET_KEY|ACCESS_TOKEN|AUTH_TOKEN|PRIVATE_KEY|PASSWORD)\b"
        r"(?:['\"])?\s*[:=]\s*(?:\"[^\"]{8,}\"|'[^']{8,}'|[^\s'\"]{8,})"
    ),
)


@dataclass(frozen=True)
class Completion:
    content: str
    model: str
    input_tokens: int | None
    output_tokens: int | None
    finish: str
    provider_ms: int | None = None


class LLMError(Exception):
    def __init__(
        self,
        reason: str,
        message: str,
        *,
        blocked: bool = False,
        auth_error: bool = False,
        kind: str | None = None,
        attempts: list[dict[str, Any]] | None = None,
        usage: dict[str, Any] | None = None,
    ) -> None:
        if reason not in _SAFE_REASON_MESSAGES:
            raise ValueError(f"Unsupported LLMError reason: {reason}")
        super().__init__(message)
        self.reason = reason
        self.blocked = blocked
        self.auth_error = auth_error
        self.kind = kind
        self.attempts: list[dict[str, Any]] = list(attempts) if attempts else []
        # Usage can only be attached when at least one upstream attempt occurred.
        self.usage: dict[str, Any] | None = (
            dict(usage) if (usage is not None and self.attempts) else None
        )


def _contains_secret(text: str) -> bool:
    return any(pattern.search(text) is not None for pattern in _SECRET_PATTERNS)


def _is_valid_model_id(value: Any) -> bool:
    return (
        isinstance(value, str)
        and _MODEL_RE.fullmatch(value) is not None
        and not _contains_secret(value)
    )


def _encode_strict_utf8(value: Any, field_name: str) -> bytes:
    if not isinstance(value, str):
        raise LLMError("input", f"{field_name} must be a string")
    if "\x00" in value:
        raise LLMError("input", f"{field_name} must not contain NUL bytes")
    try:
        return value.encode("utf-8", errors="strict")
    except UnicodeEncodeError:
        raise LLMError("input", f"{field_name} contains invalid Unicode") from None


def _build_system_message(system: str, history: tuple[str, ...]) -> str:
    sys_bytes = _encode_strict_utf8(system, "system")
    if not system.strip():
        raise LLMError("input", "System prompt must not be blank")
    if _contains_secret(system):
        raise LLMError("policy", "System prompt blocked: suspected secret detected", blocked=True)

    if not isinstance(history, tuple):
        raise LLMError("input", "Session history must be a tuple of operation names")
    if len(history) > MAX_HISTORY_OPS:
        raise LLMError("input", "Session history exceeds 6 operations")

    if not history:
        if len(sys_bytes) > MAX_SYSTEM_BYTES:
            raise LLMError("limit", "System prompt exceeds 8 KiB limit")
        return system

    for op in history:
        if not isinstance(op, str):
            raise LLMError("input", "Session history entries must be strings")
        if op not in ALLOWED_HISTORY_OPS:
            raise LLMError("policy", "Unsupported operation in session history", blocked=True)

    full_system = f"{system}{_HISTORY_HEADER}{', '.join(history)}"
    if len(full_system.encode("utf-8", errors="strict")) > MAX_SYSTEM_BYTES:
        raise LLMError("limit", "System prompt with session history exceeds 8 KiB limit")
    return full_system


def _validate_optional_int(value: Any) -> tuple[int | None, bool]:
    if value is None:
        return None, True
    if isinstance(value, bool) or not isinstance(value, int) or value < 0 or value > _MAX_SQLITE_INT:
        return None, False
    return value, True


def _normalize_usage_dict(raw_usage: Any) -> dict[str, Any] | None:
    if not isinstance(raw_usage, dict):
        return None
    actual_model = raw_usage.get("actual_model")
    if not _is_valid_model_id(actual_model):
        return None
    input_tokens, ok_in = _validate_optional_int(raw_usage.get("input_tokens"))
    output_tokens, ok_out = _validate_optional_int(raw_usage.get("output_tokens"))
    provider_ms, ok_ms = _validate_optional_int(raw_usage.get("provider_ms"))
    if not (ok_in and ok_out and ok_ms):
        return None
    return {
        "actual_model": actual_model,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "provider_ms": provider_ms,
    }


def _extract_usage(
    body: dict[str, Any],
) -> tuple[str | None, dict[str, Any] | None, bool]:
    raw_model = body.get("model")
    actual_model = raw_model if _is_valid_model_id(raw_model) else None

    raw_usage = body.get("usage")
    if raw_usage is None:
        return actual_model, None, False
    if not isinstance(raw_usage, dict):
        return actual_model, None, True

    input_tokens, ok_in = _validate_optional_int(raw_usage.get("prompt_tokens"))
    output_tokens, ok_out = _validate_optional_int(raw_usage.get("completion_tokens"))
    provider_ms, ok_ms = _validate_optional_int(raw_usage.get("provider_ms"))
    if not (ok_in and ok_out and ok_ms):
        return actual_model, None, True

    if actual_model is None:
        return actual_model, None, False

    usage_dict: dict[str, Any] = {
        "actual_model": actual_model,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "provider_ms": provider_ms,
    }
    return actual_model, usage_dict, False


def _validate_attempts(raw_attempts: Any, *, require_non_empty: bool = False) -> list[dict[str, Any]]:
    if not isinstance(raw_attempts, list):
        raise LLMError("schema", "Transport attempts must be a list")
    if len(raw_attempts) > 1:
        raise LLMError("schema", "LLM request allows at most one upstream attempt")
    if require_non_empty and not raw_attempts:
        raise LLMError("schema", "Transport returned a response body without attempt metadata")
    for item in raw_attempts:
        if not isinstance(item, dict):
            raise LLMError("schema", "Each transport attempt must be a dict")
    return list(raw_attempts)


def _validate_deadline(deadline: Any) -> float:
    if isinstance(deadline, bool) or not isinstance(deadline, (int, float)):
        raise LLMError("input", "Deadline must be a finite number")
    try:
        numeric = float(deadline)
    except OverflowError:
        raise LLMError("input", "Deadline must be a finite number") from None
    if not math.isfinite(numeric):
        raise LLMError("input", "Deadline must be a finite number")
    if numeric <= time.monotonic():
        raise LLMError("timeout", "LLM request deadline already expired")
    return numeric


def _check_provider_error(
    body: dict[str, Any],
    attempts: list[dict[str, Any]],
    usage: dict[str, Any] | None,
) -> None:
    err = body.get("error")
    if err is None:
        return
    if not isinstance(err, dict):
        raise LLMError("schema", "Invalid error field in LLM response", attempts=attempts, usage=usage)
    code = str(err.get("code") or "").lower()
    err_type = str(err.get("type") or "").lower()
    err_msg = str(err.get("message") or "").lower()
    if (
        "context_length" in code
        or "context_limit" in code
        or "context_length" in err_type
        or "maximum context length" in err_msg
    ):
        raise LLMError("context_limit", "Request exceeded model context limit", attempts=attempts, usage=usage)
    if "rate_limit" in code or "rate_limit" in err_type:
        raise LLMError("rate_limit", "Provider rate limit exceeded", attempts=attempts, usage=usage)
    raise LLMError("upstream", "Provider returned an error response", attempts=attempts, usage=usage)


def request_plan(
    task: str,
    system: str,
    model: str,
    complete: Callable[[dict[str, Any], float], tuple[dict[str, Any], list[dict[str, Any]]]],
    deadline: float,
    history: tuple[str, ...] = (),
) -> tuple[Completion, list[dict[str, Any]]]:
    task_bytes = _encode_strict_utf8(task, "task")
    if not task.strip():
        raise LLMError("input", "Task text must not be blank")
    if len(task_bytes) > MAX_TASK_BYTES:
        raise LLMError("limit", "Task text exceeds 4 KiB limit")
    if _contains_secret(task):
        raise LLMError("policy", "Task blocked: suspected secret or credential detected", blocked=True)

    full_system = _build_system_message(system, history)

    if not isinstance(model, str) or _MODEL_RE.fullmatch(model) is None:
        raise LLMError("input", "Invalid model identifier")
    if _contains_secret(model):
        raise LLMError("policy", "Model identifier blocked: suspected secret detected", blocked=True)
    if not callable(complete):
        raise LLMError("input", "Transport complete must be callable")
    valid_deadline = _validate_deadline(deadline)

    request_body: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": full_system},
            {"role": "user", "content": task},
        ],
        "n": 1,
        "stream": False,
        "temperature": DEFAULT_TEMPERATURE,
        "max_completion_tokens": DEFAULT_MAX_COMPLETION_TOKENS,
    }

    try:
        result = complete(request_body, valid_deadline)
    except LLMError as error:
        validated_attempts = _validate_attempts(error.attempts)
        safe_usage = _normalize_usage_dict(error.usage) if validated_attempts else None
        safe_message = _SAFE_REASON_MESSAGES[error.reason]
        raise LLMError(
            error.reason,
            safe_message,
            blocked=error.blocked,
            auth_error=error.auth_error,
            kind=error.kind,
            attempts=validated_attempts,
            usage=safe_usage,
        ) from None
    except TimeoutError:
        raise LLMError("timeout", "LLM request timed out") from None
    except json.JSONDecodeError:
        raise LLMError("schema", "LLM response is not valid JSON") from None

    if not isinstance(result, tuple) or len(result) != 2:
        raise LLMError("schema", "Transport must return a (body, attempts) tuple")

    body, raw_attempts = result
    attempts = _validate_attempts(raw_attempts, require_non_empty=True)
    if not isinstance(body, dict):
        raise LLMError("schema", "LLM response body must be a JSON object", attempts=attempts)

    actual_model, usage_dict, usage_invalid = _extract_usage(body)
    _check_provider_error(body, attempts, usage_dict)

    choices = body.get("choices")
    if not isinstance(choices, list) or len(choices) != 1:
        raise LLMError(
            "schema",
            "LLM response must contain exactly one choice",
            attempts=attempts,
            usage=usage_dict,
        )
    choice = choices[0]
    if not isinstance(choice, dict):
        raise LLMError("schema", "LLM choice must be an object", attempts=attempts, usage=usage_dict)
    message = choice.get("message")
    if not isinstance(message, dict):
        raise LLMError("schema", "LLM choice must contain a message object", attempts=attempts, usage=usage_dict)
    if message.get("role") != "assistant":
        raise LLMError("schema", "LLM message role must be assistant", attempts=attempts, usage=usage_dict)

    if actual_model is None or actual_model != model:
        raise LLMError(
            "schema",
            "LLM response model does not match requested model",
            kind="model_mismatch",
            attempts=attempts,
            usage=usage_dict,
        )

    finish_reason = choice.get("finish_reason")
    if finish_reason is not None and not isinstance(finish_reason, str):
        raise LLMError(
            "schema",
            "Invalid finish_reason type in LLM response",
            attempts=attempts,
            usage=usage_dict,
        )

    tool_calls = message.get("tool_calls")
    has_invalid_tool_calls = (
        (tool_calls is not None and (not isinstance(tool_calls, list) or len(tool_calls) > 0))
        or message.get("function_call") is not None
        or finish_reason in {"tool_calls", "function_call"}
    )
    if has_invalid_tool_calls:
        raise LLMError(
            "schema",
            "Native tool calls are not allowed in LLM response",
            attempts=attempts,
            usage=usage_dict,
        )

    refusal = message.get("refusal")
    if refusal is not None and not isinstance(refusal, str):
        raise LLMError("schema", "Invalid refusal field in LLM response", attempts=attempts, usage=usage_dict)
    if finish_reason == "content_filter":
        raise LLMError(
            "policy",
            "Provider content filter blocked the response",
            blocked=True,
            kind="content_filter",
            attempts=attempts,
            usage=usage_dict,
        )
    if refusal and refusal.strip():
        raise LLMError(
            "refused",
            "Model refused to fulfill the request",
            blocked=True,
            kind="refusal",
            attempts=attempts,
            usage=usage_dict,
        )
    if finish_reason == "length":
        raise LLMError(
            "truncated",
            "LLM response was truncated due to token limit",
            attempts=attempts,
            usage=usage_dict,
        )
    if finish_reason != "stop":
        raise LLMError(
            "schema",
            "Unexpected finish_reason in LLM response",
            attempts=attempts,
            usage=usage_dict,
        )

    if usage_invalid:
        raise LLMError(
            "schema",
            "Invalid usage counters in LLM response",
            attempts=attempts,
            usage=None,
        )

    content = message.get("content")
    if not isinstance(content, str):
        raise LLMError(
            "schema",
            "LLM message content must be a string",
            attempts=attempts,
            usage=usage_dict,
        )
    try:
        encoded_content = content.encode("utf-8", errors="strict")
    except UnicodeEncodeError:
        raise LLMError(
            "schema",
            "LLM message content contains invalid Unicode",
            attempts=attempts,
            usage=usage_dict,
        ) from None
    if len(encoded_content) > MAX_CONTENT_BYTES:
        raise LLMError(
            "limit",
            "LLM message content exceeds 16 KiB limit",
            attempts=attempts,
            usage=usage_dict,
        )

    completion = Completion(
        content=content,
        model=actual_model,
        input_tokens=usage_dict["input_tokens"] if usage_dict is not None else None,
        output_tokens=usage_dict["output_tokens"] if usage_dict is not None else None,
        finish="stop",
        provider_ms=usage_dict["provider_ms"] if usage_dict is not None else None,
    )
    return completion, attempts

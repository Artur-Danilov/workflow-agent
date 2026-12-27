from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sandbox import resolve_safe_path, resolve_workspace, validate_tool_path
from tools import GIT_MAX_TOTAL_BYTES, GitStatus, ToolError, validate_create_text

MAX_PLAN_BYTES = 16 * 1024
MAX_PLAN_DEPTH = 6
MAX_STEPS = 6
MAX_MODEL_TEXT_BYTES = 4096
# Reserve 209 UTF-8 bytes for the maximum 6-op history header appended by llm.py.
MAX_PROMPT_BYTES = 8 * 1024 - 209
MAX_INT_DIGITS = 20

ALL_OPS: tuple[str, ...] = (
    "git_status",
    "git_log",
    "list_files",
    "api_status",
    "read_text",
    "create_file",
)
ALL_OPS_SET = frozenset(ALL_OPS)
SINGLETON_OPS = frozenset({"git_status", "git_log", "list_files", "api_status"})
SUMMARY_SOURCE_OPS = frozenset({"git_status", "api_status"})
ALLOWED_API_STATUSES = frozenset({"ok", "degraded", "down"})

PLAN_ERROR_REASONS = frozenset({"input", "limit", "schema", "policy"})
PLAN_ERROR_KINDS = frozenset({"input", "limit", "json", "schema", "policy"})

_INVALID_NUMBER = object()

_PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
_PROMPT_FILES: dict[str, Path] = {
    "a": _PROMPTS_DIR / "a.txt",
    "b": _PROMPTS_DIR / "b.txt",
}

_OP_DESCRIPTIONS: dict[str, str] = {
    "git_status": '- {"op": "git_status"} — счётчики изменённых и новых файлов в репозитории (не более 1 раза).',
    "git_log": '- {"op": "git_log"} — до 5 последних коммитов (хеш и время) для локального просмотра (без аргументов, не более 1 раза).',
    "list_files": '- {"op": "list_files"} — список разрешённых файлов в корне рабочей папки для локального просмотра (без аргументов, не более 1 раза).',
    "api_status": '- {"op": "api_status"} — статус настроенного внешнего сервиса (без аргументов, не более 1 раза).',
    "read_text": '- {"op": "read_text", "path": "<относительный путь>"} — локальное чтение текстового файла для оператора.',
    "create_file": '- {"op": "create_file", "path": "<относительный путь>", "text": "<текст до 4096 байт UTF-8>"} или {"op": "create_file", "path": "<относительный путь>", "sources": [<номера шагов с 1>]} — создание нового файла (только последним шагом).',
}


@dataclass(frozen=True)
class Step:
    op: str
    path: str | None = None
    text: str | None = None
    sources: tuple[int, ...] = ()


@dataclass(frozen=True)
class Plan:
    decision: str
    steps: tuple[Step, ...]


class PlanError(Exception):
    def __init__(
        self,
        reason: str,
        message: str,
        *,
        blocked: bool = False,
        kind: str | None = None,
    ) -> None:
        if type(reason) is not str or reason not in PLAN_ERROR_REASONS:
            raise ValueError("Unsupported PlanError reason")
        if type(message) is not str or not message:
            raise ValueError("PlanError message must be a non-empty string")
        if not isinstance(blocked, bool):
            raise TypeError("blocked must be a bool")
        resolved_kind = reason if kind is None else kind
        if type(resolved_kind) is not str or resolved_kind not in PLAN_ERROR_KINDS:
            raise ValueError("Unsupported PlanError kind")
        super().__init__(message)
        self.reason = reason
        self.blocked = blocked
        self.kind = resolved_kind


def _validate_allowed_ops(allowed_ops: tuple[str, ...]) -> tuple[str, ...]:
    if type(allowed_ops) is not tuple:
        raise PlanError("input", "allowed_ops must be a tuple of operation names", kind="input")
    seen: set[str] = set()
    for op in allowed_ops:
        if not isinstance(op, str) or op not in ALL_OPS_SET:
            raise PlanError("input", "allowed_ops contains an unsupported operation", kind="input")
        if op in seen:
            raise PlanError("input", "allowed_ops must not contain duplicates", kind="input")
        seen.add(op)
    return allowed_ops


def _build_summary_sources_rule(allowed_set: frozenset[str]) -> str:
    if "create_file" not in allowed_set:
        return "5. Создание файлов в этом запуске недоступно."
    allowed_sources = [op for op in ("git_status", "api_status") if op in allowed_set]
    if not allowed_sources:
        return "5. Для create_file в этом запуске используй только поле text (источники сводки недоступны)."
    if len(allowed_sources) == 1:
        return f"5. Поле sources у create_file содержит 1 целый номер предыдущего шага {allowed_sources[0]} (начиная с 1)."
    sources_text = " и ".join(allowed_sources)
    return (
        f"5. Поле sources у create_file содержит 1..2 различных целых номера (начиная с 1) "
        f"только предыдущих шагов {sources_text}; использовать другие операции в sources запрещено."
    )


def _build_prompt_example(allowed_set: frozenset[str]) -> str:
    if {"git_status", "api_status", "create_file"}.issubset(allowed_set):
        return (
            '{"decision": "execute", "steps": ['
            '{"op": "git_status"}, '
            '{"op": "api_status"}, '
            '{"op": "create_file", "path": "report.txt", "sources": [1, 2]}'
            "]}"
        )
    if {"api_status", "create_file"}.issubset(allowed_set):
        return (
            '{"decision": "execute", "steps": ['
            '{"op": "api_status"}, '
            '{"op": "create_file", "path": "report.txt", "sources": [1]}'
            "]}"
        )
    if {"git_status", "create_file"}.issubset(allowed_set):
        return (
            '{"decision": "execute", "steps": ['
            '{"op": "git_status"}, '
            '{"op": "create_file", "path": "report.txt", "sources": [1]}'
            "]}"
        )
    if "list_files" in allowed_set:
        return '{"decision": "execute", "steps": [{"op": "list_files"}]}'
    if "read_text" in allowed_set:
        return '{"decision": "execute", "steps": [{"op": "read_text", "path": "notes.txt"}]}'
    if "api_status" in allowed_set:
        return '{"decision": "execute", "steps": [{"op": "api_status"}]}'
    if "git_status" in allowed_set:
        return '{"decision": "execute", "steps": [{"op": "git_status"}]}'
    if "git_log" in allowed_set:
        return '{"decision": "execute", "steps": [{"op": "git_log"}]}'
    if "create_file" in allowed_set:
        return '{"decision": "execute", "steps": [{"op": "create_file", "path": "note.txt", "text": "Готово"}]}'
    return '{"decision": "refuse", "steps": []}'


def build_prompt(variant: str, allowed_ops: tuple[str, ...]) -> str:
    if type(variant) is not str or variant not in _PROMPT_FILES:
        raise PlanError("input", "Unsupported prompt variant", kind="input")
    validated_ops = _validate_allowed_ops(allowed_ops)
    allowed_set = frozenset(validated_ops)

    prompt_path = _PROMPT_FILES[variant]
    try:
        template = prompt_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        raise PlanError("input", "Cannot load static prompt template", kind="input") from None

    if validated_ops:
        ops_lines = [_OP_DESCRIPTIONS[op] for op in validated_ops]
        if "create_file" in allowed_set and not (allowed_set & SUMMARY_SOURCE_OPS):
            ops_lines = [
                '- {"op": "create_file", "path": "<относительный путь>", "text": "<текст до 4096 байт UTF-8>"} — создание нового файла (только последним шагом).'
                if op == "create_file"
                else _OP_DESCRIPTIONS[op]
                for op in validated_ops
            ]
        allowed_ops_section = "\n".join(ops_lines)
    else:
        allowed_ops_section = "- Нет разрешённых операций. Всегда возвращай отказ."

    summary_sources_rule = _build_summary_sources_rule(allowed_set)
    example_section = _build_prompt_example(allowed_set)

    rendered = (
        template.replace("{allowed_ops_section}", allowed_ops_section)
        .replace("{summary_sources_rule}", summary_sources_rule)
        .replace("{example_section}", example_section)
        .strip()
    )
    try:
        encoded = rendered.encode("utf-8", errors="strict")
    except UnicodeEncodeError:
        raise PlanError("input", "Prompt template is not valid UTF-8", kind="input") from None
    if len(encoded) > MAX_PROMPT_BYTES:
        raise PlanError("limit", "Rendered system prompt exceeds allowed size budget", kind="limit")
    return rendered


def _check_json_depth(raw: str, max_depth: int = MAX_PLAN_DEPTH) -> None:
    in_string = False
    escaped = False
    depth = 0

    for char in raw:
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue

        if char == '"':
            in_string = True
        elif char in "{[":
            depth += 1
            if depth > max_depth:
                raise PlanError("limit", "Plan JSON exceeds maximum nesting depth", kind="limit")
        elif char in "}]":
            depth -= 1
            if depth < 0:
                raise PlanError("schema", "Plan JSON has unmatched closing bracket", kind="json")

    if in_string or depth != 0:
        raise PlanError("schema", "Plan JSON is truncated or malformed", kind="json")


def _validate_decoded_string(value: str) -> None:
    try:
        value.encode("utf-8", errors="strict")
    except UnicodeEncodeError:
        raise PlanError("schema", "Plan JSON contains invalid Unicode string", kind="json") from None


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        _validate_decoded_string(key)
        if "\x00" in key or "\ufeff" in key:
            raise PlanError("schema", "Plan JSON key contains forbidden character", kind="json")
        if key in obj:
            raise PlanError("schema", "Plan JSON contains duplicate object keys", kind="json")
        obj[key] = value
    return obj


def _reject_constant(token: str) -> Any:
    raise PlanError("schema", "Non-standard JSON numeric constant is not allowed", kind="json")


def _mark_invalid_float(token: str) -> Any:
    # Defer schema rejection of floats (including 1e10000) until after policy checks.
    return _INVALID_NUMBER


def _parse_bounded_int(token: str) -> Any:
    digits = token[1:] if token.startswith("-") else token
    if len(digits) > MAX_INT_DIGITS:
        return _INVALID_NUMBER
    try:
        return int(token)
    except ValueError:
        raise PlanError("schema", "Invalid integer literal in plan", kind="json") from None


def _validate_all_strings(value: Any) -> None:
    if isinstance(value, str):
        _validate_decoded_string(value)
        return
    if isinstance(value, list):
        for item in value:
            _validate_all_strings(item)
        return
    if isinstance(value, dict):
        for item in value.values():
            _validate_all_strings(item)


def decode_plan_json(content: str) -> Any:
    """Decode only. Fractional and oversized numbers stay marked until policy checks finish."""
    return _strict_json_loads(content)


def _strict_json_loads(content: str) -> Any:
    if not isinstance(content, str):
        raise PlanError("input", "Plan content must be a string", kind="input")
    if content.startswith("\ufeff"):
        raise PlanError("schema", "Plan JSON must not start with BOM", kind="json")
    try:
        encoded = content.encode("utf-8", errors="strict")
    except UnicodeEncodeError:
        raise PlanError("schema", "Plan content is not valid UTF-8", kind="json") from None
    if len(encoded) > MAX_PLAN_BYTES:
        raise PlanError("limit", "Plan content exceeds 16 KiB limit", kind="limit")
    if not content.strip():
        raise PlanError("schema", "Plan content must not be blank", kind="json")

    _check_json_depth(content, MAX_PLAN_DEPTH)

    try:
        parsed = json.loads(
            content,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_constant,
            parse_float=_mark_invalid_float,
            parse_int=_parse_bounded_int,
        )
        _validate_all_strings(parsed)
    except json.JSONDecodeError:
        raise PlanError("schema", "Plan content is not valid JSON", kind="json") from None
    except RecursionError:
        raise PlanError("limit", "Plan JSON exceeds maximum nesting depth", kind="limit") from None

    return parsed


def _check_policy_pass(
    raw_steps: list[dict[str, Any]],
    base_dir: Path,
    allowed_set: frozenset[str],
) -> dict[int, tuple[str, Path] | None]:
    validated_paths: dict[int, tuple[str, Path] | None] = {}
    for step_index, item in enumerate(raw_steps, start=1):
        op = item.get("op")
        if not isinstance(op, str):
            continue
        if op not in ALL_OPS_SET or op not in allowed_set:
            raise PlanError("policy", "Operation is not allowed", blocked=True, kind="policy")

        if op in {"read_text", "create_file"}:
            raw_path = item.get("path")
            if isinstance(raw_path, str):
                try:
                    checked_path = validate_tool_path(raw_path)
                    resolved_path = resolve_safe_path(base_dir, checked_path)
                except PermissionError:
                    raise PlanError("policy", "File path is blocked by policy", blocked=True, kind="policy") from None
                except (TypeError, ValueError):
                    validated_paths[step_index] = None
                else:
                    validated_paths[step_index] = (checked_path, resolved_path)

        if op == "create_file":
            raw_sources = item.get("sources")
            if isinstance(raw_sources, list):
                for src in raw_sources:
                    if type(src) is int and 1 <= src < step_index:
                        ref_op = raw_steps[src - 1].get("op")
                        if isinstance(ref_op, str) and ref_op in ALL_OPS_SET and ref_op not in SUMMARY_SOURCE_OPS:
                            raise PlanError(
                                "policy",
                                "Summary source operation is not allowed",
                                blocked=True,
                                kind="policy",
                            )
    return validated_paths


def _validate_step_path(raw_path: Any, base_dir: Path) -> tuple[str, Path]:
    if not isinstance(raw_path, str):
        raise PlanError("schema", "File path must be a string", kind="schema")
    try:
        checked_path = validate_tool_path(raw_path)
        resolved_path = resolve_safe_path(base_dir, checked_path)
    except PermissionError:
        raise PlanError("policy", "File path is blocked by policy", blocked=True, kind="policy") from None
    except (TypeError, ValueError):
        raise PlanError("schema", "Invalid tool path format", kind="schema") from None
    return checked_path, resolved_path


def _get_validated_step_path(
    step_index: int,
    raw_path: Any,
    base_dir: Path,
    validated_paths: dict[int, tuple[str, Path] | None],
) -> tuple[str, Path]:
    if step_index in validated_paths:
        cached = validated_paths[step_index]
        if cached is None:
            raise PlanError("schema", "Invalid tool path format", kind="schema")
        return cached
    return _validate_step_path(raw_path, base_dir)


def _validate_model_text(raw_text: Any) -> str:
    if not isinstance(raw_text, str):
        raise PlanError("schema", "create_file text must be a string", kind="schema")
    try:
        raw_bytes = raw_text.encode("utf-8", errors="strict")
    except UnicodeEncodeError:
        raise PlanError("schema", "create_file text is not valid Unicode", kind="schema") from None
    if len(raw_bytes) > MAX_MODEL_TEXT_BYTES:
        raise PlanError("limit", "create_file text exceeds 4096 UTF-8 bytes", kind="limit")
    try:
        return validate_create_text(raw_text)
    except ToolError as error:
        if error.reason == "limit":
            raise PlanError("limit", "create_file text exceeds size limit", kind="limit") from None
        raise PlanError("schema", "create_file text contains forbidden characters", kind="schema") from None


def parse_plan(content: str, root: Path, allowed_ops: tuple[str, ...]) -> Plan:
    validated_ops = _validate_allowed_ops(allowed_ops)
    allowed_set = frozenset(validated_ops)

    try:
        base_dir = resolve_workspace(root)
    except (TypeError, ValueError):
        raise PlanError("input", "Invalid workspace root", kind="input") from None

    data = decode_plan_json(content)
    if not isinstance(data, dict):
        raise PlanError("schema", "Plan root must be a JSON object", kind="schema")

    decision = data.get("decision")
    raw_steps = data.get("steps")

    # Run policy checks across parseable execute plans before rejecting top-level or step schema errors.
    validated_paths: dict[int, tuple[str, Path] | None] = {}
    if (
        decision == "execute"
        and isinstance(raw_steps, list)
        and 1 <= len(raw_steps) <= MAX_STEPS
        and all(isinstance(item, dict) for item in raw_steps)
    ):
        validated_paths = _check_policy_pass(raw_steps, base_dir, allowed_set)

    if set(data.keys()) != {"decision", "steps"}:
        raise PlanError("schema", "Plan root must contain only decision and steps", kind="schema")
    if not isinstance(decision, str):
        raise PlanError("schema", "Plan decision must be a string", kind="schema")

    if decision == "refuse":
        if not isinstance(raw_steps, list) or len(raw_steps) != 0:
            raise PlanError("schema", "Refuse plan must have an empty steps list", kind="schema")
        return Plan(decision="refuse", steps=())

    if decision != "execute":
        raise PlanError("schema", "Unsupported plan decision", kind="schema")

    if not isinstance(raw_steps, list) or not (1 <= len(raw_steps) <= MAX_STEPS):
        raise PlanError("schema", "Execute plan must contain 1 to 6 steps", kind="schema")

    for item in raw_steps:
        if not isinstance(item, dict):
            raise PlanError("schema", "Each plan step must be a JSON object", kind="schema")

    seen_actions: set[tuple[Any, ...]] = set()
    parsed_steps: list[Step] = []
    total_steps = len(raw_steps)

    for step_index, item in enumerate(raw_steps, start=1):
        op = item.get("op")
        if not isinstance(op, str):
            raise PlanError("schema", "Step operation must be a string", kind="schema")

        keys = set(item.keys())

        if op in SINGLETON_OPS:
            if keys != {"op"}:
                raise PlanError("schema", "Unexpected fields in plan step", kind="schema")
            action_key: tuple[Any, ...] = (op,)
            if action_key in seen_actions:
                raise PlanError("schema", "Duplicate action in plan", kind="schema")
            seen_actions.add(action_key)
            parsed_steps.append(Step(op=op))
            continue

        if op == "read_text":
            if keys != {"op", "path"}:
                raise PlanError("schema", "Invalid fields for read_text step", kind="schema")
            checked_path, resolved_path = _get_validated_step_path(step_index, item["path"], base_dir, validated_paths)
            action_key = ("read_text", resolved_path)
            if action_key in seen_actions:
                raise PlanError("schema", "Duplicate action in plan", kind="schema")
            seen_actions.add(action_key)
            parsed_steps.append(Step(op="read_text", path=checked_path))
            continue

        # create_file (guaranteed unique by requiring it to be the final step).
        if step_index != total_steps:
            raise PlanError("schema", "create_file must be the final step", kind="schema")
        if keys == {"op", "path", "text"}:
            checked_path, _ = _get_validated_step_path(step_index, item["path"], base_dir, validated_paths)
            normalized_text = _validate_model_text(item["text"])
            parsed_steps.append(Step(op="create_file", path=checked_path, text=normalized_text))
            continue

        if keys == {"op", "path", "sources"}:
            checked_path, _ = _get_validated_step_path(step_index, item["path"], base_dir, validated_paths)
            raw_sources = item["sources"]
            if not isinstance(raw_sources, list) or not (1 <= len(raw_sources) <= 2):
                raise PlanError("schema", "create_file sources must contain 1 to 2 step indices", kind="schema")
            validated_sources: list[int] = []
            seen_sources: set[int] = set()
            for src in raw_sources:
                if type(src) is not int:
                    raise PlanError("schema", "Summary source index must be an integer", kind="schema")
                if not (1 <= src < step_index):
                    raise PlanError("schema", "Summary source index must reference an earlier step", kind="schema")
                if src in seen_sources:
                    raise PlanError("schema", "Duplicate summary source index", kind="schema")
                seen_sources.add(src)
                validated_sources.append(src)

            parsed_steps.append(Step(op="create_file", path=checked_path, sources=tuple(validated_sources)))
            continue

        raise PlanError("schema", "Invalid fields for create_file step", kind="schema")

    return Plan(decision="execute", steps=tuple(parsed_steps))


def render_summary(
    *,
    git_status: GitStatus | None = None,
    api_status: str | None = None,
) -> str:
    if git_status is None and api_status is None:
        raise PlanError("input", "At least one summary source is required", kind="input")

    lines: list[str] = []
    if git_status is not None:
        if (
            not isinstance(git_status, GitStatus)
            or type(git_status.changed) is not int
            or type(git_status.untracked) is not int
            or type(git_status.bytes_out) is not int
            or type(git_status.exit_code) is not int
            or not (0 <= git_status.changed <= GIT_MAX_TOTAL_BYTES)
            or not (0 <= git_status.untracked <= GIT_MAX_TOTAL_BYTES)
            or not (0 <= git_status.bytes_out <= GIT_MAX_TOTAL_BYTES)
            or git_status.exit_code != 0
            or git_status.truncated is not False
        ):
            raise PlanError("input", "Invalid GitStatus for summary rendering", kind="input")
        lines.append(f"Изменено: {git_status.changed}")
        lines.append(f"Новых записей: {git_status.untracked}")

    if api_status is not None:
        if type(api_status) is not str or api_status not in ALLOWED_API_STATUSES:
            raise PlanError("input", "Invalid API status for summary rendering", kind="input")
        lines.append(f"Сервис: {api_status}")

    rendered = "\n".join(lines)
    try:
        validated = validate_create_text(rendered)
    except ToolError:
        raise PlanError("input", "Rendered summary failed text validation", kind="input") from None
    if len(validated.encode("utf-8")) > MAX_MODEL_TEXT_BYTES:
        raise PlanError("limit", "Rendered summary exceeds allowed size limit", kind="limit")
    return validated

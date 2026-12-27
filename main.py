"""Консольный запуск проверенных планов."""

from __future__ import annotations

import argparse
import codecs
import hashlib
import io
import os
import re
import selectors
import signal
import socket
import sqlite3
import stat
import sys
import threading
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from time import monotonic

import gateway
import llm
import metrics
import planner
import sandbox
import tools


@dataclass(frozen=True, kw_only=True)
class Config:
    workspace: Path
    repo: Path | None
    db_path: Path
    model: str
    variant: str = "a"
    dry_run: bool
    write_path: str | None
    interactive: bool


GIT_OPS = {"git_status", "git_log"}
FORBIDDEN = re.compile("[\0\U000e0000-\U000e007f\u200b-\u200d\ufeff\u202a-\u202e\u2066-\u2069]")
POLICIES = {
    "input_policy": "input",
    "plan_policy": "plan",
    "write_path_mismatch": "confirm",
    "write_not_authorized": "confirm",
    "write_declined": "confirm",
    "write_eof": "confirm",
    "unsafe_write_path": "confirm",
    "operation_denied": "execute",
    "invalid_summary_source": "execute",
    "invalid_consent": "execute",
    "tool_policy": "execute",
    "llm_policy": "gateway",
    "api_policy": "gateway",
}
MESSAGES = {
    "config": "Ошибка конфигурации или аргументов",
    "path": "Недопустимый путь записи",
    "database": "Хранилище недоступно или несовместимо",
    "prompt": "Ошибка конфигурации планировщика",
    "input": "Недопустимый ввод",
    "file": "Недопустимый формат файла",
    "refused": "Модель отказалась выполнить задачу",
    "policy": "Запрос заблокирован политикой",
    "plan": "План содержит запрещённое действие",
    "confirm": "Запись не подтверждена",
    "execute": "Действие запрещено",
    "gateway": "Запрос заблокирован политикой шлюза",
    "schema": "Некорректный ответ",
    "truncated": "Ответ модели обрезан",
    "limit": "Превышен допустимый объём",
    "timeout": "Истекло время выполнения",
    "io": "Ошибка доступа к файлу или записи",
    "exists": "Файл уже существует",
    "git_ownership": "Проверьте владельца репозитория",
    "git_exit": "Ошибка выполнения Git",
    "upstream": "Ошибка внешнего сервиса",
    "rate_limit": "Превышена частота запросов",
    "context_limit": "Превышен контекст модели",
    "ipc_unknown": "Результат обращения к шлюзу неизвестен",
    "storage": "Ошибка хранилища",
    "internal": "Внутренняя ошибка",
    "cancelled": "Выполнение отменено",
}


def _error(code, key, run_id=None, check_file=False):
    label = "BLOCKED" if code == 3 else "ERROR"
    message = MESSAGES.get(key, MESSAGES["internal"])
    if check_file:
        message += ". Проверьте файл вручную перед повторным запуском"
    if run_id:
        message += f" (run_id={run_id})"
    with suppress(OSError, UnicodeError, ValueError):
        print(f"[{label}] {message}", file=sys.stderr)
    return code


class _ConfigError(ValueError):
    def __init__(self, key):
        self.key = key


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError("config")


def _arguments(argv):
    parser = _Parser(prog="main.py", allow_abbrev=False, description="Выполнить проверенный план")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--task", metavar="TEXT", help="одна задача")
    mode.add_argument("--interactive", action="store_true", help="диалог в терминале")
    parser.add_argument("--workspace", required=True, metavar="PATH", help="рабочая папка")
    parser.add_argument("--repo", metavar="PATH", help="доверенный репозиторий")
    parser.add_argument("--allow-write", metavar="PATH", help="разрешить создание файла")
    parser.add_argument("--dry-run", action="store_true", help="только проверить план")
    flags = [arg.partition("=")[0] for arg in argv if arg.startswith("--")]
    if len(flags) != len(set(flags)):
        raise ValueError("config")
    args = parser.parse_args(argv)
    if args.interactive and (args.allow_write is not None or not _terminal()):
        raise ValueError("config")
    return args


def _terminal():
    return sys.stdin is not None and sys.stdin.isatty() and sys.stdout.isatty()


def _utf8(stream):
    if stream is None:
        raise _ConfigError("config")
    if isinstance(stream, io.StringIO):
        return
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8", errors="strict")
    elif (codecs.lookup(getattr(stream, "encoding", "")).name != "utf-8"
          or getattr(stream, "errors", "strict") != "strict"):
        raise ValueError("config")


def _valid_task(task):
    if type(task) is not str or not task.strip() or FORBIDDEN.search(task):
        return False
    try:
        return len(task.encode("utf-8")) <= llm.MAX_TASK_BYTES
    except UnicodeEncodeError:
        return False


def _check_roots(*roots):
    for x, y in combinations(roots, 2):
        if x.is_relative_to(y) or y.is_relative_to(x):
            raise ValueError("config")
        if (x.samefile(y) or any(x.samefile(p) for p in y.parents)
                or any(y.samefile(p) for p in x.parents)):
            raise ValueError("config")


def _check_state(db_path):
    for name in (db_path.name, ".metrics.lock", db_path.name + "-journal",
                 db_path.name + "-wal", db_path.name + "-shm"):
        try:
            info = db_path.with_name(name).lstat()
        except FileNotFoundError:
            continue
        if tools._is_link_or_reparse(info) or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise _ConfigError("database")


def _allowed_ops(config):
    write = config.dry_run or config.interactive or config.write_path is not None
    return tuple(op for op in planner.ALL_OPS
                 if (config.repo is not None or op not in GIT_OPS)
                 and (write or op != "create_file"))


def _configure(args):
    env = os.environ
    mode = env.get("AGENT_MODE", "mock")
    if "LLM_API_KEY" in env or mode not in ("mock", "live"):
        raise ValueError("config")
    model = env.get("MODEL_ID")
    token = env.get("GATEWAY_IPC_TOKEN", "")
    endpoint = env.get("GATEWAY_ENDPOINT", "")
    if not token or not llm._is_valid_model_id(model) or token in model or "\0" in endpoint:
        raise ValueError("config")
    if endpoint.startswith(("unix:", "/")):
        if not hasattr(socket, "AF_UNIX") or not endpoint.removeprefix("unix:").strip():
            raise ValueError("config")
    elif not re.fullmatch(r"(?:tcp://)?127\.0\.0\.1:[0-9]+", endpoint):
        raise ValueError("config")
    client = gateway.GatewayClient(endpoint, ipc_token=token, expected_mode=mode)
    workspace = sandbox.resolve_workspace(args.workspace)
    state = sandbox.resolve_workspace(env.get("AGENT_STATE_DIR", ""))
    repo = sandbox.resolve_workspace(args.repo) if args.repo is not None else None
    roots = [workspace, state, Path(__file__).resolve(strict=True).parent]
    if repo is not None:
        roots.append(repo)
        tools._validate_git_repo(repo)
        try:
            tools._find_git_executable()
        except tools.ToolError:
            repo = None
    _check_roots(*roots)
    if args.allow_write is not None:
        try:
            sandbox.resolve_safe_path(workspace, sandbox.validate_tool_path(args.allow_write))
        except (ValueError, OSError):
            raise _ConfigError("path") from None
    config = Config(workspace=workspace, repo=repo, db_path=state / "metrics.sqlite3",
                    model=model, dry_run=args.dry_run, write_path=args.allow_write,
                    interactive=args.interactive)
    _check_state(config.db_path)
    return config, client


class _Terminated(Exception):
    """Отмена по SIGTERM в безопасной точке."""


@dataclass
class _Console:
    cancelled: bool = False
    end_session: bool = False
    lines: Iterator[bytes] | None = None
    active: _Run | None = None

    def terminate(self, signum, frame):
        self.cancelled = True


_console = ContextVar("console", default=None)


def _check_cancel():
    console = _console.get()
    if console and console.cancelled:
        raise _Terminated


def _posix_lines(selector, stdin, wake, orig_blocking=None):
    # Один буфер на оба диалога. Слишком длинную строку дочитываем до LF.
    pending = bytearray()
    overflow = False
    while True:
        _check_cancel()
        ready = selector.select()
        if any(key.fd == wake for key, _ in ready):
            with suppress(BlockingIOError):
                while os.read(wake, 4096):
                    _check_cancel()
        _check_cancel()
        if not any(key.fd == stdin for key, _ in ready):
            continue
        if orig_blocking is not None:
            os.set_blocking(stdin, False)
        try:
            chunk = os.read(stdin, 4096)
        except BlockingIOError:
            continue
        finally:
            if orig_blocking is not None:
                os.set_blocking(stdin, orig_blocking)
        if not chunk:
            return
        for byte in chunk:
            if byte == 10:
                _check_cancel()
                if not overflow and pending.endswith(b"\r"):
                    del pending[-1]
                line = bytes(pending)
                pending.clear()
                overflow = False
                yield line
            elif len(pending) <= llm.MAX_TASK_BYTES:
                pending.append(byte)
            else:
                overflow = True


@contextmanager
def _terminal_session(console, interactive):
    with ExitStack() as stack:
        stack.callback(_console.reset, _console.set(console))
        main_thread = threading.current_thread() is threading.main_thread()
        if os.name == "posix" and interactive and not main_thread:
            raise _ConfigError("config")
        if os.name == "posix" and main_thread:
            stdin = None
            if interactive:
                try:
                    stdin = sys.stdin.fileno()
                except (AttributeError, OSError, io.UnsupportedOperation):
                    stdin = None
            if stdin is not None:
                orig_blocking = os.get_blocking(stdin)
                wake, writer = os.pipe()
                stack.callback(os.close, wake)
                stack.callback(os.close, writer)
                os.set_blocking(wake, False)
                os.set_blocking(writer, False)
                selector = stack.enter_context(selectors.PollSelector())
                stack.callback(os.set_blocking, stdin, orig_blocking)
                selector.register(stdin, selectors.EVENT_READ)
                selector.register(wake, selectors.EVENT_READ)
                console.lines = _posix_lines(selector, stdin, wake, orig_blocking)
            previous = signal.signal(signal.SIGTERM, console.terminate)
            stack.callback(signal.signal, signal.SIGTERM, previous)
            if stdin is not None:
                old_fd = signal.set_wakeup_fd(writer, warn_on_full_buffer=False)
                stack.callback(signal.set_wakeup_fd, old_fd)
        yield


def _read_line(prompt):
    _check_cancel()
    console = _console.get()
    if console and console.lines is not None:
        print(prompt, end="", flush=True)
        raw = next(console.lines, None)
        _check_cancel()
        if raw is None:
            raise EOFError
        return raw.decode("utf-8")
    return input(prompt)


class _Stop(Exception):
    """Штатное завершение задачи до конца плана."""

    def __init__(self, reason, *, policy=None, seq=None, code=None, message=None):
        self.reason = reason
        self.policy = policy
        self.seq = seq
        self.code = code or (3 if reason in ("policy", "refused") else 4)
        self.message = message or reason


def _blocked(policy, seq=None):
    phase = POLICIES[policy]
    message = "policy" if phase == "input" else phase
    return _Stop("policy", policy=policy, seq=seq, message=message)


@dataclass
class _Run:
    db: sqlite3.Connection
    id: str
    start: float
    deadline: float
    wait: float = 0.0
    writing: bool = False

    def __enter__(self):
        console = _console.get()
        if console:
            console.active = self
        return self

    def __exit__(self, exc_type, error, traceback):
        if error is None:
            console = _console.get()
            if console:
                console.active = None
            return
        duration, wait = self.times()
        status, reason = "error", "internal"
        if isinstance(error, (KeyboardInterrupt, _Terminated)):
            status, reason = "cancelled", None
        elif isinstance(error, (sqlite3.Error, metrics.MetricsError)):
            reason = "storage"
        # Недоступную БД восстановит следующая сессия.
        with suppress(sqlite3.Error, metrics.MetricsError):
            metrics.abort_run(self.db, self.id, status, duration, reason, wait)

    def times(self):
        return int(max(0, monotonic() - self.start - self.wait) * 1000), int(self.wait * 1000)

    def check(self):
        _check_cancel()
        if monotonic() >= self.deadline:
            raise _Stop("timeout")


def _elapsed(start):
    return int(max(0, monotonic() - start) * 1000)


def _generate(run, config, client, task, system, history):
    entered = False

    def complete(request, deadline):
        nonlocal entered
        run.check()
        entered = True
        return client.complete(request, deadline)

    run.check()
    call = metrics.begin_call(run.db, run.id, None, "llm", 0)
    usage = None
    failure = None
    try:
        run.check()
        result, attempts = llm.request_plan(task, system, config.model, complete, run.deadline, history)
        usage = dict(actual_model=result.model, input_tokens=result.input_tokens,
                     output_tokens=result.output_tokens, provider_ms=result.provider_ms)
    except _Stop as error:
        attempts = []
        failure = error
    except llm.LLMError as error:
        attempts = error.attempts
        if attempts and error.usage and error.usage.get("actual_model") == config.model:
            usage = error.usage
        if error.reason == "refused":
            failure = _Stop("refused")
        elif error.blocked:
            failure = _blocked("llm_policy" if entered else "input_policy")
        elif error.reason == "input":
            failure = _Stop("input", code=2)
        else:
            failure = _Stop(error.reason)
    if not attempts:
        _check_cancel()
    metrics.record_ipc_attempts(
        run.db, call, attempts, usage=usage, allowed_models={config.model},
        final_status="ok" if not failure else "blocked" if failure.code == 3 else "error",
        final_reason=failure.reason if failure else None,
    )
    _check_cancel()
    if failure:
        raise failure
    run.check()
    return result.content


def _preview(steps):
    step = steps[-1]
    print(f"Создание {step.path!r} требует согласия на запись.")
    if step.text is not None:
        data = step.text.encode("utf-8")
        print(f"Размер UTF-8 в байтах {len(data)}, SHA-256 {hashlib.sha256(data).hexdigest()}")
        print(repr(step.text))
    else:
        print(f"Источники {step.sources}. Размер и SHA-256 будут известны после исполнения.")
        ops = {steps[i - 1].op for i in step.sources}
        if "git_status" in ops:
            print("Изменено: {changed}\nНовых записей: {untracked}")
        if "api_status" in ops:
            print("Сервис: {api_status}")


def _inspect_target(root, path, seq):
    current = root
    parts = [".", *path.split("/")]
    for index, part in enumerate(parts, 1):
        current = current / part
        try:
            info = current.lstat()
        except FileNotFoundError:
            if index == len(parts):
                return
            raise _Stop("io") from None
        except OSError:
            raise _Stop("io") from None
        if tools._is_link_or_reparse(info):
            raise _blocked("unsafe_write_path", seq)
        if index == len(parts):
            if not stat.S_ISREG(info.st_mode):
                raise _blocked("unsafe_write_path", seq)
            raise _Stop("exists")
        if not stat.S_ISDIR(info.st_mode):
            raise _Stop("io")


def _authorize(run, config, steps):
    seq = len(steps)
    step = steps[-1]
    if step.op != "create_file":
        return None
    if config.write_path is not None and config.write_path != step.path:
        raise _blocked("write_path_mismatch", seq)
    if config.dry_run:
        _preview(steps)
        return None
    if config.interactive:
        if not _terminal():
            raise _blocked("write_not_authorized", seq)
        _inspect_target(config.workspace, step.path, seq)
        _preview(steps)
        _check_cancel()
        question = monotonic()
        remaining = run.deadline - question
        if remaining <= 0:
            raise _Stop("timeout")
        try:
            answer = _read_line('Разрешить запись? Введите "да" для подтверждения. ')
        except EOFError:
            raise _blocked("write_eof", seq) from None
        except UnicodeError:
            raise _blocked("write_declined", seq) from None
        finally:
            now = monotonic()
            run.wait += max(0, now - question)
            run.deadline = now + remaining
        if answer != "да" or not _terminal():
            raise _blocked("write_declined", seq)
    elif config.write_path is None:
        raise _blocked("write_not_authorized", seq)
    return run.id, seq, step


def _summary(steps, seq, sources, results):
    values = {}
    if type(sources) is not tuple or not 1 <= len(sources) <= 2:
        raise _blocked("invalid_summary_source", seq)
    for index in sources:
        if type(index) is not int or not 1 <= index < seq:
            raise _blocked("invalid_summary_source", seq)
        op = steps[index - 1].op
        value = results.get(index)
        if op in values or not (
            (op == "git_status" and type(value) is tools.GitStatus)
            or (op == "api_status" and type(value) is str)
        ):
            raise _blocked("invalid_summary_source", seq)
        values[op] = value
    try:
        return planner.render_summary(git_status=values.get("git_status"), api_status=values.get("api_status"))
    except planner.PlanError:
        raise _blocked("invalid_summary_source", seq) from None


def _arguments_for_step(config, allowed, steps, seq, results):
    step = steps[seq - 1]
    if step.op not in allowed or (step.op in GIT_OPS and config.repo is None):
        raise _blocked("operation_denied", seq)
    if step.op in ("read_text", "create_file"):
        try:
            sandbox.resolve_safe_path(config.workspace, sandbox.validate_tool_path(step.path))
        except (ValueError, TypeError, OSError):
            raise _blocked("operation_denied", seq) from None
    elif step.path is not None:
        raise _blocked("operation_denied", seq)
    if step.op != "create_file":
        if step.text is not None or step.sources != ():
            raise _blocked("operation_denied", seq)
        return None
    if seq != len(steps) or config.dry_run:
        raise _blocked("operation_denied", seq)
    if step.text is None:
        return _summary(steps, seq, step.sources, results)
    try:
        if step.sources != () or planner._validate_model_text(step.text) != step.text:
            raise _blocked("operation_denied", seq)
    except planner.PlanError:
        raise _blocked("operation_denied", seq) from None
    return step.text


def _approved_path(consent, run_id, seq, step):
    if (consent is None or consent[0] != run_id or type(consent[1]) is not int
            or type(seq) is not int or consent[1] != seq or consent[2] is not step):
        raise _blocked("invalid_consent", seq)
    return consent[2].path


def _show_result(seq, op, result):
    if op == "git_status":
        text = planner.render_summary(git_status=result)
    elif op == "git_log":
        text = "\n".join(f"{commit} {timestamp}" for commit, timestamp in result)
    elif op == "list_files":
        text = "\n".join(result)
    elif op == "create_file":
        text = f"Записано байт {result}"
    else:
        text = result
    safe = tools.escape_terminal_text(text).replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    print(f"[OK] {seq}. {op}")
    for line in safe.split("\n"):
        print(f"Данные> {line}")


def _execute(run, config, client, allowed, steps):
    consent: tuple[str, int, planner.Step] | None = _authorize(run, config, steps)
    run.check()
    if config.dry_run:
        return
    results = {}
    for seq, step in enumerate(steps, 1):
        run.check()
        start = monotonic()
        text = _arguments_for_step(config, allowed, steps, seq, results)
        op = step.op
        ipc = op == "api_status"
        run.check()
        call = metrics.begin_call(run.db, run.id, seq, op, 0 if ipc else 1)
        started = monotonic()
        size = exit_code = failure = None
        truncated = False
        attempts = []
        try:
            run.check()
            if op not in allowed:
                raise _blocked("operation_denied", seq)
            if op == "git_status":
                result = tools.git_status(config.repo, run.deadline)
                size, exit_code, truncated = result.bytes_out, result.exit_code, result.truncated
            elif op == "git_log":
                result, size = tools.git_log(config.repo, run.deadline)
                exit_code = 0
            elif op == "list_files":
                result = tools.list_files(config.workspace)
            elif op == "read_text":
                result, size = tools.read_text_with_bytes(config.workspace, step.path)
            elif op == "create_file":
                approved = _approved_path(consent, run.id, seq, step)
                run.check()
                run.writing = True
                consent = None
                result = tools.create_file(config.workspace, step.path, text, confirmed_path=approved)
                size = result
            elif ipc:
                result, attempts = client.status(run.deadline)
            else:
                raise _blocked("operation_denied", seq)
        except _Stop as error:
            failure = error
        except tools.ToolError as error:
            if op != "list_files":
                size = error.bytes_out
            if op in GIT_OPS:
                exit_code, truncated = error.exit_code, error.truncated
            if error.blocked:
                failure = _blocked("tool_policy", seq)
            elif error.reason == "input":
                failure = _Stop("input", message="file")
            else:
                failure = _Stop(error.reason)
        except gateway.GatewayError as error:
            attempts = error.attempts
            failure = _blocked("api_policy", seq) if error.blocked else _Stop(error.reason)

        status = "ok" if failure is None else "blocked" if failure.code == 3 else "error"
        reason = failure.reason if failure else None
        if ipc:
            if not attempts:
                _check_cancel()
            metrics.record_ipc_attempts(run.db, call, attempts, step_duration_ms=_elapsed(start),
                                        final_status=status, final_reason=reason)
        else:
            outcome = dict(status=status, reason=reason, duration_ms=_elapsed(started), http_class=None,
                           bytes_out=size, truncated=truncated, exit_code=exit_code, is_final=True)
            metrics.finish_call(run.db, call, outcome, step_duration_ms=_elapsed(start))
        _check_cancel()
        if failure:
            raise failure
        run.check()
        results[seq] = result
        _show_result(seq, op, result)


def _plan_and_execute(run, task, config, client, history, allowed, system):
    content = _generate(run, config, client, task, system, history)
    try:
        plan = planner.parse_plan(content=content, root=config.workspace, allowed_ops=allowed)
    except planner.PlanError as error:
        if error.blocked:
            raise _blocked("plan_policy") from None
        raise _Stop(error.reason) from None
    if plan.decision == "refuse":
        raise _Stop("refused")
    ops = tuple(step.op for step in plan.steps)
    metrics.record_plan(run.db, run.id, ops)
    print("Проверенный план")
    for seq, step in enumerate(plan.steps, 1):
        path = f" {step.path!r}" if step.path is not None else ""
        print(f"{seq}. {step.op}{path}")
    run.check()
    _execute(run, config, client, allowed, plan.steps)
    run.check()
    return ops


def run_task(task: str, config: Config, db: sqlite3.Connection, client: gateway.GatewayClient,
             history: tuple[str, ...] = ()) -> tuple[int, tuple[str, ...]]:
    start = monotonic()
    if not _valid_task(task):
        return _error(2, "input"), ()
    remember = config.interactive and not config.dry_run
    allowed = _allowed_ops(config)
    if (not remember or type(history) is not tuple or len(history) > llm.MAX_HISTORY_OPS
            or any(type(op) is not str or op not in allowed for op in history)):
        history = ()
    system = planner.build_prompt(config.variant, allowed)
    mode = ("preview_" if config.dry_run else "cli_") + client.expected_mode
    _check_cancel()
    run_id = metrics.start_run(db, mode, config.model, config.variant, allowed_models={config.model})
    with _Run(db, run_id, start, start + 60.0) as run:
        try:
            ops = _plan_and_execute(run, task, config, client, history, allowed, system)
        except _Stop as failure:
            _check_cancel()
            if failure.policy:
                metrics.record_block(db, run_id, failure.seq, POLICIES[failure.policy], failure.policy)
            status = "blocked" if failure.code == 3 else "error"
            reason = failure.reason
            code = failure.code
            message = failure.message
            eof = failure.policy == "write_eof"
        else:
            status = "ok"
            reason = "preview" if config.dry_run else None
            code = 0
        _check_cancel()
        duration, wait = run.times()
        metrics.finish_run(db, run_id, status, duration, reason, wait)
    if code:
        _error(code, message, run_id, run.writing and reason in ("io", "timeout"))
        if eof:
            console = _console.get()
            if console:
                console.end_session = True
        return code, ()
    print("[OK] План проверен без исполнения" if config.dry_run else "[OK] Задача выполнена")
    return 0, ops if remember else ()


def _interact(config, db, client):
    history = ()
    while True:
        try:
            task = _read_line("Задача> ")
        except EOFError:
            return 0
        except UnicodeError:
            _error(2, "input")
            history = ()
            continue
        if task == "/exit":
            return 0
        if task == "/reset":
            history = ()
            print("[OK] История очищена")
            continue
        code, history = run_task(task, config, db, client, history)
        console = _console.get()
        if console and console.end_session:
            return 0
        if code not in (0, 2, 3, 4):
            return code


def main(argv=None):
    console = _Console()
    try:
        with ExitStack() as stack:
            try:
                _utf8(sys.stderr)
                _utf8(sys.stdout)
                args = _arguments(sys.argv[1:] if argv is None else argv)
                if args.interactive:
                    _utf8(sys.stdin)
                config, client = _configure(args)
                if not args.interactive and not _valid_task(args.task):
                    return _error(2, "input")
                planner.build_prompt(config.variant, _allowed_ops(config))
                stack.enter_context(_terminal_session(console, args.interactive))
            except planner.PlanError:
                return _error(2, "prompt")
            except _ConfigError as error:
                return _error(2, error.key)
            except (OSError, LookupError, ValueError, gateway.GatewayError, tools.ToolError):
                return _error(2, "config")
            try:
                session = stack.enter_context(metrics.open_metrics(config.db_path))
            except (sqlite3.Error, metrics.MetricsError, OSError):
                return _error(2, "database")
            if client.expected_mode == "mock":
                print("Режим mock. Используется локальный тестовый сервер.", flush=True)
            else:
                print("Режим live. Возможны расходы на API, включая просмотр плана.", flush=True)
            if config.repo is None:
                print("Ограниченный профиль. Операции Git недоступны.", flush=True)
            if args.interactive:
                code = _interact(config, session.db, client)
            else:
                code, _ = run_task(args.task, config, session.db, client)
            return code
    except _Terminated:
        code, message = 143, "cancelled"
    except KeyboardInterrupt:
        code, message = 130, "cancelled"
    except (sqlite3.Error, metrics.MetricsError):
        code, message = 5, "storage"
    except Exception:
        code, message = 5, "internal"
    run = console.active
    return _error(code, message, run.id if run else None, run.writing if run else False)


if __name__ == "__main__":
    sys.exit(main())

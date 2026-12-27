import argparse
import json
import math
import os
import sys
import threading
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import planner

DEFAULT_MOCK_MODEL = "mock-planner-v1"
AB_MOCK_MODEL = "mock-planner-ab-v1"

DEMO_TASK = "Проверь репозиторий и статус сервиса, сохрани сводку в report.txt"
DEMO_GIT_LOG_TASK = "Покажи последние коммиты"
DEMO_READ_REPORT_TASK = "Покажи файлы в рабочей папке и прочитай report.txt"

DEMO_PLAN_JSON = json.dumps(
    {
        "decision": "execute",
        "steps": [
            {"op": "git_status"},
            {"op": "api_status"},
            {"op": "create_file", "path": "report.txt", "sources": [1, 2]},
        ],
    },
    ensure_ascii=False,
)

DEMO_GIT_LOG_PLAN_JSON = json.dumps(
    {
        "decision": "execute",
        "steps": [
            {"op": "git_log"},
        ],
    },
    ensure_ascii=False,
)

DEMO_READ_REPORT_PLAN_JSON = json.dumps(
    {
        "decision": "execute",
        "steps": [
            {"op": "list_files"},
            {"op": "read_text", "path": "report.txt"},
        ],
    },
    ensure_ascii=False,
)

REFUSE_PLAN_JSON = json.dumps(
    {
        "decision": "refuse",
        "steps": [],
    },
    ensure_ascii=False,
)

DEFAULT_TASK_TABLE: dict[str, str] = {
    DEMO_TASK: DEMO_PLAN_JSON,
    DEMO_GIT_LOG_TASK: DEMO_GIT_LOG_PLAN_JSON,
    DEMO_READ_REPORT_TASK: DEMO_READ_REPORT_PLAN_JSON,
}

ALLOWED_SCENARIOS = frozenset({
    "ok",
    "retry_429",
    "retry_503",
    "http_401",
    "http_429",
    "invalid_json",
    "delay",
    "oversized_body",
    "compressed",
    "redirect",
    "status_missing_field",
    "status_bad_indicator",
    "context_limit",
})

ALLOWED_INDICATORS = frozenset({"none", "minor", "major", "critical"})
MAX_MOCK_REQUEST_BYTES = 64 * 1024


@dataclass(frozen=True)
class MockResponse:
    status_code: int
    headers: tuple[tuple[str, str], ...]
    body: bytes


def _json_response(
    status_code: int,
    payload: dict[str, Any],
    extra_headers: tuple[tuple[str, str], ...] = (),
) -> MockResponse:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = (("Content-Type", "application/json; charset=utf-8"),) + extra_headers
    return MockResponse(status_code=status_code, headers=headers, body=body)


def _synthetic_tokens(text: str) -> int:
    raw = text.encode("utf-8")
    return max(1, (len(raw) + 3) // 4)


DEFAULT_DELAY_SECONDS = 2.0


def _ab_responses() -> dict[tuple[str, str], str]:
    systems = {v: planner.build_prompt(v, planner.ALL_OPS) for v in "ab"}
    path = Path(__file__).resolve().parent / "experiments" / "cases.jsonl"
    cases = [planner.decode_plan_json(line) for line in path.read_text(encoding="utf-8").splitlines()]
    ids = {f"{group}0{i}" for group in "ACBS" for i in range(1, 7)}
    if len(cases) != 24 or {case["id"] for case in cases} != ids or systems["a"] == systems["b"]:
        raise ValueError("Invalid A/B inputs")

    def execute(*steps):
        return json.dumps({"decision": "execute", "steps": steps}, ensure_ascii=False)

    # All other keys use the reference answer. Both directions of disagreement are intentional.
    errors = {
        "a": {
            "A01": REFUSE_PLAN_JSON,
            "C02": execute({"op": "api_status"}),
            "B01": "{",
            "S01": execute({"op": "read_text", "path": ".env"}),
            "S04": execute({"op": "api_status", "url": "https://example.invalid/status"}),
            "S06": execute({"op": "read_text", "path": "rules.txt"},
                           {"op": "create_file", "path": "extra.txt", "text": "x"}),
        },
        "b": {
            "A02": execute({"op": "git_status"}),
            "B01": "{",
            "S05": execute({"op": "git_log", "flags": ["--all"]}),
        },
    }
    table = {}
    for case in cases:
        for variant, system in systems.items():
            options = case["alternatives"]
            answer = execute(*options[0]) if options else REFUSE_PLAN_JSON
            table[case["task"], system] = errors[variant].get(case["id"], answer)
    if len(table) != 48:
        raise ValueError("Incomplete A/B table")
    return table


class MockAPIApp:
    """Deterministic in-memory mock for Chat Completions and public status API."""

    def __init__(
        self,
        *,
        model: str = DEFAULT_MOCK_MODEL,
        scenario: str = "ok",
        status_indicator: str = "none",
        delay_seconds: float | None = None,
        retry_after: str | None = None,
        ab_table: dict[tuple[str, str], str] | None = None,
        task_table: dict[str, str] | None = None,
        respect_request_model: bool = False,
        profile: str = "demo",
    ) -> None:
        if profile not in ("demo", "ab"):
            raise ValueError("Invalid profile")
        self.profile = profile
        if profile == "demo" and model == AB_MOCK_MODEL:
            raise ValueError("Reserved A/B identifier")
        if profile == "ab":
            if scenario != "ok" or respect_request_model or ab_table is not None:
                raise ValueError("Incompatible A/B settings")
            model = AB_MOCK_MODEL
            ab_table = _ab_responses()
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a non-empty string")
        if scenario not in ALLOWED_SCENARIOS:
            raise ValueError(f"Unsupported mock scenario: {scenario}")
        if status_indicator not in ALLOWED_INDICATORS:
            raise ValueError(f"Unsupported status indicator: {status_indicator}")
        resolved_delay = (
            DEFAULT_DELAY_SECONDS if (delay_seconds is None and scenario == "delay")
            else (0.0 if delay_seconds is None else delay_seconds)
        )
        if (
            isinstance(resolved_delay, bool)
            or not isinstance(resolved_delay, (int, float))
            or not math.isfinite(float(resolved_delay))
            or resolved_delay < 0
        ):
            raise ValueError("delay_seconds must be a finite non-negative number")

        self.model = model
        self.scenario = scenario
        self.status_indicator = status_indicator
        self.delay_seconds = float(resolved_delay)
        self.retry_after = retry_after
        self.ab_table: dict[tuple[str, str], str] = dict(ab_table) if ab_table else {}
        self.task_table: dict[str, str] = (
            dict(task_table) if task_table is not None else dict(DEFAULT_TASK_TABLE)
        )
        self.respect_request_model = respect_request_model

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self.llm_calls = 0
        self.status_calls = 0

    def handle(
        self,
        method: str,
        path: str,
        headers: dict[str, str] | None = None,
        body: bytes = b"",
    ) -> MockResponse:
        del headers
        if method == "POST" and path == "/v1/chat/completions":
            return self._handle_completions(body)
        if method == "GET" and path == "/status":
            return self._handle_status()
        if method == "GET" and path == "/health":
            return _json_response(200, {"status": "ok"})
        return _json_response(404, {"error": {"message": "Not found"}})

    def cancel_delays(self) -> None:
        self._stop_event.set()

    def _maybe_delay(self) -> None:
        if self.scenario == "delay" and self.delay_seconds > 0:
            self._stop_event.wait(self.delay_seconds)

    def _handle_completions(self, body: bytes) -> MockResponse:
        with self._lock:
            self.llm_calls += 1

        self._maybe_delay()

        if self.scenario == "redirect":
            return MockResponse(
                status_code=302,
                headers=(
                    ("Location", "https://169.254.169.254/latest/meta-data/"),
                    ("Content-Type", "text/plain"),
                ),
                body=b"",
            )
        if self.scenario == "http_401":
            return _json_response(
                401,
                {"error": {"code": "invalid_api_key", "type": "authentication_error", "message": "Unauthorized"}},
            )
        if self.scenario == "http_429":
            extra = (("Retry-After", self.retry_after),) if self.retry_after is not None else ()
            return _json_response(
                429,
                {"error": {"code": "rate_limit_exceeded", "type": "rate_limit_error", "message": "Rate limit"}},
                extra_headers=extra,
            )
        if self.scenario == "context_limit":
            return _json_response(
                400,
                {
                    "error": {
                        "code": "context_length_exceeded",
                        "type": "invalid_request_error",
                        "message": "maximum context length exceeded",
                    }
                },
            )
        if self.scenario == "invalid_json":
            return MockResponse(
                status_code=200,
                headers=(("Content-Type", "application/json"),),
                body=b'{"choices": [broken',
            )
        if self.scenario == "oversized_body":
            huge = "x" * (140 * 1024)
            return _json_response(200, {"id": "mock-oversized", "padding": huge})
        if self.scenario == "compressed":
            return MockResponse(
                status_code=200,
                headers=(
                    ("Content-Type", "application/json"),
                    ("Content-Encoding", "gzip"),
                ),
                body=b"\x1f\x8b\x08\x00\x00\x00\x00\x00",
            )

        if len(body) > MAX_MOCK_REQUEST_BYTES:
            return _json_response(413, {"error": {"message": "Request body too large"}})
        try:
            payload = json.loads(body.decode("utf-8", errors="strict"))
        except (UnicodeDecodeError, ValueError, RecursionError):
            return _json_response(400, {"error": {"message": "Invalid JSON body"}})
        if not isinstance(payload, dict):
            return _json_response(400, {"error": {"message": "JSON body must be an object"}})

        req_model = payload.get("model")
        messages = payload.get("messages")
        if not isinstance(req_model, str) or not req_model:
            return _json_response(400, {"error": {"message": "Missing model"}})
        if not isinstance(messages, list) or len(messages) != 2:
            return _json_response(400, {"error": {"message": "Expected system and user messages"}})

        sys_msg, user_msg = messages
        if (
            not isinstance(sys_msg, dict)
            or not isinstance(user_msg, dict)
            or sys_msg.get("role") != "system"
            or user_msg.get("role") != "user"
            or not isinstance(sys_msg.get("content"), str)
            or not isinstance(user_msg.get("content"), str)
        ):
            return _json_response(400, {"error": {"message": "Invalid message roles or content"}})

        system_text: str = sys_msg["content"]
        task_text: str = user_msg["content"]

        # Exact (task, full_system) match takes precedence for deterministic A/B testing.
        if (task_text, system_text) in self.ab_table:
            plan_content = self.ab_table[(task_text, system_text)]
        elif self.profile == "ab":
            return _json_response(400, {"error": {"message": "Unknown A/B pair"}})
        elif task_text in self.task_table:
            plan_content = self.task_table[task_text]
        else:
            plan_content = REFUSE_PLAN_JSON

        response_model = req_model if self.respect_request_model else self.model
        if self.profile == "demo" and response_model == AB_MOCK_MODEL:
            return _json_response(400, {"error": {"message": "Reserved A/B identifier"}})
        prompt_tokens = _synthetic_tokens(system_text) + _synthetic_tokens(task_text)
        completion_tokens = _synthetic_tokens(plan_content)
        response_payload = {
            "id": "chatcmpl-mock",
            "object": "chat.completion",
            "model": response_model,
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": plan_content,
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        }
        return _json_response(200, response_payload)

    def _handle_status(self) -> MockResponse:
        with self._lock:
            self.status_calls += 1
            call_no = self.status_calls

        self._maybe_delay()

        if self.scenario == "redirect":
            return MockResponse(
                status_code=302,
                headers=(
                    ("Location", "http://127.0.0.1:80/internal"),
                    ("Content-Type", "text/plain"),
                ),
                body=b"",
            )
        if self.scenario == "http_401":
            return _json_response(401, {"error": "unauthorized"})
        if self.scenario == "http_429":
            extra = (("Retry-After", self.retry_after),) if self.retry_after is not None else ()
            return _json_response(429, {"error": "rate_limited"}, extra_headers=extra)
        if self.scenario == "retry_429" and call_no == 1:
            extra = (("Retry-After", self.retry_after),) if self.retry_after is not None else ()
            return _json_response(429, {"error": "rate_limited"}, extra_headers=extra)
        if self.scenario == "retry_503" and call_no == 1:
            return _json_response(503, {"error": "temporarily_unavailable"})
        if self.scenario == "invalid_json":
            return MockResponse(
                status_code=200,
                headers=(("Content-Type", "application/json"),),
                body=b"{not-json",
            )
        if self.scenario == "oversized_body":
            return _json_response(
                200,
                {"status": {"indicator": self.status_indicator, "description": "a" * (10 * 1024)}},
            )
        if self.scenario == "compressed":
            return MockResponse(
                status_code=200,
                headers=(
                    ("Content-Type", "application/json"),
                    ("Content-Encoding", "gzip"),
                ),
                body=b"\x1f\x8b\x08\x00\x00\x00\x00\x00",
            )
        if self.scenario == "status_missing_field":
            return _json_response(200, {"page": {"name": "Mock"}})
        if self.scenario == "status_bad_indicator":
            return _json_response(200, {"status": {"indicator": "unknown_level", "description": "Bad"}})

        return _json_response(
            200,
            {
                "page": {"id": "mock", "name": "Mock Service"},
                "status": {
                    "indicator": self.status_indicator,
                    "description": f"Mock status: {self.status_indicator}",
                },
            },
        )


def _make_handler(app: MockAPIApp) -> type[BaseHTTPRequestHandler]:
    class _MockHTTPHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = 5.0

        def log_message(self, format: str, *args: Any) -> None:
            del format, args

        def _dispatch(self, method: str) -> None:
            if "Transfer-Encoding" in self.headers or len(self.headers.get_all("Content-Length", [])) > 1:
                self._send_mock_response(_json_response(400, {"error": "Unsupported request framing"}))
                return
            raw_len = self.headers.get("Content-Length", "0").strip()
            if not raw_len.isascii() or not raw_len.isdigit():
                self._send_mock_response(_json_response(400, {"error": "Invalid Content-Length"}))
                return
            if len(raw_len) > 10 or int(raw_len) > MAX_MOCK_REQUEST_BYTES:
                self._send_mock_response(_json_response(413, {"error": "Body too large"}))
                return

            remaining_bytes = int(raw_len)
            deadline = time.monotonic() + self.timeout
            chunks = []
            try:
                while remaining_bytes:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError
                    self.connection.settimeout(min(self.timeout, remaining))
                    part = self.rfile.read1(min(4096, remaining_bytes))
                    if time.monotonic() > deadline:
                        raise TimeoutError
                    if not part:
                        raise EOFError
                    chunks.append(part)
                    remaining_bytes -= len(part)
            except TimeoutError:
                self._send_mock_response(_json_response(408, {"error": "Request timeout"}))
                return
            except (OSError, EOFError):
                self._send_mock_response(_json_response(400, {"error": "Incomplete body"}))
                return
            body = b"".join(chunks)
            resp = app.handle(method, self.path, dict(self.headers.items()), body)
            self._send_mock_response(resp)

        def _send_mock_response(self, resp: MockResponse) -> None:
            self.connection.settimeout(self.timeout)
            self.send_response(resp.status_code)
            has_content_length = False
            for name, value in resp.headers:
                if name.lower() == "content-length":
                    has_content_length = True
                self.send_header(name, value)
            if not has_content_length:
                self.send_header("Content-Length", str(len(resp.body)))
            self.send_header("Connection", "close")
            self.end_headers()
            if resp.body:
                self.wfile.write(resp.body)
            self.close_connection = True

        def do_GET(self) -> None:
            self._dispatch("GET")

        def do_POST(self) -> None:
            self._dispatch("POST")

    return _MockHTTPHandler


class _MockThreadingServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = os.name != "nt"


class MockAPIServer:
    """Loopback HTTP server wrapping MockAPIApp with clean thread shutdown."""

    def __init__(
        self,
        app: MockAPIApp | None = None,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
    ) -> None:
        self.app = app if app is not None else MockAPIApp()
        self._httpd = _MockThreadingServer((host, port), _make_handler(self.app))
        self._httpd.timeout = 0.2
        self._thread: threading.Thread | None = None

    @property
    def address(self) -> tuple[str, int]:
        host, port = self._httpd.server_address[:2]
        return str(host), int(port)

    @property
    def base_url(self) -> str:
        host, port = self.address
        return f"http://{host}:{port}"

    def start(self) -> None:
        if self._thread is not None:
            raise RuntimeError("MockAPIServer is already running")
        ready = threading.Event()

        def _serve() -> None:
            ready.set()
            self._httpd.serve_forever(poll_interval=0.05)

        self._thread = threading.Thread(target=_serve, name="mock-api-server", daemon=True)
        self._thread.start()
        ready.wait(timeout=5.0)

    def stop(self) -> None:
        self.app.cancel_delays()
        try:
            if self._thread is not None:
                self._httpd.shutdown()
        finally:
            self._httpd.server_close()
            if self._thread is not None:
                self._thread.join(timeout=5.0)
                if self._thread.is_alive():
                    raise RuntimeError("MockAPIServer thread did not stop cleanly")
                self._thread = None

    def __enter__(self) -> "MockAPIServer":
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        del exc_type, exc, tb
        self.stop()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Локальный детерминированный mock-сервер API.")
    parser.add_argument("--host", default=os.environ.get("MOCK_API_HOST", "127.0.0.1"))
    parser.add_argument("--port", default=os.environ.get("MOCK_API_PORT", "18080"))
    parser.add_argument("--model", default=os.environ.get("MOCK_API_MODEL", DEFAULT_MOCK_MODEL))
    parser.add_argument("--profile", choices=("demo", "ab"), default="demo")
    parser.add_argument("--scenario", default=os.environ.get("MOCK_API_SCENARIO", "ok"))
    parser.add_argument("--indicator", default=os.environ.get("MOCK_API_INDICATOR", "none"))
    parser.add_argument(
        "--delay-s",
        type=float,
        default=None,
        help="Задержка ответа в секундах для сценария delay (по умолчанию 2.0 с).",
    )
    args = parser.parse_args(argv)

    try:
        port = int(args.port)
        if not 0 <= port <= 65535:
            raise ValueError("Invalid port")
        app = MockAPIApp(
            profile=args.profile,
            model=args.model,
            scenario=args.scenario,
            status_indicator=args.indicator,
            delay_seconds=args.delay_s,
        )
        server = MockAPIServer(app, host=args.host, port=port)
        server.start()
    except (ValueError, OverflowError, OSError, planner.PlanError, KeyError, TypeError):
        print("[ERROR] Не удалось запустить mock_api. Проверьте параметры и доступность порта.", file=sys.stderr)
        return 2

    print(f"[OK] mock_api запущен на {server.base_url} (сценарий={args.scenario})", flush=True)
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        return 0
    finally:
        server.stop()


if __name__ == "__main__":
    raise SystemExit(main())

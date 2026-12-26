import email.message
import json
import os
import secrets
import shutil
import socket
import ssl
import stat
import struct
import sys
import tempfile
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import Mock
from typing import Any, Callable

import pytest

import gateway
import llm
import metrics
import mock_api
import planner


def _make_llm_request(
    task: str = mock_api.DEMO_TASK,
    system: str = "You are a strict planner.",
    model: str = mock_api.DEFAULT_MOCK_MODEL,
) -> dict[str, Any]:
    return {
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


def _make_headers(pairs: list[tuple[str, str]]) -> email.message.Message:
    msg = email.message.Message()
    for k, v in pairs:
        msg.add_header(k, v)
    return msg


def _make_attempt(
    attempt: int = 1,
    status: str = "ok",
    reason: str | None = None,
    http_class: str | None = "2xx",
    bytes_out: int | None = 128,
    truncated: bool = False,
) -> dict[str, Any]:
    return {
        "attempt": attempt,
        "started_utc": metrics.utc_now(),
        "duration_ms": 5,
        "status": status,
        "reason": reason,
        "http_class": http_class,
        "bytes_out": bytes_out,
        "truncated": truncated,
    }


def _live_config(
    *,
    api_key: str = "sk-test-valid-key-1234567890",
    ipc_token: str = "token-0123456789abcdef",
    listen: str = "127.0.0.1:0",
) -> gateway.GatewayConfig:
    return gateway.GatewayConfig(
        mode="live",
        listen=listen,
        ipc_token=ipc_token,
        llm_endpoint=gateway.parse_and_validate_url(
            "https://api.groq.com/openai/v1/chat/completions",
            allowlist=gateway.DEFAULT_LIVE_LLM_ALLOWLIST,
            require_https=True,
        ),
        status_endpoint=gateway.parse_and_validate_url(
            "https://www.githubstatus.com/api/v2/status.json",
            allowlist=gateway.DEFAULT_LIVE_STATUS_ALLOWLIST,
            require_https=True,
        ),
        api_key=api_key,
    )


def _mock_config(
    *,
    port: int = 18080,
    ipc_token: str = "token-0123456789abcdef",
    listen: str = "127.0.0.1:0",
) -> tuple[gateway.GatewayConfig, frozenset[tuple[str, str, int, str]]]:
    allowlist = frozenset({
        ("http", "127.0.0.1", port, "/v1/chat/completions"),
        ("http", "127.0.0.1", port, "/status"),
    })
    cfg = gateway.GatewayConfig(
        mode="mock",
        listen=listen,
        ipc_token=ipc_token,
        llm_endpoint=gateway.parse_and_validate_url(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            allowlist=allowlist,
            require_https=False,
        ),
        status_endpoint=gateway.parse_and_validate_url(
            f"http://127.0.0.1:{port}/status",
            allowlist=allowlist,
            require_https=False,
        ),
        api_key=None,
    )
    return cfg, allowlist


class _Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def monotonic(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    timer = _Clock()
    monkeypatch.setattr(gateway, "time", timer)
    return timer


def _request(service: gateway.GatewayService, op: str = "status", **changes: Any) -> dict[str, Any]:
    req = {
        "op": op,
        "request_id": str(uuid.uuid4()),
        "expected_mode": service.config.mode,
        "ipc_token": service.config.ipc_token,
        "timeout_ms": 60000,
        "payload": _make_llm_request() if op == "complete" else {},
    }
    req.update(changes)
    return service.handle_ipc_request(req)


def _completion_service(body: bytes) -> gateway.GatewayService:
    response = gateway.HTTPResult(200, _make_headers([("Content-Type", "application/json")]), body)
    return gateway.GatewayService(
        _live_config(), http_executor=lambda **kw: (response, _make_attempt(bytes_out=len(body)), None, False, False)
    )


class _MemoryRawSocket:
    """In-memory socket stand-in for testing HTTP and IPC framing without OS sockets."""

    def __init__(
        self,
        response_bytes: bytes = b"",
        *,
        chunk_size: int = 0,
        chunk_delay: float = 0.0,
        first_byte_delay: float = 0.0,
        clock: _Clock | None = None,
        on_frame: Callable[[bytes], bytes] | None = None,
        sink: list[bytes] | None = None,
    ) -> None:
        self._response = bytearray(response_bytes)
        self._pos = 0
        self._chunk_size = chunk_size
        self._chunk_delay = chunk_delay
        self._clock = clock
        self._first_byte_delay = first_byte_delay
        self._first_read_done = False
        self._on_frame = on_frame
        self._frame_handled = False
        self._sent_buf = bytearray()
        self._sink = sink
        self._timeout: float | None = None
        self.connected_addr: Any = None
        self.closed = False

    def settimeout(self, timeout: float | None) -> None:
        self._timeout = timeout

    def connect(self, addr: Any) -> None:
        self.connected_addr = addr

    def send(self, data: bytes | memoryview) -> int:
        chunk = bytes(data)
        self._sent_buf.extend(chunk)
        if self._sink is not None:
            self._sink.append(chunk)
        if self._on_frame is not None and not self._frame_handled and len(self._sent_buf) >= 4:
            (frame_len,) = struct.unpack("!I", self._sent_buf[:4])
            if len(self._sent_buf) >= 4 + frame_len:
                self._frame_handled = True
                reply = self._on_frame(bytes(self._sent_buf))
                self._response.extend(reply)
        return len(chunk)

    def _advance(self, delay: float) -> None:
        assert self._clock is not None
        if self._timeout is not None and self._timeout < delay:
            self._clock.advance(self._timeout)
            raise TimeoutError("simulated read timeout")
        self._clock.advance(delay)

    def recv_into(self, buf: memoryview, nbytes: int = 0) -> int:
        limit = len(buf) if nbytes <= 0 else min(len(buf), nbytes)
        if not self._first_read_done and self._first_byte_delay > 0:
            self._first_read_done = True
            self._advance(self._first_byte_delay)
        if self._pos >= len(self._response):
            return 0
        if self._chunk_size > 0:
            take = min(limit, self._chunk_size, len(self._response) - self._pos)
            if self._chunk_delay > 0:
                self._advance(self._chunk_delay)
        else:
            take = min(limit, len(self._response) - self._pos)
        buf[:take] = self._response[self._pos : self._pos + take]
        self._pos += take
        return take

    def close(self) -> None:
        self.closed = True


class _FakeTLSContext:
    verify_mode = ssl.CERT_REQUIRED
    check_hostname = True

    def __init__(self, wrapped_names: list[str | None] | None = None) -> None:
        self.wrapped_names = wrapped_names if wrapped_names is not None else []

    def wrap_socket(self, sock: Any, *, server_hostname: str | None = None) -> Any:
        self.wrapped_names.append(server_hostname)
        return sock


def _run_http_with_memory_response(
    monkeypatch: pytest.MonkeyPatch,
    raw_response: bytes,
    *,
    method: str = "GET",
    endpoint: gateway.ParsedEndpoint | None = None,
    headers: dict[str, str] | None = None,
    body: bytes = b"",
    deadline: float | None = None,
    max_body_bytes: int = 1024,
    allow_private: bool = True,
    chunk_size: int = 0,
    chunk_delay: float = 0.0,
    clock: _Clock | None = None,
) -> tuple[gateway.HTTPResult | None, dict[str, Any], str | None, bool, bool, bytes]:
    sent: list[bytes] = []
    mem_sock = _MemoryRawSocket(
        raw_response,
        chunk_size=chunk_size,
        chunk_delay=chunk_delay,
        clock=clock,
        sink=sent,
    )
    ep = endpoint or gateway.ParsedEndpoint("http", "127.0.0.1", 18080, "/status")
    fake_dns = lambda *a, **kw: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", ep.port))]
    with monkeypatch.context() as mp:
        mp.setattr(socket, "socket", lambda *a, **kw: mem_sock)
        res, att, err, blocked, retryable = gateway._execute_single_http_call(
            method=method,
            endpoint=ep,
            headers=headers or {},
            body=body,
            deadline=gateway.time.monotonic() + 5.0 if deadline is None else deadline,
            max_body_bytes=max_body_bytes,
            allow_private=allow_private,
            resolver=fake_dns,
            ssl_context=_FakeTLSContext() if ep.scheme == "https" else None,  # type: ignore[arg-type]
        )
    return res, att, err, blocked, retryable, b"".join(sent)


def _make_in_memory_mock_executor(app: mock_api.MockAPIApp) -> Callable[..., Any]:
    def _exec(**kwargs: Any) -> tuple[gateway.HTTPResult | None, dict[str, Any], str | None, bool, bool]:
        ep: gateway.ParsedEndpoint = kwargs["endpoint"]
        mock_resp = app.handle(kwargs["method"], ep.path, kwargs["headers"], kwargs["body"])
        msg = _make_headers(list(mock_resp.headers))
        http_res = gateway.HTTPResult(status_code=mock_resp.status_code, headers=msg, body=mock_resp.body)
        http_class = gateway._http_class_for_code(mock_resp.status_code)
        att = _make_attempt(1, status="ok", http_class=http_class, bytes_out=len(mock_resp.body))
        if 300 <= mock_resp.status_code < 400:
            att["status"] = "blocked"
            att["reason"] = "policy"
            att["bytes_out"] = 0
            return http_res, att, "policy", True, False
        if len(mock_resp.body) > kwargs["max_body_bytes"]:
            att["status"] = "error"
            att["reason"] = "limit"
            att["truncated"] = True
            return http_res, att, "limit", False, False
        return http_res, att, None, False, False

    return _exec


def _dispatch_frame_to_service(service: gateway.GatewayService, raw_frame: bytes) -> bytes:
    (length,) = struct.unpack("!I", raw_frame[:4])
    req = json.loads(raw_frame[4 : 4 + length].decode("utf-8"))
    resp = service.handle_ipc_request(req)
    encoded = json.dumps(resp, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return struct.pack("!I", len(encoded)) + encoded


# URL validation, SSRF IP checks, DNS pinning, redirect, proxy/.netrc isolation


@pytest.mark.parametrize(
    "bad_url",
    [
        "https://evil.example.com/v1/chat/completions",
        "https://api.groq.com.evil.com/openai/v1/chat/completions",
        "https://evil-api.groq.com/openai/v1/chat/completions",
        "http://api.groq.com/openai/v1/chat/completions",
        "https://api.groq.com:8443/openai/v1/chat/completions",
        "https://user:pass@api.groq.com/openai/v1/chat/completions",
        r"https://api.groq.com\@evil.com/openai/v1/chat/completions",
        "https://api.groq.com/openai/v1/chat/completions?",
        "https://api.groq.com/openai/v1/chat/completions#",
        "https://api.groq.com/openai/v1/chat/completions?foo=1",
        "https://api.groq.com/openai/v1/chat/completions#frag",
        "https://api.groq.com/openai/v1/chat/completions\r\nX-Injected: 1",
        "https://api.groq.com /openai/v1/chat/completions",
        "https://api.groq.com./openai/v1/chat/completions",
        "https://[bad-ipv6/openai/v1/chat/completions",
    ],
)
def test_rejects_bad_urls_before_dns(bad_url: str, monkeypatch: pytest.MonkeyPatch) -> None:
    dns_calls = 0

    def _forbid_dns(*args: Any, **kwargs: Any) -> list[Any]:
        nonlocal dns_calls
        dns_calls += 1
        return []

    monkeypatch.setattr(socket, "getaddrinfo", _forbid_dns)
    with pytest.raises(gateway.GatewayError) as exc_info:
        gateway.parse_and_validate_url(
            bad_url,
            allowlist=gateway.DEFAULT_LIVE_LLM_ALLOWLIST,
            require_https=True,
        )
    assert exc_info.value.reason == "policy"
    assert exc_info.value.blocked is True
    assert dns_calls == 0


def test_default_mock_allowlist_and_service_endpoint_enforcement() -> None:
    base_env = {
        "GATEWAY_MODE": "mock",
        "GATEWAY_LISTEN": "127.0.0.1:18081",
        "GATEWAY_IPC_TOKEN": "token-0123456789abcdef",
        "LLM_API_URL": "http://127.0.0.1:18080/v1/chat/completions",
        "STATUS_API_URL": "http://127.0.0.1:18080/status",
    }
    cfg = gateway.load_gateway_config_from_env(base_env)
    assert cfg.llm_endpoint.port == 18080

    # Arbitrary port rejected in default mock profile.
    bad_port_env = dict(base_env, LLM_API_URL="http://127.0.0.1:19999/v1/chat/completions")
    with pytest.raises(gateway.GatewayError) as port_err:
        gateway.load_gateway_config_from_env(bad_port_env)
    assert port_err.value.reason == "policy" and port_err.value.blocked is True

    # HTTPS scheme rejected in default mock profile.
    https_mock_env = dict(base_env, LLM_API_URL="https://127.0.0.1:18080/v1/chat/completions")
    with pytest.raises(gateway.GatewayError) as scheme_err:
        gateway.load_gateway_config_from_env(https_mock_env)
    assert scheme_err.value.reason == "policy" and scheme_err.value.blocked is True

    # Direct GatewayConfig construction cannot bypass static allowlist in live or mock mode.
    unlisted_live = gateway.GatewayConfig(
        mode="live",
        listen="127.0.0.1:0",
        ipc_token="token-0123456789abcdef",
        llm_endpoint=gateway.ParsedEndpoint("https", "evil.example.com", 443, "/v1/chat/completions"),
        status_endpoint=gateway.ParsedEndpoint("https", "www.githubstatus.com", 443, "/api/v2/status.json"),
        api_key="sk-valid-key-123456",
    )
    with pytest.raises(gateway.GatewayError) as live_err:
        gateway.GatewayService(unlisted_live)
    assert live_err.value.reason == "policy" and live_err.value.blocked is True

    unlisted_mock = gateway.GatewayConfig(
        mode="mock",
        listen="127.0.0.1:0",
        ipc_token="token-0123456789abcdef",
        llm_endpoint=gateway.ParsedEndpoint("http", "127.0.0.1", 19999, "/v1/chat/completions"),
        status_endpoint=gateway.ParsedEndpoint("http", "127.0.0.1", 18080, "/status"),
        api_key=None,
    )
    with pytest.raises(gateway.GatewayError) as mock_err:
        gateway.GatewayService(unlisted_mock)
    assert mock_err.value.reason == "policy" and mock_err.value.blocked is True


@pytest.mark.parametrize(
    ("addr", "sockaddr", "family", "expected"),
    [
        ("1.1.1.1", ("1.1.1.1", 443), socket.AF_INET, True),
        ("2606:4700:4700::1111", ("2606:4700:4700::1111", 443, 0, 0), socket.AF_INET6, True),
        ("127.0.0.1", ("127.0.0.1", 443), socket.AF_INET, False),
        ("10.0.0.1", ("10.0.0.1", 443), socket.AF_INET, False),
        ("169.254.169.254", ("169.254.169.254", 443), socket.AF_INET, False),
        ("100.64.0.1", ("100.64.0.1", 443), socket.AF_INET, False),
        ("168.63.129.16", ("168.63.129.16", 443), socket.AF_INET, False),
        ("::ffff:127.0.0.1", ("::ffff:127.0.0.1", 443, 0, 0), socket.AF_INET6, False),
        ("::ffff:168.63.129.16", ("::ffff:168.63.129.16", 443, 0, 0), socket.AF_INET6, False),
        ("::ffff:100.64.0.1", ("::ffff:100.64.0.1", 443, 0, 0), socket.AF_INET6, False),
        ("64:ff9b::1", ("64:ff9b::1", 443, 0, 0), socket.AF_INET6, False),
        ("64:ff9b:1::1", ("64:ff9b:1::1", 443, 0, 0), socket.AF_INET6, False),
        ("2002::1", ("2002::1", 443, 0, 0), socket.AF_INET6, False),
        ("3fff::1", ("3fff::1", 443, 0, 0), socket.AF_INET6, False),
        ("fe80::1%eth0", ("fe80::1%eth0", 443, 0, 0), socket.AF_INET6, False),
        ("2606:4700:4700::1111", ("2606:4700:4700::1111", 443, 0, 2), socket.AF_INET6, False),
    ],
)
def test_ip_classification_and_ipv6_scope(
    addr: str, sockaddr: tuple[Any, ...], family: int, expected: bool
) -> None:
    assert gateway.is_public_ip(addr, sockaddr, family) is expected


@pytest.mark.parametrize("denied", [
    (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 443)),
    (socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("::1", 443, 0, 0)),
])
def test_empty_and_mixed_dns_blocks_before_tcp(monkeypatch: pytest.MonkeyPatch, denied: tuple) -> None:
    tcp_calls = 0

    def _forbid_socket(*args: Any, **kwargs: Any) -> Any:
        nonlocal tcp_calls
        tcp_calls += 1
        raise AssertionError("TCP socket must not be created for disallowed DNS results")

    monkeypatch.setattr(socket, "socket", _forbid_socket)
    ep = gateway.ParsedEndpoint("https", "api.groq.com", 443, "/openai/v1/chat/completions")

    res, att, reason, blocked, retryable = gateway._execute_single_http_call(
        method="POST",
        endpoint=ep,
        headers={},
        body=b"{}",
        deadline=time.monotonic() + 5.0,
        max_body_bytes=1024,
        allow_private=False,
        resolver=lambda *a, **kw: [],
        ssl_context=_FakeTLSContext(),  # type: ignore[arg-type]
    )
    assert res is None and reason == "policy" and blocked is True and retryable is False
    assert att["status"] == "blocked"
    assert tcp_calls == 0

    mixed = [
        (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("1.1.1.1", 443)),
        denied,
    ]
    res2, att2, reason2, blocked2, retryable2 = gateway._execute_single_http_call(
        method="POST",
        endpoint=ep,
        headers={},
        body=b"{}",
        deadline=time.monotonic() + 5.0,
        max_body_bytes=1024,
        allow_private=False,
        resolver=lambda *a, **kw: mixed,
        ssl_context=_FakeTLSContext(),  # type: ignore[arg-type]
    )
    assert res2 is None and reason2 == "policy" and blocked2 is True and retryable2 is False
    assert att2["status"] == "blocked"
    assert tcp_calls == 0


def test_pinned_https_preserves_domain_sni_ipv6_tuple_and_blocks_tunnel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connected_targets: list[tuple[int, int, tuple[Any, ...]]] = []
    wrapped_server_names: list[str | None] = []
    dns_calls = 0

    class _FakeSocket:
        def __init__(self, family: int, stype: int, proto: int) -> None:
            self.family = family
            self.proto = proto
            self.closed = False

        def settimeout(self, t: float) -> None:
            del t

        def connect(self, addr: tuple[Any, ...]) -> None:
            connected_targets.append((self.family, self.proto, addr))

        def close(self) -> None:
            self.closed = True

    def _count_dns(*args: Any, **kwargs: Any) -> list[Any]:
        nonlocal dns_calls
        dns_calls += 1
        return [(socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("2606:4700:4700::1111", 443, 0, 0))]

    monkeypatch.setattr(socket, "socket", _FakeSocket)
    monkeypatch.setattr(
        socket,
        "create_connection",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("create_connection must not be called")),
    )

    targets = gateway.resolve_and_validate_targets(
        "www.githubstatus.com",
        443,
        allow_private=False,
        resolver=_count_dns,
    )
    assert dns_calls == 1

    ctx = _FakeTLSContext(wrapped_server_names)
    conn = gateway.PinnedHTTPSConnection(
        "www.githubstatus.com",
        443,
        pinned_targets=targets,
        connect_deadline=time.monotonic() + 3.0,
        context=ctx,  # type: ignore[arg-type]
    )
    with pytest.raises(gateway.GatewayError) as tunnel_err:
        conn.set_tunnel("evil.example.com", 443)
    assert tunnel_err.value.blocked is True

    conn.connect()
    assert dns_calls == 1
    assert connected_targets == [(socket.AF_INET6, 6, ("2606:4700:4700::1111", 443, 0, 0))]
    assert wrapped_server_names == ["www.githubstatus.com"]


def test_ignores_proxy_and_netrc_checks_both_wire_headers_and_blocks_redirects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    netrc_file = tmp_path / ".netrc"
    netrc_file.write_text(
        "machine api.groq.com login netrcuser password netrcsecret\n"
        "machine www.githubstatus.com login netrcuser password netrcsecret\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9")
    monkeypatch.setenv("ALL_PROXY", "http://127.0.0.1:9")

    # 1. Live POST checks actual wire headers (Authorization from gateway key, Host, Accept-Encoding, no proxy/.netrc).
    raw_llm_ok = (
        b"HTTP/1.1 200 OK\r\n"
        b"Content-Type: application/json\r\n"
        b"Content-Length: 2\r\n\r\n{}"
    )
    llm_ep = gateway.ParsedEndpoint("https", "api.groq.com", 443, "/openai/v1/chat/completions")
    sent_post: list[bytes] = []
    mem_post = _MemoryRawSocket(raw_llm_ok, sink=sent_post)
    with monkeypatch.context() as mp:
        mp.setattr(socket, "socket", lambda *a, **kw: mem_post)
        res_p, att_p, err_p, blk_p, _ = gateway._execute_single_http_call(
            method="POST",
            endpoint=llm_ep,
            headers={"Content-Type": "application/json", "Authorization": "Bearer sk-live-wire-key"},
            body=b'{"x":1}',
            deadline=time.monotonic() + 5.0,
            max_body_bytes=gateway.MAX_LLM_BODY_BYTES,
            allow_private=False,
            resolver=lambda *a, **kw: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("1.1.1.1", 443))],
            ssl_context=_FakeTLSContext(),  # type: ignore[arg-type]
        )
    assert err_p is None and blk_p is False and res_p is not None and att_p["http_class"] == "2xx"
    assert mem_post.connected_addr == ("1.1.1.1", 443)
    raw_post_req = b"".join(sent_post).decode("ascii", errors="replace")
    assert "POST /openai/v1/chat/completions HTTP/1.1" in raw_post_req
    assert "Host: api.groq.com" in raw_post_req
    assert "Accept-Encoding: identity" in raw_post_req
    assert "Authorization: Bearer sk-live-wire-key" in raw_post_req
    assert "Proxy-Authorization" not in raw_post_req
    assert "netrcsecret" not in raw_post_req

    # 2. Live GET checks actual wire headers (no Authorization, no netrc, pinned IP).
    raw_get_ok = (
        b"HTTP/1.1 200 OK\r\n"
        b"Content-Type: application/json\r\n"
        b"Content-Length: 31\r\n\r\n"
        b'{"status":{"indicator":"none"}}'
    )
    status_ep = gateway.ParsedEndpoint("https", "www.githubstatus.com", 443, "/api/v2/status.json")
    sent_get: list[bytes] = []
    mem_get = _MemoryRawSocket(raw_get_ok, sink=sent_get)
    with monkeypatch.context() as mp:
        mp.setattr(socket, "socket", lambda *a, **kw: mem_get)
        res_g, att_g, err_g, blk_g, _ = gateway._execute_single_http_call(
            method="GET",
            endpoint=status_ep,
            headers={},
            body=b"",
            deadline=time.monotonic() + 5.0,
            max_body_bytes=gateway.MAX_STATUS_BODY_BYTES,
            allow_private=False,
            resolver=lambda *a, **kw: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("1.1.1.1", 443))],
            ssl_context=_FakeTLSContext(),  # type: ignore[arg-type]
        )
    assert err_g is None and blk_g is False and res_g is not None and att_g["http_class"] == "2xx"
    assert mem_get.connected_addr == ("1.1.1.1", 443)
    raw_get_req = b"".join(sent_get).decode("ascii", errors="replace")
    assert "GET /api/v2/status.json HTTP/1.1" in raw_get_req
    assert "Host: www.githubstatus.com" in raw_get_req
    assert "Accept-Encoding: identity" in raw_get_req
    assert "Authorization" not in raw_get_req
    assert "netrcsecret" not in raw_get_req

    # 3. 302 redirect is blocked without following Location.
    raw_redir = (
        b"HTTP/1.1 302 Found\r\n"
        b"Location: https://169.254.169.254/latest/meta-data/\r\n"
        b"Content-Length: 0\r\n\r\n"
    )
    _, att_r, err_r, blk_r, retry_r, _ = _run_http_with_memory_response(monkeypatch, raw_redir)
    assert err_r == "policy" and blk_r is True and retry_r is False
    assert att_r["http_class"] == "3xx" and att_r["status"] == "blocked"


def test_sslkeylogfile_removed_before_context(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SSLKEYLOGFILE", "C:/tmp/keys.log")
    ctx = gateway._create_strict_ssl_context()
    assert "SSLKEYLOGFILE" not in os.environ
    assert ctx.minimum_version == ssl.TLSVersion.TLSv1_2
    assert ctx.check_hostname is True
    assert ctx.verify_mode == ssl.CERT_REQUIRED


# Header/body limits, non-ASCII headers, compression, chunked/slowloris, Retry-After, late DNS, no POST retry


def test_header_size_count_and_non_ascii_headers(monkeypatch: pytest.MonkeyPatch) -> None:
    def _build_with_headers(n: int) -> bytes:
        lines = [b"HTTP/1.1 200 OK\r\n", b"Content-Type: application/json\r\n", b"Content-Length: 2\r\n"]
        for i in range(n - 2):
            lines.append(f"X-H{i}: v\r\n".encode("ascii"))
        lines.append(b"\r\n{}")
        return b"".join(lines)

    res_ok, _, err_ok, _, _, _ = _run_http_with_memory_response(monkeypatch, _build_with_headers(100))
    assert err_ok is None and res_ok is not None

    _, _, err_bad, _, _, _ = _run_http_with_memory_response(monkeypatch, _build_with_headers(101))
    assert err_bad == "limit"

    prefix = b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 2\r\nX-Pad: "
    suffix = b"\r\n\r\n"
    pad_exact = gateway.MAX_HTTP_HEADERS_BYTES - len(prefix) - len(suffix)
    _, _, e1, _, _, _ = _run_http_with_memory_response(monkeypatch, prefix + (b"a" * pad_exact) + suffix + b"{}")
    assert e1 is None
    _, _, e2, _, _, _ = _run_http_with_memory_response(monkeypatch, prefix + (b"a" * (pad_exact + 1)) + suffix + b"{}")
    assert e2 == "limit"

    # Non-ASCII raw header bytes must NOT crash with AttributeError (compat32 Header object).
    raw_non_ascii_ce = (
        b"HTTP/1.1 200 OK\r\n"
        b"Content-Type: application/json\r\n"
        b"Content-Encoding: \xff\r\n"
        b"Content-Length: 2\r\n\r\n{}"
    )
    _, _, e_ce, _, _, _ = _run_http_with_memory_response(monkeypatch, raw_non_ascii_ce)
    assert e_ce == "schema"

    raw_non_ascii_ct = (
        b"HTTP/1.1 200 OK\r\n"
        b"Content-Type: application/json; note=\xff\r\n"
        b"Retry-After: \xff\r\n"
        b"Content-Length: 2\r\n\r\n{}"
    )
    res_ct, _, e_ct, _, _, _ = _run_http_with_memory_response(monkeypatch, raw_non_ascii_ct)
    assert e_ct is None and res_ct is not None
    assert gateway._is_json_content_type(res_ct.headers) is False
    assert gateway.parse_retry_after(res_ct.headers) == (False, None)


@pytest.mark.parametrize(
    ("ce_header", "should_pass"),
    [
        (b"", True),
        (b"Content-Encoding: identity\r\n", True),
        (b"Content-Encoding: IDENTITY\r\n", True),
        (b"Content-Encoding: gzip\r\n", False),
        (b"Content-Encoding: identity, gzip\r\n", False),
        (b"Content-Encoding: identity\r\nContent-Encoding: identity\r\n", False),
    ],
)
def test_content_encoding_strictness(
    monkeypatch: pytest.MonkeyPatch, ce_header: bytes, should_pass: bool
) -> None:
    raw = (
        b"HTTP/1.1 200 OK\r\n"
        b"Content-Type: application/json\r\n"
        + ce_header
        + b"Content-Length: 2\r\n\r\n{}"
    )
    res, _, err, _, _, _ = _run_http_with_memory_response(monkeypatch, raw)
    if should_pass:
        assert err is None and res is not None and res.body == b"{}"
    else:
        assert err == "schema"


def test_chunked_streaming_limit_trailers_and_slowloris(monkeypatch: pytest.MonkeyPatch, clock: _Clock) -> None:
    body_over = b'{"status":"' + (b"x" * 200) + b'"}'
    chunked = f"{len(body_over):x}\r\n".encode("ascii") + body_over + b"\r\n0\r\n\r\n"
    raw = b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n" + chunked
    _, att, err, _, _, _ = _run_http_with_memory_response(monkeypatch, raw, max_body_bytes=100)
    assert err == "limit" and att["truncated"] is True

    big_trailer = b"X-T: " + (b"z" * (gateway.MAX_TRAILERS_BYTES + 10)) + b"\r\n"
    raw_tr = (
        b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n"
        b"2\r\n{}\r\n0\r\n" + big_trailer + b"\r\n"
    )
    _, _, err2, _, _, _ = _run_http_with_memory_response(monkeypatch, raw_tr, max_body_bytes=1024)
    assert err2 == "limit"

    slow_raw = (
        b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n"
        b"10\r\n0123456789abcdef\r\n0\r\n\r\n"
    )
    _, att3, err3, _, _, _ = _run_http_with_memory_response(
        monkeypatch,
        slow_raw,
        deadline=clock.now + 0.12,
        clock=clock,
        chunk_size=2,
        chunk_delay=0.05,
    )
    assert err3 == "timeout" and att3["http_class"] == "timeout"


def test_late_dns_prevents_connect(monkeypatch: pytest.MonkeyPatch, clock: _Clock) -> None:
    connect_called = False

    def _forbid_socket(*args: Any, **kwargs: Any) -> Any:
        nonlocal connect_called
        connect_called = True
        raise AssertionError("connect must not run after expired DNS")

    def _slow_dns(*args: Any, **kwargs: Any) -> list[Any]:
        clock.advance(0.08)
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("1.1.1.1", 443))]

    monkeypatch.setattr(socket, "socket", _forbid_socket)
    _, att, err, _, retryable = gateway._execute_single_http_call(
        method="GET",
        endpoint=gateway.ParsedEndpoint("https", "www.githubstatus.com", 443, "/api/v2/status.json"),
        headers={},
        body=b"",
        deadline=clock.now + 0.03,
        max_body_bytes=1024,
        allow_private=False,
        resolver=_slow_dns,
        ssl_context=_FakeTLSContext(),  # type: ignore[arg-type]
    )
    assert err == "timeout" and att["http_class"] == "timeout" and retryable is False
    assert connect_called is False


def test_retry_after_get_retry_revalidates_dns_and_no_post_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert gateway.parse_retry_after(_make_headers([])) == (True, None)
    assert gateway.parse_retry_after(_make_headers([("Retry-After", "2")])) == (True, 2.0)
    assert gateway.parse_retry_after(_make_headers([("Retry-After", "999999")])) == (False, None)
    assert gateway.parse_retry_after(_make_headers([("Retry-After", "garbage")])) == (False, None)
    assert gateway.parse_retry_after(_make_headers([("Retry-After", "1"), ("Retry-After", "2")])) == (False, None)

    # Real _execute_single_http_call path: 429 -> 200 triggers TWO DNS lookups (one per attempt).
    raw_429 = (
        b"HTTP/1.1 429 Too Many Requests\r\n"
        b"Content-Type: application/json\r\n"
        b"Retry-After: 0\r\n"
        b"Content-Length: 16\r\n\r\n"
        b'{"error":"busy"}'
    )
    raw_200 = (
        b"HTTP/1.1 200 OK\r\n"
        b"Content-Type: application/json\r\n"
        b"Content-Length: 31\r\n\r\n"
        b'{"status":{"indicator":"none"}}'
    )
    dns_calls = 0
    sock_queue = [_MemoryRawSocket(raw_429), _MemoryRawSocket(raw_200)]
    sleeps: list[float] = []

    def _dns_ok(*args: Any, **kwargs: Any) -> list[Any]:
        nonlocal dns_calls
        dns_calls += 1
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("1.1.1.1", 443))]

    cfg = _live_config()
    svc = gateway.GatewayService(
        cfg,
        resolver=_dns_ok,
        sleep_fn=sleeps.append,
        ssl_context=_FakeTLSContext(),  # type: ignore[arg-type]
    )
    with monkeypatch.context() as mp:
        mp.setattr(socket, "socket", lambda *a, **kw: sock_queue.pop(0))
        resp = svc.handle_ipc_request({
            "op": "status",
            "request_id": str(uuid.uuid4()),
            "expected_mode": "live",
            "timeout_ms": 5000,
            "ipc_token": cfg.ipc_token,
            "payload": {},
        })
    assert resp["ok"] is True and resp["data"] == {"status": "ok"}
    assert dns_calls == 2
    assert [a["attempt"] for a in resp["attempts"]] == [1, 2]
    assert resp["attempts"][0]["status"] == "error" and resp["attempts"][0]["reason"] == "rate_limit"
    assert resp["attempts"][1]["status"] == "ok"
    assert sleeps == [gateway.GET_RETRY_DELAY_S]

    # DNS rebinding on 2nd attempt (1st -> public 429, 2nd -> 127.0.0.1) is blocked before TCP connect.
    dns_calls_2 = 0
    tcp_calls_2 = 0

    def _dns_rebind(*args: Any, **kwargs: Any) -> list[Any]:
        nonlocal dns_calls_2
        dns_calls_2 += 1
        if dns_calls_2 == 1:
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("1.1.1.1", 443))]
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 443))]

    def _sock_rebind(*args: Any, **kwargs: Any) -> Any:
        nonlocal tcp_calls_2
        tcp_calls_2 += 1
        return _MemoryRawSocket(raw_429)

    svc_rebind = gateway.GatewayService(
        cfg,
        resolver=_dns_rebind,
        sleep_fn=lambda _: None,
        ssl_context=_FakeTLSContext(),  # type: ignore[arg-type]
    )
    with monkeypatch.context() as mp:
        mp.setattr(socket, "socket", _sock_rebind)
        resp_reb = svc_rebind.handle_ipc_request({
            "op": "status",
            "request_id": str(uuid.uuid4()),
            "expected_mode": "live",
            "timeout_ms": 5000,
            "ipc_token": cfg.ipc_token,
            "payload": {},
        })
    assert resp_reb["ok"] is False and resp_reb["error_code"] == "policy" and resp_reb["blocked"] is True
    assert dns_calls_2 == 2 and tcp_calls_2 == 1
    assert [a["attempt"] for a in resp_reb["attempts"]] == [1, 2]
    assert resp_reb["attempts"][1]["status"] == "blocked"

    # POST 429 must NEVER retry.
    post_dns = 0
    with monkeypatch.context() as mp:
        mp.setattr(socket, "socket", lambda *a, **kw: _MemoryRawSocket(raw_429))

        def _count_post_dns(*a: Any, **kw: Any) -> list[Any]:
            nonlocal post_dns
            post_dns += 1
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("1.1.1.1", 443))]

        svc_post = gateway.GatewayService(
            cfg,
            resolver=_count_post_dns,
            sleep_fn=lambda _: None,
            ssl_context=_FakeTLSContext(),  # type: ignore[arg-type]
        )
        resp_post = svc_post.handle_ipc_request({
            "op": "complete",
            "request_id": str(uuid.uuid4()),
            "expected_mode": "live",
            "timeout_ms": 5000,
            "ipc_token": cfg.ipc_token,
            "payload": _make_llm_request(),
        })
    assert resp_post["ok"] is False and resp_post["error_code"] == "rate_limit"
    assert post_dns == 1 and len(resp_post["attempts"]) == 1


# API key validation, key rotation, repr redaction, no secret leakage into GET or errors


@pytest.mark.parametrize(
    "bad_key",
    [
        "",
        "sk-with space-123456",
        "sk-with-cr\r-123456",
        "sk-with-lf\n-123456",
        "sk-with-tab\t-123456",
        "sk-with-nul\x00-123456",
        " sk-leading-space-12345",
        "sk-trailing-space-12345 ",
    ],
)
def test_rejects_bad_api_key_at_startup_with_zero_network_calls(
    bad_key: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    net_calls = 0

    def _forbid(*args: Any, **kwargs: Any) -> Any:
        nonlocal net_calls
        net_calls += 1
        raise AssertionError("No DNS or socket calls allowed for invalid API key")

    monkeypatch.setattr(socket, "getaddrinfo", _forbid)
    monkeypatch.setattr(socket, "socket", _forbid)

    env = {
        "GATEWAY_MODE": "live",
        "GATEWAY_LISTEN": "127.0.0.1:18081",
        "GATEWAY_IPC_TOKEN": "token-0123456789abcdef",
        "LLM_API_URL": "https://api.groq.com/openai/v1/chat/completions",
        "STATUS_API_URL": "https://www.githubstatus.com/api/v2/status.json",
        "LLM_API_KEY": bad_key,
    }
    with pytest.raises(gateway.GatewayError) as exc_info:
        gateway.load_gateway_config_from_env(env)
    assert exc_info.value.reason == "input"
    if bad_key:
        assert bad_key not in str(exc_info.value)

    bad_cfg = _live_config(api_key=bad_key)
    with pytest.raises(gateway.GatewayError) as svc_err:
        gateway.GatewayService(bad_cfg)
    assert svc_err.value.reason == "input"
    assert net_calls == 0


def test_config_and_client_repr_redact_secrets() -> None:
    token = "secret-ipc-token-0123456789"
    key = "sk-secret-api-key-9876543210"
    cfg = _live_config(api_key=key, ipc_token=token)
    assert token not in repr(cfg)
    assert key not in repr(cfg)

    client = gateway.GatewayClient("127.0.0.1:18081", ipc_token=token, expected_mode="live")
    assert token not in repr(client)


def test_mock_mode_forbids_llm_api_key_even_empty() -> None:
    env = {
        "GATEWAY_MODE": "mock",
        "GATEWAY_LISTEN": "127.0.0.1:18081",
        "GATEWAY_IPC_TOKEN": "token-0123456789abcdef",
        "LLM_API_URL": "http://127.0.0.1:18080/v1/chat/completions",
        "STATUS_API_URL": "http://127.0.0.1:18080/status",
        "LLM_API_KEY": "",
    }
    with pytest.raises(gateway.GatewayError) as exc_info:
        gateway.load_gateway_config_from_env(env)
    assert exc_info.value.reason == "policy" and exc_info.value.blocked is True


def test_key_rotation_and_secret_absence_in_get_and_errors() -> None:
    old_key = "sk-old-secret-marker-999999"
    new_key = "sk-new-secret-marker-888888"
    seen_headers: list[tuple[str, dict[str, str]]] = []

    def _exec(**kwargs: Any) -> tuple[gateway.HTTPResult | None, dict[str, Any], str | None, bool, bool]:
        seen_headers.append((kwargs["method"], dict(kwargs["headers"])))
        if kwargs["method"] == "GET":
            return (
                gateway.HTTPResult(
                    status_code=200,
                    headers=_make_headers([("Content-Type", "application/json")]),
                    body=b'{"status":{"indicator":"none"}}',
                ),
                _make_attempt(1, status="ok", http_class="2xx", bytes_out=31),
                None,
                False,
                False,
            )
        auth = kwargs["headers"].get("Authorization", "")
        if auth == f"Bearer {new_key}":
            body = json.dumps({
                "model": mock_api.DEFAULT_MOCK_MODEL,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": mock_api.REFUSE_PLAN_JSON}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            }).encode("utf-8")
            return (
                gateway.HTTPResult(status_code=200, headers=_make_headers([("Content-Type", "application/json")]), body=body),
                _make_attempt(1, status="ok", http_class="2xx", bytes_out=len(body)),
                None,
                False,
                False,
            )
        return (
            gateway.HTTPResult(
                status_code=401,
                headers=_make_headers([("Content-Type", "application/json")]),
                body=f'{{"error":"invalid {old_key}"}}'.encode("utf-8"),
            ),
            _make_attempt(1, status="ok", http_class="4xx", bytes_out=32),
            None,
            False,
            False,
        )

    old_cfg = _live_config(api_key=old_key)
    old_svc = gateway.GatewayService(old_cfg, http_executor=_exec)
    r_old = old_svc.handle_ipc_request({
        "op": "complete",
        "request_id": str(uuid.uuid4()),
        "expected_mode": "live",
        "timeout_ms": 5000,
        "ipc_token": old_cfg.ipc_token,
        "payload": _make_llm_request(),
    })
    assert r_old["ok"] is False and r_old["error_code"] == "upstream"
    assert r_old["auth_error"] is True
    assert old_key not in json.dumps(r_old)

    new_cfg = _live_config(api_key=new_key)
    new_svc = gateway.GatewayService(new_cfg, http_executor=_exec)
    r_new = new_svc.handle_ipc_request({
        "op": "complete",
        "request_id": str(uuid.uuid4()),
        "expected_mode": "live",
        "timeout_ms": 5000,
        "ipc_token": new_cfg.ipc_token,
        "payload": _make_llm_request(),
    })
    assert r_new["ok"] is True

    r_status = new_svc.handle_ipc_request({
        "op": "status",
        "request_id": str(uuid.uuid4()),
        "expected_mode": "live",
        "timeout_ms": 5000,
        "ipc_token": new_cfg.ipc_token,
        "payload": {},
    })
    assert r_status["ok"] is True
    assert [h for m, h in seen_headers if m == "GET"] == [{}]


# IPC framing, resilience, first-byte deadline, usage preservation, end-to-end llm.py + metrics.py (in memory)


def test_ipc_token_mode_mismatch_end_to_end_in_memory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    token = secrets.token_urlsafe(24)
    app = mock_api.MockAPIApp(status_indicator="critical")
    cfg, allowlist = _mock_config(ipc_token=token)
    svc = gateway.GatewayService(
        cfg,
        http_executor=_make_in_memory_mock_executor(app),
        mock_allowlist=allowlist,
    )

    with monkeypatch.context() as mp:
        mp.setattr(
            socket,
            "socket",
            lambda *a, **kw: _MemoryRawSocket(on_frame=lambda raw: _dispatch_frame_to_service(svc, raw)),
        )
        client = gateway.GatewayClient("127.0.0.1:18081", ipc_token=token, expected_mode="mock")

        # Critical indicator maps to "down" and is a successful status call.
        status_val, attempts = client.status(time.monotonic() + 5.0)
        assert status_val == "down"
        assert len(attempts) == 1 and attempts[0]["status"] == "ok"

        # Wrong IPC token -> policy block, zero upstream calls.
        calls_before = app.status_calls
        bad_tok_client = gateway.GatewayClient(
            "127.0.0.1:18081", ipc_token="wrong-token-1234567890", expected_mode="mock"
        )
        with pytest.raises(gateway.GatewayError) as tok_err:
            bad_tok_client.status(time.monotonic() + 5.0)
        assert tok_err.value.reason == "policy" and tok_err.value.blocked is True
        assert tok_err.value.attempts == []
        assert app.status_calls == calls_before

        # Mode mismatch (client=live vs gateway=mock) -> policy block, zero upstream calls.
        wrong_mode_client = gateway.GatewayClient("127.0.0.1:18081", ipc_token=token, expected_mode="live")
        with pytest.raises(gateway.GatewayError) as mode_err:
            wrong_mode_client.status(time.monotonic() + 5.0)
        assert mode_err.value.reason == "policy" and mode_err.value.blocked is True
        assert mode_err.value.attempts == []
        assert app.status_calls == calls_before

        # End-to-end llm.request_plan -> GatewayClient.complete -> planner.parse_plan -> metrics.
        system_prompt = planner.build_prompt("a", planner.ALL_OPS)
        completion, llm_attempts = llm.request_plan(
            mock_api.DEMO_TASK,
            system_prompt,
            mock_api.DEFAULT_MOCK_MODEL,
            client.complete,
            time.monotonic() + 5.0,
        )
        assert completion.model == mock_api.DEFAULT_MOCK_MODEL
        plan = planner.parse_plan(completion.content, tmp_path, planner.ALL_OPS)
        assert plan.decision == "execute"
        assert len(llm_attempts) == 1

    # Reverse mode mismatch (client=mock vs gateway=live) -> policy block, zero upstream calls.
    live_cfg = _live_config(ipc_token=token)
    live_calls = 0

    def _forbid_live(**kwargs: Any) -> Any:
        nonlocal live_calls
        live_calls += 1
        raise AssertionError("Upstream must not run on mode mismatch")

    live_svc = gateway.GatewayService(live_cfg, http_executor=_forbid_live)
    rev_resp = live_svc.handle_ipc_request({
        "op": "status",
        "request_id": str(uuid.uuid4()),
        "expected_mode": "mock",
        "timeout_ms": 5000,
        "ipc_token": token,
        "payload": {},
    })
    assert rev_resp["ok"] is False and rev_resp["error_code"] == "policy" and rev_resp["blocked"] is True
    assert rev_resp["attempts"] == [] and live_calls == 0

    session = metrics.open_metrics(tmp_path / "state")
    try:
        run_id = metrics.start_run(session.db, "cli_mock", mock_api.DEFAULT_MOCK_MODEL, "a")
        call_id = metrics.begin_call(session.db, run_id, None, "llm", 0)
        metrics.record_ipc_attempts(
            session.db,
            call_id,
            llm_attempts,
            final_status="ok",
            usage={
                "actual_model": completion.model,
                "input_tokens": completion.input_tokens,
                "output_tokens": completion.output_tokens,
                "provider_ms": completion.provider_ms,
            },
        )
        metrics.finish_run(session.db, run_id, "ok", duration_ms=10)
    finally:
        session.close()


def test_ipc_first_byte_waits_beyond_read_timeout_within_deadline(
    monkeypatch: pytest.MonkeyPatch, clock: _Clock,
) -> None:
    token = secrets.token_urlsafe(24)
    app = mock_api.MockAPIApp(status_indicator="none")
    cfg, allowlist = _mock_config(ipc_token=token)
    svc = gateway.GatewayService(
        cfg,
        http_executor=_make_in_memory_mock_executor(app),
        mock_allowlist=allowlist,
    )

    # Wait for first byte beyond READ_TIMEOUT_S succeeds within deadline,
    # whereas slow remaining bytes (> READ_TIMEOUT_S) fail with ipc_unknown.
    with monkeypatch.context() as mp:
        mp.setattr(gateway, "READ_TIMEOUT_S", 0.04)
        mp.setattr(
            socket,
            "socket",
            lambda *a, **kw: _MemoryRawSocket(
                clock=clock, first_byte_delay=0.10,
                on_frame=lambda raw: _dispatch_frame_to_service(svc, raw),
            ),
        )
        client = gateway.GatewayClient("127.0.0.1:18081", ipc_token=token, expected_mode="mock")
        status_val, attempts = client.status(clock.now + 2.0)
    assert status_val == "ok" and len(attempts) == 1

    with monkeypatch.context() as mp:
        mp.setattr(gateway, "READ_TIMEOUT_S", 0.03)
        mp.setattr(
            socket,
            "socket",
            lambda *a, **kw: _MemoryRawSocket(
                chunk_size=1,
                clock=clock, chunk_delay=0.08,
                on_frame=lambda raw: _dispatch_frame_to_service(svc, raw),
            ),
        )
        client_slow_body = gateway.GatewayClient("127.0.0.1:18081", ipc_token=token, expected_mode="mock")
        with pytest.raises(gateway.GatewayError) as slow_err:
            client_slow_body.status(clock.now + 2.0)
    assert slow_err.value.reason == "ipc_unknown"


def test_ipc_resilience_against_non_ascii_token_unhashable_op_deep_json_and_bad_frames() -> None:
    token = secrets.token_urlsafe(24)
    cfg, allowlist = _mock_config(ipc_token=token)
    svc = gateway.GatewayService(
        cfg,
        http_executor=_make_in_memory_mock_executor(mock_api.MockAPIApp()),
        mock_allowlist=allowlist,
    )
    srv = gateway.GatewayServer(svc)

    # 1. Non-ASCII ipc_token must return policy error, not TypeError.
    r_non_ascii = svc.handle_ipc_request({
        "op": "status",
        "request_id": str(uuid.uuid4()),
        "expected_mode": "mock",
        "timeout_ms": 5000,
        "ipc_token": "токен-не-ascii-123456",
        "payload": {},
    })
    assert r_non_ascii["ok"] is False and r_non_ascii["error_code"] == "policy" and r_non_ascii["blocked"] is True

    # 2. Unhashable op (list) must return policy error, not TypeError.
    r_unhashable = svc.handle_ipc_request({
        "op": ["status"],
        "request_id": str(uuid.uuid4()),
        "expected_mode": "mock",
        "timeout_ms": 5000,
        "ipc_token": token,
        "payload": {},
    })
    assert r_unhashable["ok"] is False and r_unhashable["error_code"] == "policy" and r_unhashable["blocked"] is True

    # 3. Oversized length, truncated frame, and deeply nested JSON handled cleanly in _serve_connection.
    depth = 15000
    deep_json = b'{"nested":' + b"[" * depth + b"]" * depth + b"}"
    assert len(deep_json) <= gateway.MAX_IPC_REQUEST_BYTES
    with pytest.raises(RecursionError):
        json.loads(deep_json)
    bad_frames = [
        struct.pack("!I", gateway.MAX_IPC_REQUEST_BYTES + 1),
        struct.pack("!I", 100) + b"partial",
        struct.pack("!I", len(deep_json)) + deep_json,
    ]
    for raw in bad_frames:
        sink: list[bytes] = []
        fake_conn = _MemoryRawSocket(raw, sink=sink)
        srv._serve_connection(fake_conn)  # type: ignore[arg-type]
        assert fake_conn.closed is True
        assert sink == []

    # 4. Subsequent valid request still succeeds cleanly.
    valid_req = {
        "op": "status",
        "request_id": str(uuid.uuid4()),
        "expected_mode": "mock",
        "timeout_ms": 5000,
        "ipc_token": token,
        "payload": {},
    }
    valid_payload = json.dumps(valid_req).encode("utf-8")
    valid_sink: list[bytes] = []
    valid_conn = _MemoryRawSocket(struct.pack("!I", len(valid_payload)) + valid_payload, sink=valid_sink)
    srv._serve_connection(valid_conn)  # type: ignore[arg-type]
    raw_reply = b"".join(valid_sink)
    (rlen,) = struct.unpack("!I", raw_reply[:4])
    reply = json.loads(raw_reply[4 : 4 + rlen].decode("utf-8"))
    assert reply["ok"] is True and reply["data"] == {"status": "ok"}


def test_concurrent_ipc_request_receives_rate_limit_immediately() -> None:
    token = secrets.token_urlsafe(24)
    cfg, allowlist = _mock_config(ipc_token=token)
    entered = threading.Event()
    release = threading.Event()

    def _blocking_exec(**kwargs: Any) -> tuple[gateway.HTTPResult | None, dict[str, Any], str | None, bool, bool]:
        entered.set()
        release.wait(timeout=5.0)
        return (
            gateway.HTTPResult(
                status_code=200,
                headers=_make_headers([("Content-Type", "application/json")]),
                body=b'{"status":{"indicator":"none"}}',
            ),
            _make_attempt(1, status="ok", http_class="2xx", bytes_out=31),
            None,
            False,
            False,
        )

    svc = gateway.GatewayService(cfg, http_executor=_blocking_exec, mock_allowlist=allowlist)
    srv = gateway.GatewayServer(svc)

    req1 = json.dumps({
        "op": "status",
        "request_id": str(uuid.uuid4()),
        "expected_mode": "mock",
        "timeout_ms": 5000,
        "ipc_token": token,
        "payload": {},
    }).encode("utf-8")
    req2 = json.dumps({
        "op": "status",
        "request_id": str(uuid.uuid4()),
        "expected_mode": "mock",
        "timeout_ms": 5000,
        "ipc_token": token,
        "payload": {},
    }).encode("utf-8")

    sink1: list[bytes] = []
    sink2: list[bytes] = []
    c1 = _MemoryRawSocket(struct.pack("!I", len(req1)) + req1, sink=sink1)
    c2 = _MemoryRawSocket(struct.pack("!I", len(req2)) + req2, sink=sink2)

    t1 = threading.Thread(target=srv._serve_connection, args=(c1,), daemon=True)
    t1.start()
    assert entered.wait(timeout=2.0)

    # While request 1 is in flight, concurrent request 2 gets immediate rate_limit.
    srv._serve_connection(c2)  # type: ignore[arg-type]
    release.set()
    t1.join(timeout=3.0)

    raw2 = b"".join(sink2)
    (len2,) = struct.unpack("!I", raw2[:4])
    resp2 = json.loads(raw2[4 : 4 + len2].decode("utf-8"))
    assert resp2["ok"] is False and resp2["error_code"] == "rate_limit" and resp2["attempts"] == []

    raw1 = b"".join(sink1)
    (len1,) = struct.unpack("!I", raw1[:4])
    resp1 = json.loads(raw1[4 : 4 + len1].decode("utf-8"))
    assert resp1["ok"] is True


def test_complete_preserves_error_usage_and_records_in_metrics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    token = secrets.token_urlsafe(24)
    cfg, allowlist = _mock_config(ipc_token=token)

    def _err_with_usage(**kwargs: Any) -> tuple[gateway.HTTPResult | None, dict[str, Any], str | None, bool, bool]:
        body = json.dumps({
            "model": mock_api.DEFAULT_MOCK_MODEL,
            "error": {"code": "context_length_exceeded", "message": "too long"},
            "usage": {"prompt_tokens": 4100, "completion_tokens": 0},
        }).encode("utf-8")
        return (
            gateway.HTTPResult(
                status_code=400,
                headers=_make_headers([("Content-Type", "application/json")]),
                body=body,
            ),
            _make_attempt(1, status="ok", http_class="4xx", bytes_out=len(body)),
            None,
            False,
            False,
        )

    svc = gateway.GatewayService(cfg, http_executor=_err_with_usage, mock_allowlist=allowlist)
    with monkeypatch.context() as mp:
        mp.setattr(
            socket,
            "socket",
            lambda *a, **kw: _MemoryRawSocket(on_frame=lambda raw: _dispatch_frame_to_service(svc, raw)),
        )
        client = gateway.GatewayClient("127.0.0.1:18081", ipc_token=token, expected_mode="mock")
        with pytest.raises(llm.LLMError) as exc_info:
            llm.request_plan(
                mock_api.DEMO_TASK,
                planner.build_prompt("a", planner.ALL_OPS),
                mock_api.DEFAULT_MOCK_MODEL,
                client.complete,
                time.monotonic() + 5.0,
            )
        assert exc_info.value.reason == "context_limit"
        assert len(exc_info.value.attempts) == 1
        assert exc_info.value.usage == {
            "actual_model": mock_api.DEFAULT_MOCK_MODEL,
            "input_tokens": 4100,
            "output_tokens": 0,
            "provider_ms": None,
        }

        # Mode mismatch -> empty attempts -> metrics accepts empty attempts cleanly.
        bad_client = gateway.GatewayClient("127.0.0.1:18081", ipc_token=token, expected_mode="live")
        with pytest.raises(llm.LLMError) as blocked_err:
            llm.request_plan(
                mock_api.DEMO_TASK,
                planner.build_prompt("a", planner.ALL_OPS),
                mock_api.DEFAULT_MOCK_MODEL,
                bad_client.complete,
                time.monotonic() + 5.0,
            )
        assert blocked_err.value.reason == "policy" and blocked_err.value.blocked is True
        assert blocked_err.value.attempts == [] and blocked_err.value.usage is None

    session = metrics.open_metrics(tmp_path / "state_err")
    try:
        run_id = metrics.start_run(session.db, "cli_mock", mock_api.DEFAULT_MOCK_MODEL, "a")
        call_id = metrics.begin_call(session.db, run_id, None, "llm", 0)
        metrics.record_ipc_attempts(
            session.db,
            call_id,
            exc_info.value.attempts,
            final_status="error",
            final_reason="context_limit",
            usage=exc_info.value.usage,
        )
        metrics.finish_run(session.db, run_id, "error", duration_ms=5, reason="context_limit")
    finally:
        session.close()


def test_ipc_drop_returns_ipc_unknown_without_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    token = secrets.token_urlsafe(24)
    connects = 0

    def _make_drop_sock(*args: Any, **kwargs: Any) -> _MemoryRawSocket:
        nonlocal connects
        connects += 1
        # Returns empty bytes immediately after frame send (simulating dropped server).
        return _MemoryRawSocket(on_frame=lambda _raw: b"")

    with monkeypatch.context() as mp:
        mp.setattr(socket, "socket", _make_drop_sock)
        client = gateway.GatewayClient("127.0.0.1:18081", ipc_token=token, expected_mode="mock")
        with pytest.raises(llm.LLMError) as err:
            client.complete(_make_llm_request(), time.monotonic() + 3.0)
    assert err.value.reason == "ipc_unknown"
    assert err.value.attempts == []
    assert connects == 1


def test_error_usage_rejects_mismatched_or_leaked_key_model_and_client_invariants(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    leaked_key = "gsk_secret_provider_key_1234567890"
    cfg = _live_config(api_key=leaked_key)

    def _exec_echo_key(**kwargs: Any) -> tuple[gateway.HTTPResult | None, dict[str, Any], str | None, bool, bool]:
        body = json.dumps({
            "model": leaked_key,
            "error": {"message": "unauthorized"},
            "usage": {"prompt_tokens": 12, "completion_tokens": 0},
        }).encode("utf-8")
        return (
            gateway.HTTPResult(
                status_code=401,
                headers=_make_headers([("Content-Type", "application/json")]),
                body=body,
            ),
            _make_attempt(1, status="ok", http_class="4xx", bytes_out=len(body)),
            None,
            False,
            False,
        )

    svc = gateway.GatewayService(cfg, http_executor=_exec_echo_key)
    with monkeypatch.context() as mp:
        mp.setattr(
            socket,
            "socket",
            lambda *a, **kw: _MemoryRawSocket(on_frame=lambda raw: _dispatch_frame_to_service(svc, raw)),
        )
        client = gateway.GatewayClient("127.0.0.1:18081", ipc_token=cfg.ipc_token, expected_mode="live")
        with pytest.raises(llm.LLMError) as err:
            llm.request_plan(
                mock_api.DEMO_TASK,
                planner.build_prompt("a", planner.ALL_OPS),
                mock_api.DEFAULT_MOCK_MODEL,
                client.complete,
                time.monotonic() + 5.0,
            )
    assert err.value.reason == "upstream"
    assert err.value.usage is None
    assert leaked_key not in str(err.value)

    # Client rejects status error carrying usage and ok=True with blocked=True.
    def _send_custom_ipc(resp_override: dict[str, Any]) -> Callable[[bytes], bytes]:
        def _handler(raw_frame: bytes) -> bytes:
            (length,) = struct.unpack("!I", raw_frame[:4])
            req = json.loads(raw_frame[4 : 4 + length].decode("utf-8"))
            reply = dict(resp_override, request_id=req["request_id"])
            enc = json.dumps(reply).encode("utf-8")
            return struct.pack("!I", len(enc)) + enc

        return _handler

    bad_status_usage_resp = {
        "ok": False,
        "data": None,
        "error_code": "upstream",
        "blocked": False,
        "auth_error": False,
        "attempts": [_make_attempt(1, status="error", reason="upstream", http_class="5xx")],
        "usage": {"actual_model": mock_api.DEFAULT_MOCK_MODEL, "input_tokens": 1, "output_tokens": 0, "provider_ms": None},
    }
    with monkeypatch.context() as mp:
        mp.setattr(socket, "socket", lambda *a, **kw: _MemoryRawSocket(on_frame=_send_custom_ipc(bad_status_usage_resp)))
        c = gateway.GatewayClient("127.0.0.1:18081", ipc_token=cfg.ipc_token, expected_mode="live")
        with pytest.raises(gateway.GatewayError) as st_err:
            c.status(time.monotonic() + 5.0)
    assert st_err.value.reason == "ipc_unknown"

    bad_ok_blocked_resp = {
        "ok": True,
        "data": {"status": "ok"},
        "error_code": None,
        "blocked": True,
        "auth_error": False,
        "attempts": [_make_attempt(1, status="ok", http_class="2xx")],
        "usage": None,
    }
    with monkeypatch.context() as mp:
        mp.setattr(socket, "socket", lambda *a, **kw: _MemoryRawSocket(on_frame=_send_custom_ipc(bad_ok_blocked_resp)))
        c = gateway.GatewayClient("127.0.0.1:18081", ipc_token=cfg.ipc_token, expected_mode="live")
        with pytest.raises(gateway.GatewayError) as ok_err:
            c.status(time.monotonic() + 5.0)
    assert ok_err.value.reason == "ipc_unknown"


def test_truncated_401_does_not_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. Truncated HTTP 401 body must NOT be treated as retryable network error.
    raw_401_trunc = (
        b"HTTP/1.1 401 Unauthorized\r\n"
        b"Content-Type: application/json\r\n"
        b"Content-Length: 500\r\n\r\n"
        b'{"err":'
    )
    dns_calls = 0

    def _dns(*a: Any, **kw: Any) -> list[Any]:
        nonlocal dns_calls
        dns_calls += 1
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("1.1.1.1", 443))]

    cfg = _live_config()
    svc = gateway.GatewayService(
        cfg,
        resolver=_dns,
        sleep_fn=lambda _: None,
        ssl_context=_FakeTLSContext(),  # type: ignore[arg-type]
    )
    with monkeypatch.context() as mp:
        mp.setattr(socket, "socket", lambda *a, **kw: _MemoryRawSocket(raw_401_trunc))
        resp = svc.handle_ipc_request({
            "op": "status",
            "request_id": str(uuid.uuid4()),
            "expected_mode": "live",
            "timeout_ms": 5000,
            "ipc_token": cfg.ipc_token,
            "payload": {},
        })
    assert resp["ok"] is False and resp["error_code"] == "upstream"
    assert dns_calls == 1 and len(resp["attempts"]) == 1
    assert resp["attempts"][0]["http_class"] == "4xx"

    assert resp["auth_error"] is True
    assert resp["attempts"][0]["bytes_out"] == len(b'{"err":')
    assert resp["attempts"][0]["truncated"] is True


def test_huge_int_json_handled(monkeypatch: pytest.MonkeyPatch) -> None:
    old_limit = sys.get_int_max_str_digits()
    try:
        if not old_limit or old_limit > 10000:
            sys.set_int_max_str_digits(4300)
        huge_json = b'{"x":' + b"9" * (sys.get_int_max_str_digits() + 1) + b"}"
        svc = _completion_service(huge_json)
        r_huge = _request(svc, "complete")
        assert r_huge["error_code"] == "schema" and len(r_huge["attempts"]) == 1
        with pytest.raises(gateway.GatewayError) as err:
            frame = struct.pack("!I", len(huge_json)) + huge_json
            gateway._recv_ipc_frame(_MemoryRawSocket(frame), time.monotonic() + 3, gateway.MAX_IPC_RESPONSE_BYTES)
        assert err.value.reason == "schema"
    finally:
        sys.set_int_max_str_digits(old_limit)

    cfg = svc.config
    huge_ipc_frame = struct.pack("!I", len(huge_json)) + huge_json
    with monkeypatch.context() as mp:
        mp.setattr(socket, "socket", lambda *a, **kw: _MemoryRawSocket(on_frame=lambda _raw: huge_ipc_frame))
        client = gateway.GatewayClient("127.0.0.1:18081", ipc_token=cfg.ipc_token, expected_mode="live")
        with pytest.raises(llm.LLMError) as ipc_err:
            client.complete(_make_llm_request(), time.monotonic() + 3.0)
    assert ipc_err.value.reason == "ipc_unknown"


@pytest.mark.parametrize(
    ("body", "expected_status", "expected_error"),
    [
        (b'{"status": {"indicator": "none"}}', "ok", None),
        (b'{"status": {"indicator": "minor"}}', "degraded", None),
        (b'{"status": {"indicator": "major"}}', "degraded", None),
        (b'{"status": {"indicator": "critical"}}', "down", None),
        (b'{"page": {}}', None, "schema"),
        (b'{"status": {"indicator": "maintenance"}}', None, "schema"),
        (b'{"status": {"indicator": 123}}', None, "schema"),
        (b"{bad", None, "schema"),
    ],
)
def test_status_indicator_mapping_and_errors(
    body: bytes, expected_status: str | None, expected_error: str | None
) -> None:
    if expected_error is None:
        assert gateway.normalize_status_body(body) == expected_status
    else:
        with pytest.raises(gateway.GatewayError) as exc_info:
            gateway.normalize_status_body(body)
        assert exc_info.value.reason == expected_error


def test_http_error_distinguished_from_down(monkeypatch: pytest.MonkeyPatch) -> None:
    token = secrets.token_urlsafe(24)
    app = mock_api.MockAPIApp(scenario="http_401")
    cfg, allowlist = _mock_config(ipc_token=token)
    svc = gateway.GatewayService(
        cfg,
        http_executor=_make_in_memory_mock_executor(app),
        mock_allowlist=allowlist,
    )
    with monkeypatch.context() as mp:
        mp.setattr(
            socket,
            "socket",
            lambda *a, **kw: _MemoryRawSocket(on_frame=lambda raw: _dispatch_frame_to_service(svc, raw)),
        )
        client = gateway.GatewayClient("127.0.0.1:18081", ipc_token=token, expected_mode="mock")
        with pytest.raises(gateway.GatewayError) as err:
            client.status(time.monotonic() + 5.0)
    assert err.value.reason == "upstream" and err.value.auth_error is True
    assert len(err.value.attempts) == 1
    assert err.value.attempts[0]["http_class"] == "4xx"


def test_rate_limit_enforced_per_operation() -> None:
    cfg = _live_config()
    svc = gateway.GatewayService(
        cfg,
        http_executor=lambda **kw: (
            gateway.HTTPResult(
                status_code=200,
                headers=_make_headers([("Content-Type", "application/json")]),
                body=b'{"status":{"indicator":"none"}}',
            ),
            _make_attempt(1, status="ok", http_class="2xx", bytes_out=31),
            None,
            False,
            False,
        ),
    )
    for _ in range(gateway.RATE_LIMIT_STATUS_PER_MIN):
        r = svc.handle_ipc_request({
            "op": "status",
            "request_id": str(uuid.uuid4()),
            "expected_mode": "live",
            "timeout_ms": 5000,
            "ipc_token": cfg.ipc_token,
            "payload": {},
        })
        assert r["ok"] is True

    over = svc.handle_ipc_request({
        "op": "status",
        "request_id": str(uuid.uuid4()),
        "expected_mode": "live",
        "timeout_ms": 5000,
        "ipc_token": cfg.ipc_token,
        "payload": {},
    })
    assert over["ok"] is False and over["error_code"] == "rate_limit" and over["attempts"] == []


@pytest.mark.skipif(os.name == "nt" or not hasattr(socket, "AF_UNIX"), reason="POSIX Unix sockets only")
def test_posix_unix_socket_permissions_and_non_socket_protection(monkeypatch: pytest.MonkeyPatch) -> None:
    # Use a short directory under /tmp so macOS 104-byte AF_UNIX sun_path limit is never exceeded.
    short_dir = Path(tempfile.mkdtemp(prefix="gw-", dir="/tmp"))
    try:
        os.chmod(short_dir, 0o750)
        token = secrets.token_urlsafe(24)
        app = mock_api.MockAPIApp()
        exec_fn = _make_in_memory_mock_executor(app)

        # Regular file at socket path must NOT be unlinked.
        fake_file = short_dir / "f.sock"
        fake_file.write_text("keep", encoding="utf-8")
        bad_cfg, allowlist = _mock_config(ipc_token=token, listen=f"unix:{fake_file}")
        srv_bad = gateway.GatewayServer(
            gateway.GatewayService(bad_cfg, http_executor=exec_fn, mock_allowlist=allowlist)
        )
        with pytest.raises(gateway.GatewayError) as exc_info:
            srv_bad.start()
        assert exc_info.value.reason == "policy"
        assert fake_file.read_text(encoding="utf-8") == "keep"

        # Real Unix socket gets 0o660 mode, serves client, and is cleaned up on stop.
        sock_path = short_dir / "g.sock"
        good_cfg, _ = _mock_config(ipc_token=token, listen=f"unix:{sock_path}")
        with gateway.GatewayServer(
            gateway.GatewayService(good_cfg, http_executor=exec_fn, mock_allowlist=allowlist)
        ) as gw_srv:
            st = os.lstat(sock_path)
            assert stat.S_ISSOCK(st.st_mode)
            assert stat.S_IMODE(st.st_mode) == 0o660
            client = gateway.GatewayClient(gw_srv.endpoint, ipc_token=token, expected_mode="mock")
            val, attempts = client.status(time.monotonic() + 5.0)
            assert val == "ok" and len(attempts) == 1
        assert not sock_path.exists()
        with monkeypatch.context() as mp:
            mp.setattr(socket.socket, "listen", Mock(side_effect=OSError()))
            with pytest.raises(OSError):
                gw_srv.start()
        assert not sock_path.exists()
    finally:
        shutil.rmtree(short_dir, ignore_errors=True)


@pytest.mark.skipif(
    os.environ.get("RUN_MOCK_INTEGRATION") != "1",
    reason="Loopback integration test enabled only when RUN_MOCK_INTEGRATION=1",
)
def test_gateway_mock_loopback_end_to_end_integration(tmp_path: Path) -> None:
    token = secrets.token_urlsafe(24)
    app = mock_api.MockAPIApp(status_indicator="minor")
    with mock_api.MockAPIServer(app, host="127.0.0.1", port=0) as mock_srv:
        _, mock_port = mock_srv.address
        cfg, allowlist = _mock_config(port=mock_port, ipc_token=token, listen="127.0.0.1:0")
        svc = gateway.GatewayService(cfg, mock_allowlist=allowlist)
        with gateway.GatewayServer(svc) as gw_srv:
            client = gateway.GatewayClient(gw_srv.endpoint, ipc_token=token, expected_mode="mock")

            status_val, s_attempts = client.status(time.monotonic() + 5.0)
            assert status_val == "degraded" and len(s_attempts) == 1

            completion, l_attempts = llm.request_plan(
                mock_api.DEMO_TASK,
                planner.build_prompt("a", planner.ALL_OPS),
                mock_api.DEFAULT_MOCK_MODEL,
                client.complete,
                time.monotonic() + 5.0,
            )
            plan = planner.parse_plan(completion.content, tmp_path, planner.ALL_OPS)
            assert plan.decision == "execute" and len(l_attempts) == 1

    # Verify real TCP GatewayServer returns immediate rate_limit to concurrent 2nd client.
    entered = threading.Event()
    release = threading.Event()

    def _slow_exec(**kwargs: Any) -> tuple[gateway.HTTPResult | None, dict[str, Any], str | None, bool, bool]:
        entered.set()
        release.wait(timeout=5.0)
        return (
            gateway.HTTPResult(
                status_code=200,
                headers=_make_headers([("Content-Type", "application/json")]),
                body=b'{"status":{"indicator":"none"}}',
            ),
            _make_attempt(1, status="ok", http_class="2xx", bytes_out=31),
            None,
            False,
            False,
        )

    cfg2, allow2 = _mock_config(ipc_token=token, listen="127.0.0.1:0")
    with gateway.GatewayServer(gateway.GatewayService(cfg2, http_executor=_slow_exec, mock_allowlist=allow2)) as gw2:
        c1 = gateway.GatewayClient(gw2.endpoint, ipc_token=token, expected_mode="mock")
        c2 = gateway.GatewayClient(gw2.endpoint, ipc_token=token, expected_mode="mock")
        res1: list[str] = []
        t1 = threading.Thread(target=lambda: res1.append(c1.status(time.monotonic() + 5.0)[0]), daemon=True)
        t1.start()
        assert entered.wait(timeout=2.0)
        with pytest.raises(gateway.GatewayError) as busy_err:
            c2.status(time.monotonic() + 2.0)
        release.set()
        t1.join(timeout=3.0)
        assert busy_err.value.reason == "rate_limit" and busy_err.value.attempts == []
        assert res1 == ["ok"]


def test_example_requires_replacing_ipc_token() -> None:
    example = Path(__file__).resolve().parents[1] / ".env.example"
    lines = example.read_text(encoding="utf-8").splitlines()
    token, = [line.partition("=")[2] for line in lines if line.startswith("GATEWAY_IPC_TOKEN=")]
    with pytest.raises(gateway.GatewayError) as err:
        gateway.validate_ipc_token(token)
    assert err.value.reason == "input"


@pytest.mark.parametrize("extra", [{"tool_calls": [{"id": "call"}]}, {"function_call": {"name": "call"}}])
def test_projection_rejects_native_calls(extra: dict) -> None:
    message = {"role": "assistant", "content": "{}", **extra}
    data = {"model": mock_api.DEFAULT_MOCK_MODEL, "choices": [{"message": message, "finish_reason": "stop"}]}
    reply = _request(_completion_service(json.dumps(data).encode()), "complete")
    assert reply["error_code"] == "schema" and reply["data"] is None
    assert len(reply["attempts"]) == 1


def test_completion_projection_and_model_audit(monkeypatch: pytest.MonkeyPatch) -> None:
    key = _live_config().api_key
    data = {
        "id": "id", "object": "chat.completion", "created": 123, "model": "other-model",
        "choices": [{"index": 0, "finish_reason": "stop",
                     "message": {"role": "assistant", "content": "{}"}}],
        "usage": {"prompt_tokens": 4, "completion_tokens": 2}, "error": None,
    }
    raw = json.loads(json.dumps(data))
    raw["provider"] = key
    raw["choices"][0]["debug"] = key
    raw["choices"][0]["message"]["reasoning"] = key
    raw["usage"]["extra"] = key
    svc = _completion_service(json.dumps(raw).encode())
    reply = _request(svc, "complete")
    assert reply["data"] == data
    assert key not in json.dumps(reply)

    conn = _MemoryRawSocket(on_frame=lambda frame: _dispatch_frame_to_service(svc, frame))
    monkeypatch.setattr(socket, "socket", lambda *args: conn)
    client = gateway.GatewayClient("127.0.0.1:18081", ipc_token=svc.config.ipc_token, expected_mode="live")
    with pytest.raises(llm.LLMError) as err:
        llm.request_plan("task", "system", "requested", client.complete, time.monotonic() + 5)
    assert err.value.reason == "schema"
    assert err.value.kind == "model_mismatch"
    assert err.value.usage["actual_model"] == "other-model"
    assert err.value.usage["input_tokens"] == 4

    raw["model"] = f"prefix-{key}-suffix"
    rejected = _request(_completion_service(json.dumps(raw).encode()), "complete")
    assert rejected["error_code"] == "schema" and len(rejected["attempts"]) == 1
    assert key not in json.dumps(rejected)


@pytest.mark.parametrize("field", ["model", "system", "task"])
@pytest.mark.parametrize("secret_name", ["ipc_token", "api_key"])
def test_active_secret_blocked_before_http(field: str, secret_name: str) -> None:
    cfg = _live_config()
    executor = Mock(side_effect=AssertionError("Unexpected HTTP request"))
    service = gateway.GatewayService(cfg, http_executor=executor)
    secret = getattr(cfg, secret_name)
    payload = _make_llm_request(**{field: f"prefix-{secret}-suffix"})
    reply = _request(service, "complete", payload=payload)
    assert reply["error_code"] == "policy" and reply["blocked"] is True
    assert reply["attempts"] == [] and secret not in json.dumps(reply)
    executor.assert_not_called()


@pytest.mark.parametrize("code", [401, 403])
def test_completion_auth_error_reaches_planner(monkeypatch: pytest.MonkeyPatch, code: int) -> None:
    cfg = _live_config()
    response = gateway.HTTPResult(code, _make_headers([]), b'{"model":"abc","usage":{"prompt_tokens":8}}')
    service = gateway.GatewayService(
        cfg, http_executor=lambda **kw: (response, _make_attempt(http_class="4xx"), None, False, False)
    )
    monkeypatch.setattr(socket, "socket", lambda *args: _MemoryRawSocket(
        on_frame=lambda frame: _dispatch_frame_to_service(service, frame)
    ))
    client = gateway.GatewayClient("127.0.0.1:18081", ipc_token=cfg.ipc_token, expected_mode="live")
    deadline = time.monotonic() + 5
    with pytest.raises(gateway.GatewayError) as direct:
        client.complete_checked(_make_llm_request(model="abc"), deadline)
    assert direct.value.auth_error is True and direct.value.reason == "upstream"
    with pytest.raises(llm.LLMError) as wrapped:
        llm.request_plan("task", "system", "abc", client.complete, deadline)
    err = wrapped.value
    assert (err.reason, err.kind, err.auth_error) == ("upstream", "auth_error", True)
    assert err.usage["input_tokens"] == 8 and err.attempts[0]["http_class"] == "4xx"
    assert err.__cause__ is None


@pytest.mark.parametrize("failure,reason", [
    ("projection", "schema"), ("encoding", "schema"), ("size", "limit"),
])
def test_completion_serialization_failure_preserves_attempt(failure: str, reason: str) -> None:
    if failure == "projection":
        body = b'{"choices":[{"message":{"tool_calls":[{}]}}]}'
    elif failure == "encoding":
        body = b'{"choices":[{"message":{"content":"\\ud800"}}]}'
    else:
        # Compact exponent notation expands to 1000000000.0 in the outgoing JSON.
        body = b'{"choices":[' + b",".join([b'{"index":1e9}'] * 9000) + b"]}"
        assert len(body) <= gateway.MAX_LLM_BODY_BYTES
        assert len(gateway._encode_ipc_payload(json.loads(body))) > gateway.MAX_IPC_RESPONSE_BYTES
    body = b'{"model":"abc","usage":{"prompt_tokens":17,"completion_tokens":3},' + body[1:]
    assert len(body) <= gateway.MAX_LLM_BODY_BYTES
    reply = _request(_completion_service(body), "complete", payload=_make_llm_request(model="abc"))
    assert reply["error_code"] == reason and reply["data"] is None
    assert reply["usage"] == {"actual_model": "abc", "input_tokens": 17, "output_tokens": 3, "provider_ms": None}
    attempt, = reply["attempts"]
    assert attempt["status"] == "error" and attempt["reason"] == reason
    assert attempt["bytes_out"] == len(body)
    assert len(gateway._encode_ipc_payload(reply)) < gateway.MAX_IPC_RESPONSE_BYTES


@pytest.mark.parametrize("bad", [b'"x":1,"x":2', b'"x":NaN', b'"x":Infinity', b'"x":-Infinity', b'"x":1e900'])
def test_strict_json_at_all_boundaries(bad: bytes) -> None:
    body = (b'{"status":{"indicator":"none",' + bad
            + b'},"model":"abc","usage":{"prompt_tokens":2},"error":{"code":"rate_limit"}}')
    with pytest.raises(gateway.GatewayError) as exc:
        gateway.normalize_status_body(body)
    assert exc.value.reason == "schema"
    reply = _request(_completion_service(body), "complete", payload=_make_llm_request(model="abc"))
    assert reply["error_code"] == "schema" and reply["usage"] is None
    assert gateway._extract_error_usage(body, expected_model="abc") is None
    assert gateway._classify_llm_error_json(body) == "upstream"
    sock = _MemoryRawSocket(struct.pack("!I", len(body)) + body)
    with pytest.raises(gateway.GatewayError) as exc:
        gateway._recv_ipc_frame(sock, time.monotonic() + 5, gateway.MAX_IPC_REQUEST_BYTES)
    assert exc.value.reason == "schema"


@pytest.mark.parametrize("code", [401, 403, 429, 502, 503, 504])
@pytest.mark.parametrize("reset", [False, True])
def test_interrupted_http_preserves_auth_or_retry_after(
    monkeypatch: pytest.MonkeyPatch, code: int, reset: bool
) -> None:
    auth = code in {401, 403}
    raw = f"HTTP/1.1 {code} Error\r\n".encode()
    raw += b"X-Partial: " if auth else b"Retry-After: 20\r\nContent-Length: 12\r\n\r\nab"
    sock = _MemoryRawSocket(raw)
    read = sock.recv_into

    def recv(buf, size):
        if sock._pos == len(raw) and reset:
            raise ConnectionResetError
        return read(buf, size)

    monkeypatch.setattr(sock, "recv_into", recv)
    create = Mock(return_value=sock)
    monkeypatch.setattr(socket, "socket", create)
    cfg, _ = _mock_config()
    svc = gateway.GatewayService(
        cfg, sleep_fn=lambda _: pytest.fail("Unexpected retry"),
        resolver=lambda *args: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 18080))],
    )
    reply = _request(svc)
    create.assert_called_once()
    assert reply["auth_error"] is auth
    assert reply["error_code"] == ("rate_limit" if code == 429 else "upstream")
    attempt, = reply["attempts"]
    assert attempt["http_class"] == ("4xx" if code < 500 else "5xx")
    assert attempt["bytes_out"] == (0 if auth else 2)
    assert attempt["truncated"] is (not auth)
    if auth:
        create.return_value = _MemoryRawSocket(raw)
        post = _request(svc, "complete")
        assert post["auth_error"] is True and post["error_code"] == "upstream"
        assert len(post["attempts"]) == 1 and create.call_count == 2


@pytest.mark.parametrize("tail", [b"X-Test: ", b"Content-Length: 2\r\n\r\nx"])
def test_auth_timeout_remains_timeout(monkeypatch: pytest.MonkeyPatch, tail: bytes) -> None:
    read = _MemoryRawSocket.recv_into

    def recv(self, buf, size):
        if self._pos == len(self._response):
            raise TimeoutError
        return read(self, buf, size)

    monkeypatch.setattr(_MemoryRawSocket, "recv_into", recv)
    res, attempt, err, _, retry, _ = _run_http_with_memory_response(monkeypatch, b"HTTP/1.1 401 Error\r\n" + tail)
    assert res is None and err == "timeout" and not retry
    assert attempt["http_class"] == "timeout"


def test_retry_after_imf_fixdate(monkeypatch: pytest.MonkeyPatch) -> None:
    now = datetime(2026, 12, 26, 12, tzinfo=timezone.utc)
    monkeypatch.setattr(gateway, "datetime", Mock(now=Mock(return_value=now)))
    headers = _make_headers([("Retry-After", "Sat, 26 Dec 2026 12:00:20 GMT")])
    assert gateway.parse_retry_after(headers) == (True, 20.0)


def test_post_cannot_continue_after_partial_send_deadline(monkeypatch: pytest.MonkeyPatch, clock: _Clock) -> None:
    send = _MemoryRawSocket.send

    def send_headers(self, data):
        head, body = bytes(data).split(b"\r\n\r\n", 1)
        assert body == b"{}" and self._timeout == 2.0
        clock.advance(2.0)
        return send(self, head + b"\r\n\r\n")

    monkeypatch.setattr(_MemoryRawSocket, "send", send_headers)
    _, att, reason, _, retry, sent = _run_http_with_memory_response(
        monkeypatch, b"", method="POST", body=b"{}", deadline=clock.now + 2
    )
    assert sent.endswith(b"Content-Length: 2\r\n\r\n")
    assert reason == "timeout" and att["http_class"] == "timeout" and not retry


def test_http_only_first_byte_waits_full_budget(clock: _Clock) -> None:
    raw = b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}"
    sock = _MemoryRawSocket(raw, clock=clock, first_byte_delay=7)
    result, count, _ = gateway._read_http_response(sock, clock.now + 30, 1024)
    assert result.body == b"{}" and count == 2
    assert sock._timeout == gateway.READ_TIMEOUT_S
    slow = _MemoryRawSocket(raw, clock=clock, chunk_size=1, chunk_delay=6)
    with pytest.raises(TimeoutError):
        gateway._read_http_response(slow, clock.now + 30, 1024)
    assert slow._pos == 1


@pytest.mark.parametrize("op,budget", [("status", 8.5), ("complete", 30.5)])
def test_ipc_deadline_capped(monkeypatch: pytest.MonkeyPatch, clock: _Clock, op: str, budget: float) -> None:
    sock = _MemoryRawSocket(clock=clock, first_byte_delay=55)
    monkeypatch.setattr(socket, "socket", lambda *args: sock)
    client = gateway.GatewayClient("127.0.0.1:18081", ipc_token=_live_config().ipc_token, expected_mode="live")
    start = clock.now
    with pytest.raises(gateway.GatewayError) as exc:
        client._call(op, {}, start + 60)
    assert exc.value.reason == "ipc_unknown"
    assert clock.now - start == budget
    assert json.loads(sock._sent_buf[4:])["timeout_ms"] == (budget - 0.5) * 1000


def test_ipc_request_limit_includes_envelope_before_socket(monkeypatch: pytest.MonkeyPatch) -> None:
    client = gateway.GatewayClient("127.0.0.1:18081", ipc_token=_live_config().ipc_token, expected_mode="live")
    request = _make_llm_request()
    monkeypatch.setattr(gateway, "MAX_IPC_REQUEST_BYTES", len(gateway._encode_ipc_payload(request)))
    create_socket = Mock(side_effect=AssertionError("Unexpected socket"))
    monkeypatch.setattr(socket, "socket", create_socket)
    with pytest.raises(gateway.GatewayError) as err:
        client.complete_checked(request, time.monotonic() + 5)
    assert err.value.reason == "limit"
    create_socket.assert_not_called()


@pytest.mark.parametrize("delay,expected_ms", [(1.0, 800), (1.75, 250), (2.0, None)])
def test_ipc_budget_after_connect(
    monkeypatch: pytest.MonkeyPatch, clock: _Clock, delay: float, expected_ms: int | None
) -> None:
    sock = _MemoryRawSocket(clock=clock)
    monkeypatch.setattr(sock, "connect", lambda addr: clock.advance(delay))
    monkeypatch.setattr(socket, "socket", lambda *args: sock)
    client = gateway.GatewayClient("127.0.0.1:18081", ipc_token=_live_config().ipc_token, expected_mode="live")
    with pytest.raises(gateway.GatewayError) as err:
        client.status(clock.now + 2)
    assert sock.closed
    if expected_ms is None:
        assert err.value.reason == "timeout" and not sock._sent_buf
    else:
        assert err.value.reason == "ipc_unknown"
        assert json.loads(sock._sent_buf[4:])["timeout_ms"] == expected_ms


def test_ipc_socket_creation_and_partial_send(monkeypatch: pytest.MonkeyPatch) -> None:
    client = gateway.GatewayClient("127.0.0.1:18081", ipc_token=_live_config().ipc_token, expected_mode="live")
    monkeypatch.setattr(socket, "socket", Mock(side_effect=OSError("private")))
    with pytest.raises(llm.LLMError) as exc:
        llm.request_plan("task", "system", "model", client.complete, time.monotonic() + 5)
    assert exc.value.reason == "upstream" and "private" not in str(exc.value)
    sock = Mock()
    sock.send.side_effect = [2, OSError()]
    monkeypatch.setattr(socket, "socket", Mock(return_value=sock))
    with pytest.raises(gateway.GatewayError) as exc:
        client.status(time.monotonic() + 5)
    assert exc.value.reason == "ipc_unknown" and sock.send.call_count == 2
    sock.close.assert_called_once()


@pytest.mark.parametrize("flag,status,reason", [
    (True, "ok", None), (0, "ok", None), (False, "error", "upstream"), (False, "ok", "timeout"),
])
def test_inconsistent_ipc_success(monkeypatch: pytest.MonkeyPatch, flag, status, reason) -> None:
    attempt = _make_attempt(status=status, reason=reason)

    def inconsistent(raw: bytes) -> bytes:
        reply = {
            "request_id": json.loads(raw[4:])["request_id"], "ok": True, "blocked": False,
            "auth_error": flag, "attempts": [attempt], "usage": None, "data": {"status": "ok"}, "error_code": None,
        }
        encoded = json.dumps(reply).encode()
        return struct.pack("!I", len(encoded)) + encoded

    monkeypatch.setattr(socket, "socket", lambda *args: _MemoryRawSocket(on_frame=inconsistent))
    client = gateway.GatewayClient("127.0.0.1:18081", ipc_token=_live_config().ipc_token, expected_mode="live")
    with pytest.raises(gateway.GatewayError) as exc:
        client.status(time.monotonic() + 5)
    assert exc.value.reason == "ipc_unknown"
    if isinstance(flag, bool):
        assert exc.value.attempts == [attempt]


def test_get_and_completion_rate_windows(clock: _Clock) -> None:
    app = mock_api.MockAPIApp()
    execute = _make_in_memory_mock_executor(app)
    calls = []

    def retry(**kw):
        calls.append(kw["method"])
        if kw["method"] == "GET" and len(calls) % 2:
            return gateway.HTTPResult(503, _make_headers([]), b""), _make_attempt(http_class="5xx"), None, False, False
        return execute(**kw)

    cfg, _ = _mock_config()
    svc = gateway.GatewayService(cfg, http_executor=retry, sleep_fn=lambda _: None)
    for _ in range(15):
        reply = _request(svc)
        assert reply["ok"] and len(reply["attempts"]) == 2
    rejected = _request(svc)
    assert rejected["error_code"] == "rate_limit" and rejected["attempts"] == []
    assert calls == ["GET"] * 30

    for _ in range(10):
        assert _request(svc, "complete")["ok"]
    assert _request(svc, "complete")["error_code"] == "rate_limit"
    assert app.llm_calls == 10
    clock.advance(59)
    assert _request(svc)["error_code"] == _request(svc, "complete")["error_code"] == "rate_limit"
    clock.advance(1)
    assert _request(svc)["ok"] and _request(svc, "complete")["ok"]
    assert calls.count("GET") == 32 and app.llm_calls == 11


def test_retry_denied_at_last_get_preserves_first_attempt() -> None:
    cfg, _ = _mock_config()
    app = mock_api.MockAPIApp(scenario="http_429")
    svc = gateway.GatewayService(cfg, http_executor=_make_in_memory_mock_executor(app), sleep_fn=lambda _: None)
    for _ in range(29):
        assert svc._status_limiter.try_acquire()
    reply = _request(svc)
    assert reply["error_code"] == "rate_limit" and not reply["blocked"]
    assert app.status_calls == 1 and len(reply["attempts"]) == 1
    assert reply["attempts"][0]["http_class"] == "4xx"


@pytest.mark.parametrize("start", [
    b"HTTP/1.1 099 Bad\r\n", b"HTTP/1.1 100 Continue\r\n", b"HTTP/1.0 600 Bad\r\n",
    b"HTTP/1.1 200 OK\r\nX-Header: a\r\n folded\r\n",
    b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nContent-Length: 1\r\n",
])
def test_rejects_malformed_http_headers(monkeypatch: pytest.MonkeyPatch, start: bytes) -> None:
    assert _run_http_with_memory_response(monkeypatch, start + b"\r\n")[2] == "schema"


def test_status_line_limit_and_no_compressed_body_read() -> None:
    line = b"HTTP/1.1 200 ".ljust(2047) + b"\r\n\r\n"
    with pytest.raises(gateway.GatewayError) as err:
        gateway._read_http_response(_MemoryRawSocket(line), time.monotonic() + 5, 1024)
    assert err.value.reason == "limit"
    headers = b"HTTP/1.1 200 OK\r\nContent-Encoding: gzip\r\n\r\n"
    sock = _MemoryRawSocket(headers + b"unread")
    with pytest.raises(gateway.GatewayError) as err:
        gateway._read_http_response(sock, time.monotonic() + 5, 1024)
    assert err.value.reason == "schema" and sock._pos == len(headers)


@pytest.mark.parametrize("size", [b"0x5", b"+5", b"1_0"])
def test_chunk_size_must_be_hex_digits(monkeypatch: pytest.MonkeyPatch, size: bytes) -> None:
    raw = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n" + size + b"\r\n"
    assert _run_http_with_memory_response(monkeypatch, raw)[2] == "schema"


@pytest.mark.parametrize("values,valid", [
    (["application/json", "application/json"], False), (["bad+json"], False),
    (["app/bad syntax+json"], False), (["app/a/b+json"], False),
    (["Application/problem+json; charset=UTF-8"], True),
])
def test_json_media_type(values: list[str], valid: bool) -> None:
    assert gateway._is_json_content_type(_make_headers([("Content-Type", v) for v in values])) is valid


def test_huge_timeout_rejected_before_io() -> None:
    cfg, _ = _mock_config()
    svc = gateway.GatewayService(cfg, http_executor=lambda **kw: pytest.fail("unexpected request"))
    for timeout in (600001, 10**500):
        reply = _request(svc, timeout_ms=timeout)
        assert reply["error_code"] == "input" and reply["attempts"] == []


def test_unsigned_peer_credentials_and_linux_only(monkeypatch: pytest.MonkeyPatch) -> None:
    env = {
        "GATEWAY_LISTEN": "unix:/tmp/test.sock", "GATEWAY_IPC_TOKEN": "test-token-0123456789",
        "LLM_API_URL": "http://127.0.0.1:18080/v1/chat/completions",
        "STATUS_API_URL": "http://127.0.0.1:18080/status",
        "GATEWAY_ALLOWED_PEER_UID": str(2**32),
    }
    with pytest.raises(gateway.GatewayError):
        gateway.load_gateway_config_from_env(env)
    env["GATEWAY_ALLOWED_PEER_UID"] = str(0xFFFFFFFF)
    cfg = gateway.load_gateway_config_from_env(env)
    conn = Mock()
    conn.getsockopt.return_value = struct.pack("iII", 234, 0xFFFFFFFF, 0x80000000)
    monkeypatch.setattr(socket, "SO_PEERCRED", 17, raising=False)
    monkeypatch.setattr(sys, "platform", "linux")
    assert gateway._check_peer_uid(conn, cfg.allowed_peer_uid)
    assert not gateway._check_peer_uid(conn, 7)
    monkeypatch.setattr(sys, "platform", "darwin")
    assert not gateway._check_peer_uid(conn, cfg.allowed_peer_uid)
    with pytest.raises(gateway.GatewayError) as err:
        gateway.GatewayServer(gateway.GatewayService(cfg))
    assert err.value.reason == "input"


def test_gateway_tcp_socket_options(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg, _ = _mock_config()
    server = gateway.GatewayServer(gateway.GatewayService(cfg))
    sock = Mock()
    monkeypatch.setattr(socket, "socket", Mock(return_value=sock))
    server._bind_tcp_socket(("127.0.0.1", 0))
    if os.name == "nt" and not hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
        sock.setsockopt.assert_not_called()
    else:
        option = socket.SO_EXCLUSIVEADDRUSE if os.name == "nt" else socket.SO_REUSEADDR
        sock.setsockopt.assert_called_once_with(socket.SOL_SOCKET, option, 1)


@pytest.mark.skipif(os.environ.get("RUN_MOCK_INTEGRATION") != "1", reason="Requires RUN_MOCK_INTEGRATION=1")
def test_gateway_stops_partial_ipc_read_and_restarts(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg, _ = _mock_config()
    svc = gateway.GatewayService(cfg, http_executor=_make_in_memory_mock_executor(mock_api.MockAPIApp()))
    server = gateway.GatewayServer(svc)
    reading = threading.Event()
    recv = gateway._recv_ipc_frame

    def observed_read(*args, **kwargs):
        reading.set()
        return recv(*args, **kwargs)

    monkeypatch.setattr(gateway, "_recv_ipc_frame", observed_read)
    monkeypatch.setattr(gateway, "READ_TIMEOUT_S", 60)
    with server:
        host, port = server.endpoint.split(":")
        with socket.create_connection((host, int(port)), timeout=3) as sock:
            sock.sendall(b"\x00")
            assert reading.wait(3)
            server.stop()
            assert not server._workers and not server._active_conns
    with server:
        client = gateway.GatewayClient(server.endpoint, ipc_token=cfg.ipc_token, expected_mode="mock")
        assert client.status(time.monotonic() + 5)[0] == "ok"

import collections
import email.parser
import email.policy
import email.utils
import hmac
import http.client
import ipaddress
import json
import math
import os
import re
import socket
import ssl
import stat
import struct
import sys
import threading
import time
import urllib.parse
import uuid
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Literal

from llm import (
    DEFAULT_MAX_COMPLETION_TOKENS,
    DEFAULT_TEMPERATURE,
    LLMError,
    MAX_SYSTEM_BYTES,
    MAX_TASK_BYTES,
)
from metrics import (
    ALLOWED_CALL_TERMINAL_STATUSES,
    ALLOWED_HTTP_CLASSES,
    ALLOWED_REASONS,
    utc_now,
)

MAX_IPC_REQUEST_BYTES = 32 * 1024
MAX_IPC_RESPONSE_BYTES = 160 * 1024
MAX_HTTP_HEADERS_BYTES = 16 * 1024
MAX_HTTP_HEADERS_COUNT = 100
MAX_HTTP_STATUS_LINE_BYTES = 2048
MAX_CHUNK_LINE_BYTES = 256
MAX_TRAILERS_BYTES = 4096
MAX_LLM_BODY_BYTES = 128 * 1024
MAX_STATUS_BODY_BYTES = 8 * 1024

LLM_TOTAL_TIMEOUT_S = 30.0
STATUS_TOTAL_TIMEOUT_S = 8.0
CONNECT_TIMEOUT_S = 3.0
READ_TIMEOUT_S = 5.0
GET_RETRY_DELAY_S = 0.250
MAX_RETRY_AFTER_S = 30.0

RATE_LIMIT_LLM_PER_MIN = 10
RATE_LIMIT_STATUS_PER_MIN = 30
RATE_WINDOW_S = 60.0

ALLOWED_GATEWAY_MODES = frozenset({"mock", "live"})
STATUS_INDICATOR_MAP: dict[str, str] = {
    "none": "ok",
    "minor": "degraded",
    "major": "degraded",
    "critical": "down",
}
ALLOWED_NORMALIZED_STATUSES = frozenset({"ok", "degraded", "down"})
RETRYABLE_GET_STATUSES = frozenset({429, 502, 503, 504})

DEFAULT_LIVE_LLM_ALLOWLIST: frozenset[tuple[str, str, int, str]] = frozenset({
    ("https", "api.groq.com", 443, "/openai/v1/chat/completions"),
    ("https", "openrouter.ai", 443, "/api/v1/chat/completions"),
    ("https", "api.cerebras.ai", 443, "/v1/chat/completions"),
    ("https", "api.openai.com", 443, "/v1/chat/completions"),
})
DEFAULT_LIVE_STATUS_ALLOWLIST: frozenset[tuple[str, str, int, str]] = frozenset({
    ("https", "www.githubstatus.com", 443, "/api/v2/status.json"),
})
DEFAULT_MOCK_LLM_ALLOWLIST: frozenset[tuple[str, str, int, str]] = frozenset({
    ("http", "127.0.0.1", 18080, "/v1/chat/completions"),
    ("http", "mock_api", 18080, "/v1/chat/completions"),
})
DEFAULT_MOCK_STATUS_ALLOWLIST: frozenset[tuple[str, str, int, str]] = frozenset({
    ("http", "127.0.0.1", 18080, "/status"),
    ("http", "mock_api", 18080, "/status"),
})

_DENIED_IPV4_NETS = (
    ipaddress.IPv4Network("0.0.0.0/8"),
    ipaddress.IPv4Network("10.0.0.0/8"),
    ipaddress.IPv4Network("100.64.0.0/10"),
    ipaddress.IPv4Network("127.0.0.0/8"),
    ipaddress.IPv4Network("168.63.129.16/32"),
    ipaddress.IPv4Network("169.254.0.0/16"),
    ipaddress.IPv4Network("172.16.0.0/12"),
    ipaddress.IPv4Network("192.0.0.0/24"),
    ipaddress.IPv4Network("192.0.2.0/24"),
    ipaddress.IPv4Network("192.168.0.0/16"),
    ipaddress.IPv4Network("198.18.0.0/15"),
    ipaddress.IPv4Network("198.51.100.0/24"),
    ipaddress.IPv4Network("203.0.113.0/24"),
    ipaddress.IPv4Network("224.0.0.0/4"),
    ipaddress.IPv4Network("240.0.0.0/4"),
)

_DENIED_IPV6_NETS = (
    ipaddress.IPv6Network("::/128"),
    ipaddress.IPv6Network("::1/128"),
    ipaddress.IPv6Network("64:ff9b::/96"),
    ipaddress.IPv6Network("64:ff9b:1::/48"),
    ipaddress.IPv6Network("100::/64"),
    ipaddress.IPv6Network("2001::/23"),
    ipaddress.IPv6Network("2001:db8::/32"),
    ipaddress.IPv6Network("2002::/16"),
    ipaddress.IPv6Network("3fff::/20"),
    ipaddress.IPv6Network("3ffe::/16"),
    ipaddress.IPv6Network("fc00::/7"),
    ipaddress.IPv6Network("fe80::/10"),
    ipaddress.IPv6Network("ff00::/8"),
)

_HEADER_NAME_RE = re.compile(rb"^[!#$%&'*+\-.^_`|~0-9A-Za-z]+$")
_STATUS_LINE_RE = re.compile(rb"^HTTP/1\.[01] ([1-5][0-9]{2})(?: [^\r\n]*)?$")
_CONTENT_LENGTH_RE = re.compile(r"^[0-9]{1,12}$")
_RETRY_AFTER_INT_RE = re.compile(r"^[0-9]{1,7}$")
_IMF_FIXDATE_RE = re.compile(
    r"^(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun), "
    r"[0-3][0-9] (?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec) "
    r"[0-9]{4} [0-2][0-9]:[0-5][0-9]:[0-5][0-9] GMT$"
)
_MODEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}$")
_UTC_ISO_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?Z$")
_MAX_SQLITE_INT = (1 << 63) - 1

_SAFE_ERROR_MESSAGES: dict[str, str] = {
    "policy": "Request blocked by gateway security policy",
    "input": "Invalid gateway request",
    "schema": "Invalid upstream or IPC response format",
    "timeout": "Gateway request timed out",
    "limit": "Gateway size limit exceeded",
    "upstream": "Upstream service returned an error",
    "rate_limit": "Rate limit exceeded",
    "context_limit": "Request exceeded model context limit",
    "ipc_unknown": "Gateway IPC state is unknown",
    "internal": "Internal gateway error",
    "io": "Gateway I/O error",
}

_RU_CLI_ERROR_MESSAGES: dict[str, str] = {
    "policy": "Запрос или конфигурация отклонены политикой безопасности шлюза",
    "input": "Некорректные параметры запуска или окружения шлюза",
    "io": "Ошибка ввода-вывода при запуске слушателя шлюза",
    "schema": "Некорректный формат данных шлюза",
    "limit": "Превышен допустимый лимит размера",
    "timeout": "Превышено время ожидания",
    "upstream": "Ошибка внешнего сервиса",
    "rate_limit": "Превышен лимит частоты запросов",
    "context_limit": "Превышен лимит контекста модели",
    "ipc_unknown": "Неопределённое состояние IPC",
    "internal": "Внутренняя ошибка шлюза",
}

_COMPLETE_REQUEST_KEYS = frozenset({
    "model",
    "messages",
    "n",
    "stream",
    "temperature",
    "max_completion_tokens",
})
_IPC_REQUEST_KEYS = frozenset({
    "op",
    "request_id",
    "expected_mode",
    "timeout_ms",
    "ipc_token",
    "payload",
})
_IPC_RESPONSE_KEYS = frozenset({
    "request_id",
    "ok",
    "data",
    "error_code",
    "blocked",
    "auth_error",
    "attempts",
    "usage",
})


class GatewayError(Exception):
    def __init__(
        self,
        reason: str,
        message: str | None = None,
        *,
        blocked: bool = False,
        auth_error: bool = False,
        attempts: list[dict[str, Any]] | None = None,
        usage: dict[str, Any] | None = None,
    ) -> None:
        if reason not in ALLOWED_REASONS:
            raise ValueError(f"Unsupported GatewayError reason: {reason}")
        safe_msg = message if message is not None else _SAFE_ERROR_MESSAGES.get(reason, "Gateway error")
        super().__init__(safe_msg)
        self.reason = reason
        self.blocked = bool(blocked)
        self.auth_error = auth_error
        self.attempts: list[dict[str, Any]] = list(attempts) if attempts else []
        self.usage: dict[str, Any] | None = dict(usage) if (usage is not None and self.attempts) else None


@dataclass(frozen=True)
class ParsedEndpoint:
    scheme: str
    host: str
    port: int
    path: str

    def host_header(self) -> str:
        default_port = 443 if self.scheme == "https" else 80
        if self.port == default_port:
            return self.host
        return f"{self.host}:{self.port}"


@dataclass(frozen=True)
class HTTPResult:
    status_code: int
    headers: email.message.Message
    body: bytes
    interrupted: bool = False


@dataclass(frozen=True)
class GatewayConfig:
    mode: Literal["mock", "live"]
    listen: str
    ipc_token: str = field(repr=False)
    llm_endpoint: ParsedEndpoint
    status_endpoint: ParsedEndpoint
    api_key: str | None = field(default=None, repr=False)
    allowed_peer_uid: int | None = None


def validate_api_key(raw: Any) -> str:
    if not isinstance(raw, str) or not raw or len(raw) > 512:
        raise GatewayError("input", "LLM_API_KEY must be a non-empty printable ASCII string")
    for ch in raw:
        code = ord(ch)
        if code < 0x21 or code > 0x7E:
            raise GatewayError("input", "LLM_API_KEY contains whitespace or disallowed characters")
    return raw


def validate_ipc_token(raw: Any) -> str:
    if not isinstance(raw, str) or len(raw) < 16 or len(raw) > 256:
        raise GatewayError("input", "IPC token must be 16 to 256 printable ASCII characters")
    for ch in raw:
        code = ord(ch)
        if code < 0x21 or code > 0x7E:
            raise GatewayError("input", "IPC token contains whitespace or disallowed characters")
    return raw


def parse_and_validate_url(
    raw_url: Any,
    *,
    allowlist: frozenset[tuple[str, str, int, str]] | None,
    require_https: bool,
) -> ParsedEndpoint:
    if not isinstance(raw_url, str) or not raw_url or len(raw_url) > 512:
        raise GatewayError("policy", "Endpoint URL must be a non-empty ASCII string", blocked=True)

    # Check raw URL before urlsplit() because CPython strips some control chars and parses \@ via rpartition('@').
    for ch in raw_url:
        code = ord(ch)
        if code <= 0x20 or code >= 0x7F:
            raise GatewayError("policy", "Endpoint URL contains whitespace or non-ASCII characters", blocked=True)
    if "\\" in raw_url or "@" in raw_url or "?" in raw_url or "#" in raw_url:
        raise GatewayError("policy", "Endpoint URL contains forbidden syntax", blocked=True)

    try:
        split = urllib.parse.urlsplit(raw_url)
    except ValueError:
        raise GatewayError("policy", "Endpoint URL could not be parsed", blocked=True) from None
    if split.username is not None or split.password is not None:
        raise GatewayError("policy", "Endpoint URL must not contain userinfo", blocked=True)
    if split.query or split.fragment:
        raise GatewayError("policy", "Endpoint URL must not contain query or fragment", blocked=True)

    scheme = split.scheme.lower()
    if require_https:
        if scheme != "https":
            raise GatewayError("policy", "Live endpoint must use HTTPS", blocked=True)
    else:
        if scheme not in {"http", "https"}:
            raise GatewayError("policy", "Endpoint scheme must be http or https", blocked=True)

    raw_host = split.hostname
    if not raw_host:
        raise GatewayError("policy", "Endpoint URL must include a host", blocked=True)
    host = raw_host.lower()
    if host.endswith("."):
        raise GatewayError("policy", "Endpoint host must not have a trailing dot", blocked=True)

    try:
        parsed_port = split.port
    except ValueError:
        raise GatewayError("policy", "Endpoint URL has invalid port", blocked=True) from None

    port = parsed_port if parsed_port is not None else (443 if scheme == "https" else 80)
    if require_https and port != 443:
        raise GatewayError("policy", "Live endpoint must use port 443", blocked=True)
    if port < 1 or port > 65535:
        raise GatewayError("policy", "Endpoint port out of range", blocked=True)

    path = split.path
    if not path or not path.startswith("/"):
        raise GatewayError("policy", "Endpoint URL must have an explicit path", blocked=True)

    if allowlist is not None and (scheme, host, port, path) not in allowlist:
        raise GatewayError("policy", "Endpoint is not in the static allowlist", blocked=True)

    return ParsedEndpoint(scheme=scheme, host=host, port=port, path=path)


def _check_ipv4_public(ip: ipaddress.IPv4Address) -> bool:
    if (
        not ip.is_global
        or ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    ):
        return False
    return not any(ip in net for net in _DENIED_IPV4_NETS)


def is_public_ip(
    addr: str,
    sockaddr: tuple[Any, ...] | None = None,
    family: int | None = None,
) -> bool:
    if not isinstance(addr, str) or not addr or "%" in addr:
        return False
    if family == socket.AF_INET6 and sockaddr is not None and len(sockaddr) >= 4:
        if sockaddr[3] != 0:
            return False
    try:
        ip = ipaddress.ip_address(addr)
    except ValueError:
        return False
    if getattr(ip, "scope_id", None) is not None:
        return False

    if isinstance(ip, ipaddress.IPv4Address):
        return _check_ipv4_public(ip)

    if ip.ipv4_mapped is not None:
        return _check_ipv4_public(ip.ipv4_mapped)

    if (
        not ip.is_global
        or ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    ):
        return False
    return not any(ip in net for net in _DENIED_IPV6_NETS)


def resolve_and_validate_targets(
    host: str,
    port: int,
    *,
    allow_private: bool,
    resolver: Callable[..., list[Any]] = socket.getaddrinfo,
) -> list[tuple[int, int, tuple[Any, ...]]]:
    try:
        records = resolver(host, port, 0, socket.SOCK_STREAM)
    except OSError:
        raise GatewayError("upstream", "DNS resolution failed") from None

    if not records:
        raise GatewayError("policy", "DNS returned no usable addresses", blocked=True)

    validated: list[tuple[int, int, tuple[Any, ...]]] = []
    for entry in records:
        if not isinstance(entry, tuple) or len(entry) < 5:
            raise GatewayError("policy", "Malformed DNS record", blocked=True)
        family, _socktype, proto, _canonname, sockaddr = entry[:5]
        if family not in {socket.AF_INET, socket.AF_INET6}:
            continue
        if not isinstance(sockaddr, tuple) or len(sockaddr) < 2:
            raise GatewayError("policy", "Malformed socket address", blocked=True)
        addr = sockaddr[0]
        if not allow_private and not is_public_ip(addr, sockaddr, family):
            raise GatewayError("policy", "Target resolved to a disallowed IP address", blocked=True)
        validated.append((family, proto, sockaddr))

    if not validated:
        raise GatewayError("policy", "DNS returned no IPv4 or IPv6 addresses", blocked=True)
    return validated


def _create_strict_ssl_context() -> ssl.SSLContext:
    os.environ.pop("SSLKEYLOGFILE", None)
    ctx = ssl.create_default_context()
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.check_hostname = True
    ctx.verify_mode = ssl.CERT_REQUIRED
    return ctx


class PinnedHTTPSConnection(http.client.HTTPSConnection):
    """HTTPSConnection pinned to pre-validated (family, proto, sockaddr) targets."""

    def __init__(
        self,
        host: str,
        port: int,
        *,
        pinned_targets: list[tuple[int, int, tuple[Any, ...]]],
        connect_deadline: float,
        context: ssl.SSLContext,
    ) -> None:
        super().__init__(host=host, port=port, timeout=CONNECT_TIMEOUT_S, context=context)
        self._pinned_targets = list(pinned_targets)
        self._connect_deadline = connect_deadline

    def set_tunnel(self, host: str, port: int | None = None, headers: dict[str, str] | None = None) -> None:
        del host, port, headers
        raise GatewayError("policy", "HTTP tunneling is forbidden", blocked=True)

    def connect(self) -> None:
        if self._tunnel_host is not None:
            raise GatewayError("policy", "HTTP tunneling is forbidden", blocked=True)
        if not self._pinned_targets:
            raise GatewayError("policy", "No validated targets available", blocked=True)

        last_err: OSError | None = None
        for family, proto, sockaddr in self._pinned_targets:
            remaining = self._connect_deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Connect deadline expired")
            raw_sock = socket.socket(family, socket.SOCK_STREAM, proto)
            try:
                raw_sock.settimeout(min(CONNECT_TIMEOUT_S, remaining))
                raw_sock.connect(sockaddr)
                remaining_tls = self._connect_deadline - time.monotonic()
                if remaining_tls <= 0:
                    raw_sock.close()
                    raise TimeoutError("TLS handshake deadline expired")
                raw_sock.settimeout(min(CONNECT_TIMEOUT_S, remaining_tls))
                tls_sock = self._context.wrap_socket(raw_sock, server_hostname=self.host)
                self.sock = tls_sock
                return
            except ssl.SSLError:
                raw_sock.close()
                raise
            except TimeoutError:
                raw_sock.close()
                raise
            except OSError as err:
                raw_sock.close()
                last_err = err
                continue

        if last_err is not None:
            raise last_err
        raise OSError("Unable to connect to any validated address")


class PinnedHTTPConnection(http.client.HTTPConnection):
    """HTTPConnection pinned to pre-validated mock targets only."""

    def __init__(
        self,
        host: str,
        port: int,
        *,
        pinned_targets: list[tuple[int, int, tuple[Any, ...]]],
        connect_deadline: float,
    ) -> None:
        super().__init__(host=host, port=port, timeout=CONNECT_TIMEOUT_S)
        self._pinned_targets = list(pinned_targets)
        self._connect_deadline = connect_deadline

    def set_tunnel(self, host: str, port: int | None = None, headers: dict[str, str] | None = None) -> None:
        del host, port, headers
        raise GatewayError("policy", "HTTP tunneling is forbidden", blocked=True)

    def connect(self) -> None:
        if self._tunnel_host is not None:
            raise GatewayError("policy", "HTTP tunneling is forbidden", blocked=True)
        if not self._pinned_targets:
            raise GatewayError("policy", "No validated targets available", blocked=True)

        last_err: OSError | None = None
        for family, proto, sockaddr in self._pinned_targets:
            remaining = self._connect_deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Connect deadline expired")
            raw_sock = socket.socket(family, socket.SOCK_STREAM, proto)
            try:
                raw_sock.settimeout(min(CONNECT_TIMEOUT_S, remaining))
                raw_sock.connect(sockaddr)
                self.sock = raw_sock
                return
            except TimeoutError:
                raw_sock.close()
                raise
            except OSError as err:
                raw_sock.close()
                last_err = err
                continue

        if last_err is not None:
            raise last_err
        raise OSError("Unable to connect to mock address")


class _BoundedSocketReader:
    """Reads directly from a socket enforcing strict per-step and total monotonic deadlines."""

    def __init__(
        self,
        sock: socket.socket,
        deadline: float,
        *,
        wait_full_deadline: bool = False,
    ) -> None:
        self._sock = sock
        self._deadline = deadline
        self._wait_full_deadline = wait_full_deadline
        self.body_bytes = 0

    def _next_timeout(self) -> float:
        remaining = self._deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Read deadline expired")
        if self._wait_full_deadline:
            return remaining
        return min(READ_TIMEOUT_S, remaining)

    def recv_some(self, max_bytes: int) -> bytes:
        timeout = self._next_timeout()
        self._sock.settimeout(timeout)
        buf = bytearray(max_bytes)
        view = memoryview(buf)
        n = self._sock.recv_into(view, max_bytes)
        if time.monotonic() > self._deadline:
            raise TimeoutError("Read deadline expired")
        return bytes(view[:n])

    def recv_body(self, max_bytes: int) -> bytes:
        part = self.recv_some(max_bytes)
        self.body_bytes += len(part)
        return part

    def recv_exact(self, count: int) -> bytes:
        chunks: list[bytes] = []
        remaining_bytes = count
        while remaining_bytes > 0:
            part = self.recv_some(min(4096, remaining_bytes))
            if not part:
                raise EOFError("Unexpected EOF while reading response")
            chunks.append(part)
            remaining_bytes -= len(part)
        return b"".join(chunks)

    def read_line_crlf(self, max_len: int) -> bytes:
        buf = bytearray()
        while True:
            ch = self.recv_some(1)
            if not ch:
                raise EOFError("Unexpected EOF before CRLF")
            buf.append(ch[0])
            if len(buf) > max_len:
                raise GatewayError("limit", "HTTP line exceeds maximum length")
            if ch == b"\n":
                if len(buf) < 2 or buf[-2] != 0x0D:
                    raise GatewayError("schema", "Malformed HTTP line ending")
                return bytes(buf)


def _get_ascii_header_values(headers: email.message.Message, name: str) -> list[str]:
    raw_values = headers.get_all(name, [])
    result: list[str] = []
    for item in raw_values:
        if not isinstance(item, str) or not item.isascii():
            raise GatewayError("schema", f"Non-ASCII or malformed {name} header")
        result.append(item)
    return result


def _read_http_response(
    sock: socket.socket,
    deadline: float,
    max_body_bytes: int,
) -> tuple[HTTPResult, int, bool]:
    first = _BoundedSocketReader(sock, deadline, wait_full_deadline=True).recv_exact(1)
    reader = _BoundedSocketReader(sock, deadline)
    status_line = first + reader.read_line_crlf(MAX_HTTP_STATUS_LINE_BYTES - 1)
    status_match = _STATUS_LINE_RE.match(status_line[:-2])
    if status_match is None:
        raise GatewayError("schema", "Invalid HTTP status line")
    status_code = int(status_match.group(1))
    if 100 <= status_code < 200:
        raise GatewayError("schema", "Unexpected 1xx HTTP response")

    headers = email.message.Message()
    try:
        headers = _read_http_headers(reader, len(status_line))
    except TimeoutError:
        raise
    except (EOFError, OSError):
        if status_code in {401, 403}:
            return HTTPResult(status_code, headers, b"", interrupted=True), 0, False
        raise

    # Reject redirects before reading any response body.
    if 300 <= status_code < 400:
        return HTTPResult(status_code=status_code, headers=headers, body=b""), 0, False

    ce_values = _get_ascii_header_values(headers, "Content-Encoding")
    if len(ce_values) > 1:
        raise GatewayError("schema", "Duplicate Content-Encoding headers are not allowed")
    if len(ce_values) == 1 and ce_values[0].strip().lower() != "identity":
        raise GatewayError("schema", "Compressed HTTP responses are not allowed")

    te_values = _get_ascii_header_values(headers, "Transfer-Encoding")
    cl_values = _get_ascii_header_values(headers, "Content-Length")
    if te_values and cl_values:
        raise GatewayError("schema", "Response contains both Transfer-Encoding and Content-Length")
    if len(te_values) > 1:
        raise GatewayError("schema", "Multiple Transfer-Encoding headers are not allowed")
    if len(cl_values) > 1:
        raise GatewayError("schema", "Duplicate Content-Length headers are not allowed")

    is_chunked = False
    if te_values:
        if te_values[0].strip().lower() != "chunked":
            raise GatewayError("schema", "Unsupported Transfer-Encoding")
        is_chunked = True

    try:
        if is_chunked:
            body, bytes_read, truncated = _read_chunked_body(reader, max_body_bytes)
        elif cl_values:
            cl_raw = cl_values[0].strip()
            if not _CONTENT_LENGTH_RE.fullmatch(cl_raw):
                raise GatewayError("schema", "Invalid Content-Length header")
            expected_len = int(cl_raw)
            if expected_len > max_body_bytes:
                return HTTPResult(status_code=status_code, headers=headers, body=b""), 0, True
            body, bytes_read, truncated = _read_fixed_body(reader, expected_len)
        else:
            body, bytes_read, truncated = _read_until_eof_body(reader, max_body_bytes)
    except TimeoutError:
        raise
    except (EOFError, OSError):
        if status_code in {401, 403} or status_code in RETRYABLE_GET_STATUSES:
            count = reader.body_bytes
            return HTTPResult(status_code, headers, b"", interrupted=True), count, count > 0
        raise

    return HTTPResult(status_code=status_code, headers=headers, body=body), bytes_read, truncated


def _read_http_headers(reader: _BoundedSocketReader, header_bytes: int) -> email.message.Message:
    header_lines: list[bytes] = []
    if header_bytes > MAX_HTTP_HEADERS_BYTES:
        raise GatewayError("limit", "HTTP headers exceed 16 KiB limit")

    while True:
        remaining_header_budget = MAX_HTTP_HEADERS_BYTES - header_bytes
        if remaining_header_budget < 2:
            raise GatewayError("limit", "HTTP headers exceed 16 KiB limit")
        line = reader.read_line_crlf(remaining_header_budget)
        header_bytes += len(line)
        if line == b"\r\n":
            break
        if len(header_lines) >= MAX_HTTP_HEADERS_COUNT:
            raise GatewayError("limit", "HTTP response exceeds 100 headers")
        if line[0] in (0x20, 0x09):
            raise GatewayError("schema", "Folded HTTP headers are not allowed")
        if b"\x00" in line or b":" not in line:
            raise GatewayError("schema", "Malformed HTTP header line")
        name_bytes = line.split(b":", 1)[0]
        if not _HEADER_NAME_RE.match(name_bytes):
            raise GatewayError("schema", "Invalid HTTP header name")
        header_lines.append(line)

    raw_headers = b"".join(header_lines)
    headers = email.parser.BytesHeaderParser(policy=email.policy.compat32).parsebytes(raw_headers)
    if headers.defects:
        raise GatewayError("schema", "Malformed HTTP header block")
    return headers


def _read_fixed_body(reader: _BoundedSocketReader, expected_len: int) -> tuple[bytes, int, bool]:
    chunks: list[bytes] = []
    total = 0
    while total < expected_len:
        part = reader.recv_body(min(4096, expected_len - total))
        if not part:
            raise EOFError("Truncated HTTP response body")
        chunks.append(part)
        total += len(part)
    return b"".join(chunks), total, False


def _read_until_eof_body(reader: _BoundedSocketReader, max_body_bytes: int) -> tuple[bytes, int, bool]:
    chunks: list[bytes] = []
    total = 0
    while True:
        part = reader.recv_body(min(4096, max_body_bytes - total + 1))
        if not part:
            break
        total += len(part)
        if total > max_body_bytes:
            return b"", total, True
        chunks.append(part)
    return b"".join(chunks), total, False


def _read_chunked_body(reader: _BoundedSocketReader, max_body_bytes: int) -> tuple[bytes, int, bool]:
    chunks: list[bytes] = []
    total = 0
    while True:
        size_line = reader.read_line_crlf(MAX_CHUNK_LINE_BYTES)[:-2]
        size_token = size_line.split(b";", 1)[0].strip()
        if not re.fullmatch(rb"[0-9A-Fa-f]{1,16}", size_token):
            raise GatewayError("schema", "Invalid hexadecimal chunk size")
        chunk_size = int(size_token, 16)
        if chunk_size == 0:
            trailer_bytes = 0
            while True:
                remaining_trailer = MAX_TRAILERS_BYTES - trailer_bytes
                if remaining_trailer < 2:
                    raise GatewayError("limit", "HTTP chunked trailers exceed size limit")
                tline = reader.read_line_crlf(remaining_trailer)
                trailer_bytes += len(tline)
                if tline == b"\r\n":
                    break
            return b"".join(chunks), total, False

        remaining_chunk = chunk_size
        while remaining_chunk > 0:
            to_read = min(4096, remaining_chunk, max_body_bytes - total + 1)
            part = reader.recv_body(to_read)
            if not part:
                raise EOFError("Truncated chunked HTTP body")
            total += len(part)
            remaining_chunk -= len(part)
            if total > max_body_bytes:
                return b"", total, True
            chunks.append(part)

        crlf = reader.recv_exact(2)
        if crlf != b"\r\n":
            raise GatewayError("schema", "Malformed chunk terminator")


def _http_class_for_code(status_code: int) -> str:
    if 200 <= status_code < 300:
        return "2xx"
    if 300 <= status_code < 400:
        return "3xx"
    if 400 <= status_code < 500:
        return "4xx"
    return "5xx"


def parse_retry_after(headers: email.message.Message) -> tuple[bool, float | None]:
    """Return (is_valid, delay_seconds_or_None)."""
    values = headers.get_all("Retry-After", [])
    if not values:
        return True, None
    if len(values) > 1:
        return False, None
    first = values[0]
    if not isinstance(first, str) or not first.isascii():
        return False, None
    raw = first.strip()
    if not raw:
        return False, None
    if _RETRY_AFTER_INT_RE.fullmatch(raw):
        seconds = float(int(raw))
        if seconds > MAX_RETRY_AFTER_S:
            return False, None
        return True, seconds
    if _IMF_FIXDATE_RE.fullmatch(raw):
        try:
            dt = email.utils.parsedate_to_datetime(raw)
        except (TypeError, ValueError):
            return False, None
        if dt.tzinfo is None:
            return False, None
        delta = (dt - datetime.now(timezone.utc)).total_seconds()
        if not math.isfinite(delta) or delta < 0 or delta > MAX_RETRY_AFTER_S:
            return False, None
        return True, delta
    return False, None


def _is_json_content_type(headers: email.message.Message) -> bool:
    values = headers.get_all("Content-Type", [])
    if len(values) != 1:
        return False
    first = values[0]
    if not isinstance(first, str) or not first.isascii():
        return False
    media = first.split(";", 1)[0].strip().lower()
    token = r"[a-z0-9!#$%&'*+.^_`|~-]+"
    if not re.fullmatch(f"{token}/{token}", media):
        return False
    return media == "application/json" or media.endswith("+json")


def _validate_optional_sqlite_int(value: Any) -> tuple[int | None, bool]:
    if value is None:
        return None, True
    if isinstance(value, bool) or not isinstance(value, int) or value < 0 or value > _MAX_SQLITE_INT:
        return None, False
    return value, True


def _validate_usage_dict(raw: Any) -> dict[str, Any] | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise GatewayError("schema", "Gateway usage must be an object or null")
    if set(raw.keys()) != {"actual_model", "input_tokens", "output_tokens", "provider_ms"}:
        raise GatewayError("schema", "Gateway usage fields mismatch")
    actual_model = raw["actual_model"]
    if not isinstance(actual_model, str) or _MODEL_RE.fullmatch(actual_model) is None:
        raise GatewayError("schema", "Invalid actual_model in gateway usage")
    in_tok, ok_in = _validate_optional_sqlite_int(raw["input_tokens"])
    out_tok, ok_out = _validate_optional_sqlite_int(raw["output_tokens"])
    prov_ms, ok_ms = _validate_optional_sqlite_int(raw["provider_ms"])
    if not (ok_in and ok_out and ok_ms):
        raise GatewayError("schema", "Invalid integer counters in gateway usage")
    return {
        "actual_model": actual_model,
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "provider_ms": prov_ms,
    }


def _strict_json_loads(raw_bytes: bytes) -> Any:
    def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError("Duplicate JSON key")
            obj[key] = value
        return obj

    def finite_number(token: str) -> float:
        value = float(token)
        if not math.isfinite(value):
            raise ValueError("Non-finite JSON number")
        return value

    return json.loads(
        raw_bytes.decode("utf-8"),
        object_pairs_hook=unique_object,
        parse_constant=finite_number,
        parse_float=finite_number,
    )


def _project_completion(decoded: Any, api_key: str | None) -> dict[str, Any]:
    def fields(obj: Any, names: tuple[str, ...]) -> dict[str, Any]:
        if not isinstance(obj, dict):
            raise ValueError("Expected completion object")
        result = {}
        for name in names:
            if name not in obj:
                continue
            value = obj[name]
            if isinstance(value, (list, dict)) or (api_key and isinstance(value, str) and api_key in value):
                raise ValueError("Invalid completion field")
            result[name] = value
        return result

    data = fields(decoded, ("model", "id", "object", "created"))
    if "usage" in decoded:
        counters = ("prompt_tokens", "completion_tokens", "total_tokens", "provider_ms")
        data["usage"] = fields(decoded["usage"], counters) if decoded["usage"] is not None else None
    if "error" in decoded:
        error = decoded["error"]
        data["error"] = fields(error, ("code", "type", "message", "param")) if error is not None else None
    if "choices" in decoded:
        if not isinstance(decoded["choices"], list):
            raise ValueError("Expected choices array")
        data["choices"] = []
        for raw in decoded["choices"]:
            choice = fields(raw, ("index", "finish_reason"))
            if "message" in raw:
                message = raw["message"]
                choice["message"] = fields(message, ("role", "content", "refusal"))
                # Never turn a prohibited native tool call into an ordinary completion by dropping it.
                if message.get("tool_calls") not in (None, []) or message.get("function_call") is not None:
                    raise ValueError("Native tool calls are forbidden")
            data["choices"].append(choice)
    return data


def _extract_error_usage(
    body: bytes,
    *,
    expected_model: str,
    api_key: str | None = None,
) -> dict[str, Any] | None:
    try:
        parsed = _strict_json_loads(body)
    except (UnicodeDecodeError, ValueError, RecursionError):
        return None
    if not isinstance(parsed, dict):
        return None
    raw_model = parsed.get("model")
    if (
        not isinstance(raw_model, str)
        or raw_model != expected_model
        or _MODEL_RE.fullmatch(raw_model) is None
        or (api_key is not None and api_key in raw_model)
    ):
        return None
    raw_usage = parsed.get("usage")
    if not isinstance(raw_usage, dict):
        return None
    in_tok, ok_in = _validate_optional_sqlite_int(raw_usage.get("prompt_tokens"))
    out_tok, ok_out = _validate_optional_sqlite_int(raw_usage.get("completion_tokens"))
    prov_ms, ok_ms = _validate_optional_sqlite_int(raw_usage.get("provider_ms"))
    if not (ok_in and ok_out and ok_ms):
        return None
    return {
        "actual_model": raw_model,
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "provider_ms": prov_ms,
    }


def _classify_llm_error_json(body: bytes) -> str:
    try:
        parsed = _strict_json_loads(body)
    except (UnicodeDecodeError, ValueError, RecursionError):
        return "upstream"
    if not isinstance(parsed, dict):
        return "upstream"
    err = parsed.get("error")
    if not isinstance(err, dict):
        return "upstream"
    code = str(err.get("code") or "").lower()
    err_type = str(err.get("type") or "").lower()
    err_msg = str(err.get("message") or "").lower()
    if (
        "context_length" in code
        or "context_limit" in code
        or "context_length" in err_type
        or "maximum context length" in err_msg
    ):
        return "context_limit"
    if "rate_limit" in code or "rate_limit" in err_type:
        return "rate_limit"
    return "upstream"


def _validate_complete_payload(payload: Any) -> bytes:
    if not isinstance(payload, dict):
        raise GatewayError("input", "LLM payload must be a JSON object")
    if set(payload.keys()) != _COMPLETE_REQUEST_KEYS:
        raise GatewayError("policy", "LLM payload contains unexpected or missing fields", blocked=True)
    model = payload["model"]
    if not isinstance(model, str) or _MODEL_RE.fullmatch(model) is None:
        raise GatewayError("input", "Invalid model identifier in gateway payload")
    if payload["n"] != 1 or isinstance(payload["n"], bool):
        raise GatewayError("policy", "LLM payload n must be 1", blocked=True)
    if payload["stream"] is not False:
        raise GatewayError("policy", "LLM streaming is not allowed", blocked=True)
    temp = payload["temperature"]
    if isinstance(temp, bool) or not isinstance(temp, (int, float)) or temp != DEFAULT_TEMPERATURE:
        raise GatewayError("policy", "LLM temperature must match pinned profile", blocked=True)
    max_tok = payload["max_completion_tokens"]
    if isinstance(max_tok, bool) or not isinstance(max_tok, int) or not (1 <= max_tok <= DEFAULT_MAX_COMPLETION_TOKENS):
        raise GatewayError("policy", "LLM max_completion_tokens out of allowed bounds", blocked=True)

    messages = payload["messages"]
    if not isinstance(messages, list) or len(messages) != 2:
        raise GatewayError("input", "LLM payload must contain system and user messages")
    sys_msg, user_msg = messages
    if (
        not isinstance(sys_msg, dict)
        or not isinstance(user_msg, dict)
        or set(sys_msg.keys()) != {"role", "content"}
        or set(user_msg.keys()) != {"role", "content"}
        or sys_msg["role"] != "system"
        or user_msg["role"] != "user"
        or not isinstance(sys_msg["content"], str)
        or not isinstance(user_msg["content"], str)
    ):
        raise GatewayError("input", "Malformed messages in LLM payload")

    try:
        sys_bytes = sys_msg["content"].encode("utf-8", errors="strict")
        user_bytes = user_msg["content"].encode("utf-8", errors="strict")
    except UnicodeEncodeError:
        raise GatewayError("input", "Invalid Unicode in LLM messages") from None
    if "\x00" in sys_msg["content"] or "\x00" in user_msg["content"]:
        raise GatewayError("input", "NUL byte is not allowed in LLM messages")
    if not sys_msg["content"].strip() or not user_msg["content"].strip():
        raise GatewayError("input", "LLM messages must not be blank")
    if len(sys_bytes) > MAX_SYSTEM_BYTES:
        raise GatewayError("limit", "System prompt exceeds 8 KiB limit")
    if len(user_bytes) > MAX_TASK_BYTES:
        raise GatewayError("limit", "User task exceeds 4 KiB limit")

    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if len(encoded) > MAX_IPC_REQUEST_BYTES:
        raise GatewayError("limit", "Encoded LLM request exceeds size limit")
    return encoded


def _execute_single_http_call(
    *,
    method: str,
    endpoint: ParsedEndpoint,
    headers: dict[str, str],
    body: bytes,
    deadline: float,
    max_body_bytes: int,
    allow_private: bool,
    resolver: Callable[..., list[Any]],
    ssl_context: ssl.SSLContext | None,
) -> tuple[HTTPResult | None, dict[str, Any], str | None, bool, bool]:
    """Execute one HTTP request and return (result, attempt_dict, error_reason, blocked, retryable)."""
    started = utc_now()
    t0 = time.monotonic()

    def _finish_attempt(
        *,
        status: str,
        reason: str | None,
        http_class: str | None,
        bytes_out: int | None,
        truncated: bool,
    ) -> dict[str, Any]:
        dur_ms = max(0, int((time.monotonic() - t0) * 1000))
        return {
            "attempt": 1,
            "started_utc": started,
            "duration_ms": dur_ms,
            "status": status,
            "reason": reason,
            "http_class": http_class,
            "bytes_out": bytes_out,
            "truncated": truncated,
        }

    if time.monotonic() >= deadline:
        return None, _finish_attempt(
            status="error", reason="timeout", http_class="timeout", bytes_out=None, truncated=False
        ), "timeout", False, False

    try:
        targets = resolve_and_validate_targets(
            endpoint.host,
            endpoint.port,
            allow_private=allow_private,
            resolver=resolver,
        )
    except GatewayError as err:
        if err.blocked:
            return None, _finish_attempt(
                status="blocked", reason=err.reason, http_class="network", bytes_out=None, truncated=False
            ), err.reason, True, False
        return None, _finish_attempt(
            status="error", reason=err.reason, http_class="network", bytes_out=None, truncated=False
        ), err.reason, False, True

    # Re-check deadline after blocking getaddrinfo() before starting TCP connect.
    remaining_after_dns = deadline - time.monotonic()
    if remaining_after_dns <= 0:
        return None, _finish_attempt(
            status="error", reason="timeout", http_class="timeout", bytes_out=None, truncated=False
        ), "timeout", False, False

    connect_deadline = min(deadline, time.monotonic() + CONNECT_TIMEOUT_S)
    if endpoint.scheme == "https":
        ctx = ssl_context if ssl_context is not None else _create_strict_ssl_context()
        conn: http.client.HTTPConnection = PinnedHTTPSConnection(
            endpoint.host,
            endpoint.port,
            pinned_targets=targets,
            connect_deadline=connect_deadline,
            context=ctx,
        )
    else:
        if not allow_private:
            raise GatewayError("policy", "Plain HTTP is forbidden in live mode", blocked=True)
        conn = PinnedHTTPConnection(
            endpoint.host,
            endpoint.port,
            pinned_targets=targets,
            connect_deadline=connect_deadline,
        )

    try:
        conn.connect()
        sock = conn.sock
        if sock is None:
            raise OSError("Socket was not initialized")
        req_headers = {
            "Host": endpoint.host_header(),
            "Accept": "application/json",
            "Accept-Encoding": "identity",
            "Connection": "close",
            "User-Agent": "workflow-agent-gateway/1.0",
        }
        req_headers.update(headers)
        if body:
            req_headers["Content-Length"] = str(len(body))

        lines = [f"{method} {endpoint.path} HTTP/1.1"]
        lines.extend(f"{name}: {value}" for name, value in req_headers.items())
        request = ("\r\n".join(lines) + "\r\n\r\n").encode("ascii") + body
        pending = memoryview(request)
        while pending:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("HTTP send deadline expired")
            sock.settimeout(min(READ_TIMEOUT_S, remaining))
            sent = sock.send(pending)
            if sent <= 0:
                raise OSError("Socket closed during HTTP send")
            pending = pending[sent:]

        http_res, bytes_read, truncated = _read_http_response(sock, deadline, max_body_bytes)
    except ssl.SSLError:
        return None, _finish_attempt(
            status="error", reason="upstream", http_class="tls", bytes_out=None, truncated=False
        ), "upstream", False, False
    except TimeoutError:
        return None, _finish_attempt(
            status="error", reason="timeout", http_class="timeout", bytes_out=None, truncated=False
        ), "timeout", False, False
    except GatewayError as err:
        return None, _finish_attempt(
            status="blocked" if err.blocked else "error",
            reason=err.reason,
            http_class=None,
            bytes_out=None,
            truncated=(err.reason == "limit"),
        ), err.reason, err.blocked, False
    except (OSError, EOFError, http.client.HTTPException):
        return None, _finish_attempt(
            status="error", reason="upstream", http_class="network", bytes_out=None, truncated=False
        ), "upstream", False, True
    finally:
        conn.close()

    http_class = _http_class_for_code(http_res.status_code)
    if 300 <= http_res.status_code < 400:
        return http_res, _finish_attempt(
            status="blocked", reason="policy", http_class="3xx", bytes_out=0, truncated=False
        ), "policy", True, False
    if truncated and not http_res.interrupted and http_res.status_code not in {401, 403}:
        return http_res, _finish_attempt(
            status="error", reason="limit", http_class=http_class, bytes_out=bytes_read, truncated=True
        ), "limit", False, False

    return http_res, _finish_attempt(
        status="ok", reason=None, http_class=http_class, bytes_out=bytes_read, truncated=truncated
    ), None, False, False


def normalize_status_body(body: bytes) -> str:
    try:
        parsed = _strict_json_loads(body)
    except (UnicodeDecodeError, ValueError, RecursionError):
        raise GatewayError("schema", "Status response is not valid JSON") from None
    if not isinstance(parsed, dict):
        raise GatewayError("schema", "Status response must be a JSON object")
    status_obj = parsed.get("status")
    if not isinstance(status_obj, dict):
        raise GatewayError("schema", "Status response is missing status object")
    indicator = status_obj.get("indicator")
    if not isinstance(indicator, str) or indicator not in STATUS_INDICATOR_MAP:
        raise GatewayError("schema", "Unknown status indicator value")
    return STATUS_INDICATOR_MAP[indicator]


class _RateLimiter:
    def __init__(self, limit: int, window_s: float = RATE_WINDOW_S) -> None:
        self._limit = limit
        self._window_s = window_s
        self._timestamps: collections.deque[float] = collections.deque()

    def try_acquire(self, now: float | None = None) -> bool:
        ts = time.monotonic() if now is None else now
        cutoff = ts - self._window_s
        while self._timestamps and self._timestamps[0] <= cutoff:
            self._timestamps.popleft()
        if len(self._timestamps) >= self._limit:
            return False
        self._timestamps.append(ts)
        return True


def _validate_attempt_entry(item: Any, expected_num: int) -> dict[str, Any]:
    if not isinstance(item, dict):
        raise GatewayError("schema", "Attempt entry must be an object")
    num = item.get("attempt")
    if isinstance(num, bool) or not isinstance(num, int) or num != expected_num:
        raise GatewayError("schema", "Attempt numbers must be sequential starting at 1")
    started = item.get("started_utc")
    if not isinstance(started, str) or _UTC_ISO_RE.fullmatch(started) is None:
        raise GatewayError("schema", "Invalid attempt started_utc")
    try:
        datetime.fromisoformat(started[:-1] + "+00:00")
    except ValueError:
        raise GatewayError("schema", "Invalid attempt started_utc calendar timestamp") from None

    dur_ms = item.get("duration_ms")
    if dur_ms is not None and (
        isinstance(dur_ms, bool) or not isinstance(dur_ms, int) or dur_ms < 0 or dur_ms > _MAX_SQLITE_INT
    ):
        raise GatewayError("schema", "Invalid attempt duration_ms")

    status = item.get("status")
    if not isinstance(status, str) or status not in ALLOWED_CALL_TERMINAL_STATUSES:
        raise GatewayError("schema", "Invalid attempt status")

    reason = item.get("reason")
    if reason is not None and (not isinstance(reason, str) or reason not in ALLOWED_REASONS):
        raise GatewayError("schema", "Invalid attempt reason")

    http_class = item.get("http_class")
    if http_class is not None and (not isinstance(http_class, str) or http_class not in ALLOWED_HTTP_CLASSES):
        raise GatewayError("schema", "Invalid attempt http_class")

    bytes_out = item.get("bytes_out")
    if bytes_out is not None and (
        isinstance(bytes_out, bool) or not isinstance(bytes_out, int) or bytes_out < 0 or bytes_out > _MAX_SQLITE_INT
    ):
        raise GatewayError("schema", "Invalid attempt bytes_out")

    truncated = item.get("truncated")
    if not isinstance(truncated, bool):
        raise GatewayError("schema", "Invalid attempt truncated flag")

    return {
        "attempt": num,
        "started_utc": started,
        "duration_ms": dur_ms,
        "status": status,
        "reason": reason,
        "http_class": http_class,
        "bytes_out": bytes_out,
        "truncated": truncated,
    }


def validate_attempts_list(raw: Any, *, max_attempts: int) -> list[dict[str, Any]]:
    if not isinstance(raw, list):
        raise GatewayError("schema", "Gateway attempts must be a list")
    if len(raw) > max_attempts:
        raise GatewayError("schema", "Gateway returned too many attempts")
    return [_validate_attempt_entry(item, idx + 1) for idx, item in enumerate(raw)]


def _validate_endpoint_membership(
    endpoint: ParsedEndpoint,
    *,
    allowlist: frozenset[tuple[str, str, int, str]],
    require_https: bool,
) -> None:
    if not isinstance(endpoint, ParsedEndpoint):
        raise GatewayError("input", "Gateway endpoint must be a ParsedEndpoint")
    if require_https:
        if endpoint.scheme != "https" or endpoint.port != 443:
            raise GatewayError("policy", "Live endpoint must use HTTPS on port 443", blocked=True)
    else:
        if endpoint.scheme != "http":
            raise GatewayError("policy", "Mock endpoint must use HTTP", blocked=True)
    key = (endpoint.scheme, endpoint.host, endpoint.port, endpoint.path)
    if key not in allowlist:
        raise GatewayError("policy", "Endpoint is not in the static allowlist", blocked=True)


class GatewayService:
    """Core sequential request handler for the isolated gateway process."""

    def __init__(
        self,
        config: GatewayConfig,
        *,
        resolver: Callable[..., list[Any]] = socket.getaddrinfo,
        http_executor: Callable[..., tuple[HTTPResult | None, dict[str, Any], str | None, bool, bool]] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        ssl_context: ssl.SSLContext | None = None,
        live_llm_allowlist: frozenset[tuple[str, str, int, str]] = DEFAULT_LIVE_LLM_ALLOWLIST,
        live_status_allowlist: frozenset[tuple[str, str, int, str]] = DEFAULT_LIVE_STATUS_ALLOWLIST,
        mock_allowlist: frozenset[tuple[str, str, int, str]] | None = None,
    ) -> None:
        if config.mode not in ALLOWED_GATEWAY_MODES:
            raise GatewayError("input", "Unsupported GATEWAY_MODE")
        validate_ipc_token(config.ipc_token)
        if config.mode == "live":
            validate_api_key(config.api_key)
            _validate_endpoint_membership(config.llm_endpoint, allowlist=live_llm_allowlist, require_https=True)
            _validate_endpoint_membership(config.status_endpoint, allowlist=live_status_allowlist, require_https=True)
        else:
            if config.api_key is not None:
                raise GatewayError("policy", "LLM_API_KEY is forbidden in mock mode", blocked=True)
            llm_mock_allowed = DEFAULT_MOCK_LLM_ALLOWLIST if mock_allowlist is None else mock_allowlist
            status_mock_allowed = DEFAULT_MOCK_STATUS_ALLOWLIST if mock_allowlist is None else mock_allowlist
            _validate_endpoint_membership(config.llm_endpoint, allowlist=llm_mock_allowed, require_https=False)
            _validate_endpoint_membership(config.status_endpoint, allowlist=status_mock_allowed, require_https=False)

        self.config = config
        self._resolver = resolver
        self._http_executor = http_executor if http_executor is not None else _execute_single_http_call
        self._sleep = sleep_fn
        self._ssl_context = ssl_context
        self._busy_lock = threading.Lock()
        self._llm_limiter = _RateLimiter(RATE_LIMIT_LLM_PER_MIN)
        self._status_limiter = _RateLimiter(RATE_LIMIT_STATUS_PER_MIN)

    def handle_ipc_request(self, raw_request: Any) -> dict[str, Any]:
        if not isinstance(raw_request, dict):
            return self._err_resp("", "input", blocked=False, attempts=[])
        req_id = raw_request.get("request_id")
        if not isinstance(req_id, str) or not req_id:
            return self._err_resp("", "input", blocked=False, attempts=[])
        try:
            parsed_uuid = uuid.UUID(req_id)
        except ValueError:
            return self._err_resp("", "input", blocked=False, attempts=[])
        if str(parsed_uuid) != req_id:
            return self._err_resp("", "input", blocked=False, attempts=[])

        if set(raw_request.keys()) != _IPC_REQUEST_KEYS:
            return self._err_resp(req_id, "input", blocked=False, attempts=[])

        token = raw_request["ipc_token"]
        if (
            not isinstance(token, str)
            or not token.isascii()
            or not hmac.compare_digest(token.encode("ascii"), self.config.ipc_token.encode("ascii"))
        ):
            return self._err_resp(req_id, "policy", blocked=True, attempts=[])

        expected_mode = raw_request["expected_mode"]
        if not isinstance(expected_mode, str) or expected_mode not in ALLOWED_GATEWAY_MODES:
            return self._err_resp(req_id, "input", blocked=False, attempts=[])
        if expected_mode != self.config.mode:
            return self._err_resp(req_id, "policy", blocked=True, attempts=[])

        op = raw_request["op"]
        if not isinstance(op, str) or op not in {"complete", "status"}:
            return self._err_resp(req_id, "policy", blocked=True, attempts=[])

        timeout_ms = raw_request["timeout_ms"]
        if isinstance(timeout_ms, bool) or not isinstance(timeout_ms, int) or not 1 <= timeout_ms <= 600_000:
            return self._err_resp(req_id, "input", blocked=False, attempts=[])

        if not self._busy_lock.acquire(blocking=False):
            return self._err_resp(req_id, "rate_limit", blocked=False, attempts=[])
        try:
            if op == "complete":
                return self._handle_complete(req_id, raw_request["payload"], timeout_ms)
            return self._handle_status(req_id, raw_request["payload"], timeout_ms)
        finally:
            self._busy_lock.release()

    def _err_resp(
        self,
        request_id: str,
        error_code: str,
        *,
        blocked: bool,
        attempts: list[dict[str, Any]],
        auth_error: bool = False,
        usage: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return {
            "request_id": request_id,
            "ok": False,
            "data": None,
            "error_code": error_code,
            "blocked": blocked,
            "auth_error": auth_error,
            "attempts": attempts,
            "usage": usage if (usage is not None and attempts) else None,
        }

    def _ok_resp(
        self,
        request_id: str,
        data: Any,
        attempts: list[dict[str, Any]],
    ) -> dict[str, Any]:
        return {
            "request_id": request_id,
            "ok": True,
            "data": data,
            "error_code": None,
            "blocked": False,
            "auth_error": False,
            "attempts": attempts,
            "usage": None,
        }

    def _handle_complete(self, request_id: str, payload: Any, timeout_ms: int) -> dict[str, Any]:
        try:
            body_bytes = _validate_complete_payload(payload)
        except GatewayError as err:
            return self._err_resp(request_id, err.reason, blocked=err.blocked, attempts=[])

        system, user = payload["messages"]
        fields = (payload["model"], system["content"], user["content"])
        for secret in (self.config.ipc_token, self.config.api_key):
            if secret and any(secret in field for field in fields):
                return self._err_resp(request_id, "policy", blocked=True, attempts=[])

        if not self._llm_limiter.try_acquire():
            return self._err_resp(request_id, "rate_limit", blocked=False, attempts=[])

        budget_s = min(LLM_TOTAL_TIMEOUT_S, timeout_ms / 1000.0)
        deadline = time.monotonic() + budget_s
        headers = {"Content-Type": "application/json"}
        if self.config.mode == "live":
            assert self.config.api_key is not None
            headers["Authorization"] = f"Bearer {self.config.api_key}"

        http_res, attempt, err_reason, blocked, _retryable = self._http_executor(
            method="POST",
            endpoint=self.config.llm_endpoint,
            headers=headers,
            body=body_bytes,
            deadline=deadline,
            max_body_bytes=MAX_LLM_BODY_BYTES,
            allow_private=(self.config.mode == "mock"),
            resolver=self._resolver,
            ssl_context=self._ssl_context,
        )
        attempts = [attempt]
        if err_reason is not None or http_res is None:
            return self._err_resp(request_id, err_reason or "upstream", blocked=blocked, attempts=attempts)

        def completion_error(reason: str, *, auth_error: bool = False) -> dict[str, Any]:
            attempt.update(status="error", reason=reason)
            usage = _extract_error_usage(
                http_res.body, expected_model=payload["model"], api_key=self.config.api_key
            )
            return self._err_resp(
                request_id, reason, blocked=False, attempts=attempts, usage=usage, auth_error=auth_error
            )

        if http_res.status_code == 429:
            return completion_error("rate_limit")
        if http_res.status_code in {401, 403}:
            return completion_error("upstream", auth_error=True)
        if not 200 <= http_res.status_code < 300:
            return completion_error(_classify_llm_error_json(http_res.body))

        if not _is_json_content_type(http_res.headers):
            return completion_error("schema")

        try:
            decoded = _strict_json_loads(http_res.body)
            data = _project_completion(decoded, self.config.api_key)
            response = self._ok_resp(request_id, data, attempts)
            encoded = _encode_ipc_payload(response)
        except (ValueError, RecursionError):
            return completion_error("schema")

        if len(encoded) > MAX_IPC_RESPONSE_BYTES:
            return completion_error("limit")
        return response

    def _handle_status(self, request_id: str, payload: Any, timeout_ms: int) -> dict[str, Any]:
        if not isinstance(payload, dict) or payload:
            return self._err_resp(request_id, "input", blocked=False, attempts=[])

        budget_s = min(STATUS_TOTAL_TIMEOUT_S, timeout_ms / 1000.0)
        deadline = time.monotonic() + budget_s
        attempts: list[dict[str, Any]] = []

        for attempt_num in (1, 2):
            if not self._status_limiter.try_acquire():
                return self._err_resp(request_id, "rate_limit", blocked=False, attempts=attempts)

            http_res, attempt, err_reason, blocked, retryable = self._http_executor(
                method="GET",
                endpoint=self.config.status_endpoint,
                headers={},
                body=b"",
                deadline=deadline,
                max_body_bytes=MAX_STATUS_BODY_BYTES,
                allow_private=(self.config.mode == "mock"),
                resolver=self._resolver,
                ssl_context=self._ssl_context,
            )
            attempt["attempt"] = attempt_num
            attempts.append(attempt)

            if err_reason is not None or http_res is None:
                if attempt_num == 1 and retryable:
                    delay = GET_RETRY_DELAY_S
                    remaining = deadline - time.monotonic()
                    if remaining > delay:
                        self._sleep(delay)
                        if time.monotonic() < deadline:
                            continue
                return self._err_resp(request_id, err_reason or "upstream", blocked=blocked, attempts=attempts)

            code = http_res.status_code
            if code in RETRYABLE_GET_STATUSES:
                reason = "rate_limit" if code == 429 else "upstream"
                attempt["status"] = "error"
                attempt["reason"] = reason
                if attempt_num == 1:
                    valid_ra, ra_delay = parse_retry_after(http_res.headers)
                    if valid_ra:
                        delay = max(GET_RETRY_DELAY_S, ra_delay or 0.0)
                        remaining = deadline - time.monotonic()
                        if remaining > delay:
                            self._sleep(delay)
                            if time.monotonic() < deadline:
                                continue
                return self._err_resp(request_id, reason, blocked=False, attempts=attempts)

            if code < 200 or code >= 300:
                attempt["status"] = "error"
                attempt["reason"] = "upstream"
                return self._err_resp(
                    request_id, "upstream", blocked=False, attempts=attempts, auth_error=code in {401, 403}
                )

            if not _is_json_content_type(http_res.headers):
                attempt["status"] = "error"
                attempt["reason"] = "schema"
                return self._err_resp(request_id, "schema", blocked=False, attempts=attempts)

            try:
                normalized = normalize_status_body(http_res.body)
            except GatewayError as err:
                attempt["status"] = "error"
                attempt["reason"] = err.reason
                return self._err_resp(request_id, err.reason, blocked=False, attempts=attempts)

            return self._ok_resp(request_id, {"status": normalized}, attempts)

        return self._err_resp(request_id, "upstream", blocked=False, attempts=attempts)


def _encode_ipc_payload(payload: dict[str, Any]) -> bytes:
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _send_ipc_frame(sock: socket.socket, payload: dict[str, Any], deadline: float, max_bytes: int) -> None:
    encoded = _encode_ipc_payload(payload)
    if not encoded or len(encoded) > max_bytes:
        raise GatewayError("limit", "IPC frame exceeds maximum size")
    frame = struct.pack("!I", len(encoded)) + encoded
    view = memoryview(frame)
    sent = 0
    while sent < len(frame):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            if sent > 0:
                raise GatewayError("ipc_unknown", "IPC write deadline expired after partial send")
            raise TimeoutError("IPC write deadline expired")
        try:
            sock.settimeout(min(READ_TIMEOUT_S, remaining))
            n = sock.send(view[sent:])
        except TimeoutError:
            if sent > 0:
                raise GatewayError("ipc_unknown", "IPC write timed out after partial send") from None
            raise
        except OSError:
            if sent > 0:
                raise GatewayError("ipc_unknown", "IPC socket failed after partial send") from None
            raise
        if n <= 0:
            if sent > 0:
                raise GatewayError("ipc_unknown", "IPC socket closed after partial send")
            raise OSError("IPC socket closed during send")
        sent += n


def _recv_ipc_frame(
    sock: socket.socket,
    deadline: float,
    max_bytes: int,
    *,
    wait_first_byte_full_deadline: bool = False,
) -> dict[str, Any]:
    first_reader = _BoundedSocketReader(
        sock,
        deadline,
        wait_full_deadline=wait_first_byte_full_deadline,
    )
    first_byte = first_reader.recv_exact(1)
    rest_reader = _BoundedSocketReader(sock, deadline, wait_full_deadline=False)
    header = first_byte + rest_reader.recv_exact(3)
    (length,) = struct.unpack("!I", header)
    if length == 0 or length > max_bytes:
        raise GatewayError("limit", "IPC frame length is invalid or exceeds limit")
    raw = rest_reader.recv_exact(length)
    try:
        decoded = _strict_json_loads(raw)
    except (UnicodeDecodeError, ValueError, RecursionError):
        raise GatewayError("schema", "IPC frame is not valid JSON") from None
    if not isinstance(decoded, dict):
        raise GatewayError("schema", "IPC frame JSON must be an object")
    return decoded


def _parse_endpoint_spec(endpoint: str) -> tuple[Literal["unix", "tcp"], Any]:
    if not isinstance(endpoint, str) or not endpoint.strip():
        raise GatewayError("input", "Gateway endpoint must be a non-empty string")
    if endpoint.startswith("unix:"):
        path_str = endpoint[5:]
        if not path_str:
            raise GatewayError("input", "Unix socket endpoint path is empty")
        return "unix", path_str
    if os.name != "nt" and endpoint.startswith("/"):
        return "unix", endpoint
    host_port = endpoint
    if host_port.startswith("tcp://"):
        host_port = host_port[6:]
    if ":" not in host_port:
        raise GatewayError("input", "TCP endpoint must be host:port")
    host, port_str = host_port.rsplit(":", 1)
    if host != "127.0.0.1":
        raise GatewayError("policy", "TCP gateway endpoint must bind to 127.0.0.1", blocked=True)
    try:
        port = int(port_str)
    except ValueError:
        raise GatewayError("input", "Invalid TCP endpoint port") from None
    if port < 0 or port > 65535:
        raise GatewayError("input", "TCP endpoint port out of range")
    return "tcp", (host, port)


def _check_peer_uid(conn: socket.socket, allowed_uid: int | None) -> bool:
    if allowed_uid is None:
        return True
    if sys.platform != "linux" or not hasattr(socket, "SO_PEERCRED"):
        return False
    creds = conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("iII"))
    _pid, uid, _gid = struct.unpack("iII", creds)
    return uid == allowed_uid


class GatewayServer:
    """IPC socket server exposing GatewayService over Unix socket or loopback TCP."""

    def __init__(self, service: GatewayService) -> None:
        self.service = service
        self._kind, self._target = _parse_endpoint_spec(service.config.listen)
        if service.config.allowed_peer_uid is not None:
            if self._kind != "unix" or sys.platform != "linux" or not hasattr(socket, "SO_PEERCRED"):
                raise GatewayError(
                    "input",
                    "GATEWAY_ALLOWED_PEER_UID requires Linux Unix domain sockets with SO_PEERCRED",
                )
        self._sock: socket.socket | None = None
        self._unix_stat: tuple[int, int] | None = None
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._conn_sem = threading.Semaphore(8)
        self._workers_lock = threading.Lock()
        self._workers: set[threading.Thread] = set()
        self._active_conns: set[socket.socket] = set()

    @property
    def endpoint(self) -> str:
        if self._kind == "unix":
            return f"unix:{self._target}"
        if self._sock is not None:
            host, port = self._sock.getsockname()[:2]
            return f"{host}:{port}"
        host, port = self._target
        return f"{host}:{port}"

    def _bind_unix_socket(self, path_str: str) -> socket.socket:
        if not hasattr(socket, "AF_UNIX"):
            raise GatewayError("input", "Unix domain sockets are not supported on this platform")
        sock_path = Path(path_str)
        parent = sock_path.parent
        try:
            parent_st = os.lstat(parent)
        except OSError:
            raise GatewayError("io", "Unix socket parent directory is not accessible") from None
        if not stat.S_ISDIR(parent_st.st_mode):
            raise GatewayError("input", "Unix socket parent is not a directory")
        if parent_st.st_mode & 0o002:
            raise GatewayError("policy", "Unix socket directory must not be world-writable", blocked=True)

        if sock_path.exists() or sock_path.is_symlink():
            st = os.lstat(sock_path)
            if not stat.S_ISSOCK(st.st_mode):
                raise GatewayError("policy", "Existing path at socket location is not a socket", blocked=True)
            if hasattr(os, "getuid") and st.st_uid != os.getuid():
                raise GatewayError("policy", "Existing socket is owned by another user", blocked=True)
            probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                probe.settimeout(0.2)
                probe.connect(path_str)
                raise GatewayError("io", "Another gateway instance is already listening on this socket")
            except ConnectionRefusedError:
                try:
                    st2 = os.lstat(sock_path)
                except FileNotFoundError:
                    st2 = None
                if st2 is not None:
                    if not stat.S_ISSOCK(st2.st_mode):
                        raise GatewayError(
                            "policy",
                            "Socket path was replaced with non-socket during cleanup",
                            blocked=True,
                        ) from None
                    if hasattr(os, "getuid") and st2.st_uid != os.getuid():
                        raise GatewayError(
                            "policy",
                            "Socket owner changed during stale cleanup",
                            blocked=True,
                        ) from None
                    if (st2.st_dev, st2.st_ino) != (st.st_dev, st.st_ino):
                        raise GatewayError(
                            "policy",
                            "Socket inode changed during stale cleanup",
                            blocked=True,
                        ) from None
                    os.unlink(sock_path)
            except (TimeoutError, OSError):
                raise GatewayError("io", "Unable to probe existing Unix socket") from None
            finally:
                probe.close()

        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        old_umask = os.umask(0o117)
        try:
            sock.bind(path_str)
        except OSError:
            sock.close()
            raise
        finally:
            os.umask(old_umask)

        identity = None
        try:
            st = os.lstat(sock_path)
            if not stat.S_ISSOCK(st.st_mode):
                raise GatewayError("policy", "Bound path is not a Unix socket", blocked=True)
            if hasattr(os, "getuid") and st.st_uid != os.getuid():
                raise GatewayError("policy", "Bound socket owner mismatch", blocked=True)
            identity = (st.st_dev, st.st_ino)
            if stat.S_IMODE(st.st_mode) != 0o660:
                os.chmod(sock_path, 0o660)
            sock.listen(8)
            sock.settimeout(0.2)
        except (OSError, GatewayError):
            sock.close()
            self._remove_unix_socket(sock_path, identity)
            raise
        self._unix_stat = identity
        return sock

    @staticmethod
    def _remove_unix_socket(path: Path, identity: tuple[int, int] | None) -> None:
        try:
            st = os.stat(path, follow_symlinks=False)
            if not stat.S_ISSOCK(st.st_mode):
                return
            if hasattr(os, "getuid") and st.st_uid != os.getuid():
                return
            if identity is not None and (st.st_dev, st.st_ino) != identity:
                return
            os.unlink(path)
        except FileNotFoundError:
            return

    def _bind_tcp_socket(self, target: tuple[str, int]) -> socket.socket:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            if os.name != "nt":
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            elif hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            sock.bind(target)
            sock.listen(8)
            sock.settimeout(0.2)
            return sock
        except OSError:
            sock.close()
            raise

    def start(self) -> None:
        with self._workers_lock:
            if self._thread is not None or self._workers:
                raise RuntimeError("GatewayServer is already running")
        self._stop_event.clear()
        if self._kind == "unix":
            self._sock = self._bind_unix_socket(self._target)
        else:
            self._sock = self._bind_tcp_socket(self._target)

        ready = threading.Event()

        def _serve() -> None:
            listener = self._sock
            assert listener is not None
            ready.set()
            while not self._stop_event.is_set():
                try:
                    conn, _addr = listener.accept()
                except TimeoutError:
                    continue
                except OSError:
                    break
                if not self._conn_sem.acquire(blocking=False):
                    conn.close()
                    continue
                worker = threading.Thread(
                    target=self._run_worker,
                    args=(conn,),
                    name="gateway-ipc-worker",
                    daemon=True,
                )
                with self._workers_lock:
                    self._active_conns.add(conn)
                    self._workers.add(worker)
                worker.start()

        self._thread = threading.Thread(target=_serve, name="gateway-ipc-server", daemon=True)
        self._thread.start()
        ready.wait(timeout=5.0)

    def _run_worker(self, conn: socket.socket) -> None:
        current = threading.current_thread()
        try:
            self._serve_connection(conn)
        finally:
            self._conn_sem.release()
            with self._workers_lock:
                self._active_conns.discard(conn)
                self._workers.discard(current)

    def _serve_connection(self, conn: socket.socket) -> None:
        try:
            if not _check_peer_uid(conn, self.service.config.allowed_peer_uid):
                return
            recv_deadline = time.monotonic() + READ_TIMEOUT_S
            req = _recv_ipc_frame(conn, recv_deadline, MAX_IPC_REQUEST_BYTES)
            resp = self.service.handle_ipc_request(req)
            send_deadline = time.monotonic() + READ_TIMEOUT_S
            _send_ipc_frame(conn, resp, send_deadline, MAX_IPC_RESPONSE_BYTES)
        except (GatewayError, EOFError, OSError, ValueError, TypeError, RecursionError):
            return
        finally:
            conn.close()

    def stop(self) -> None:
        self._stop_event.set()
        if self._sock is not None:
            self._sock.close()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            if self._thread.is_alive():
                raise RuntimeError("GatewayServer thread did not stop cleanly")
            self._thread = None
        self._sock = None
        with self._workers_lock:
            connections = list(self._active_conns)
            active_workers = list(self._workers)
        for conn in connections:
            with suppress(OSError):
                conn.shutdown(socket.SHUT_RDWR)
            conn.close()
        for worker in active_workers:
            worker.join(timeout=5.0)
        if self._kind == "unix" and self._unix_stat is not None:
            self._remove_unix_socket(Path(self._target), self._unix_stat)
            self._unix_stat = None
        if any(worker.is_alive() for worker in active_workers):
            raise RuntimeError("GatewayServer worker did not stop cleanly")

    def __enter__(self) -> "GatewayServer":
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        del exc_type, exc, tb
        self.stop()


class GatewayClient:
    """IPC client with no provider keys and no arbitrary HTTP methods."""

    def __init__(
        self,
        endpoint: str,
        *,
        ipc_token: str,
        expected_mode: Literal["mock", "live"],
    ) -> None:
        self._kind, self._target = _parse_endpoint_spec(endpoint)
        if self._kind == "tcp" and self._target[1] == 0:
            raise GatewayError("input", "GatewayClient TCP endpoint port must be non-zero")
        self._endpoint = endpoint
        self._ipc_token = validate_ipc_token(ipc_token)
        if expected_mode not in ALLOWED_GATEWAY_MODES:
            raise GatewayError("input", "expected_mode must be 'mock' or 'live'")
        self.expected_mode = expected_mode

    def __repr__(self) -> str:
        return f"GatewayClient(endpoint={self._endpoint!r}, expected_mode={self.expected_mode!r})"

    def _call(
        self,
        op: Literal["complete", "status"],
        payload: dict[str, Any],
        deadline: float,
    ) -> tuple[Any, list[dict[str, Any]]]:
        if isinstance(deadline, bool) or not isinstance(deadline, (int, float)) or not math.isfinite(float(deadline)):
            raise GatewayError("input", "Deadline must be a finite number")
        remaining = float(deadline) - time.monotonic()
        if remaining <= 0:
            raise GatewayError("timeout", "Gateway request deadline already expired")

        max_budget = LLM_TOTAL_TIMEOUT_S if op == "complete" else STATUS_TOTAL_TIMEOUT_S
        ipc_deadline = min(float(deadline), time.monotonic() + max_budget + 0.5)
        timeout_ms = max(1, int(min(remaining, max_budget) * 1000))
        req_id = str(uuid.uuid4())
        request_frame = {
            "op": op,
            "request_id": req_id,
            "expected_mode": self.expected_mode,
            "timeout_ms": timeout_ms,
            "ipc_token": self._ipc_token,
            "payload": payload,
        }

        if len(_encode_ipc_payload(request_frame)) > MAX_IPC_REQUEST_BYTES:
            raise GatewayError("limit", "IPC frame exceeds maximum size")

        if self._kind == "unix" and not hasattr(socket, "AF_UNIX"):
            raise GatewayError("input", "Unix sockets are not supported on this platform")
        family = socket.AF_UNIX if self._kind == "unix" else socket.AF_INET
        try:
            sock = socket.socket(family, socket.SOCK_STREAM)
        except OSError:
            raise GatewayError("upstream", "Unable to create IPC socket") from None

        try:
            connect_rem = ipc_deadline - time.monotonic()
            if connect_rem <= 0:
                raise GatewayError("timeout", "Gateway IPC connect deadline expired")
            try:
                sock.settimeout(min(CONNECT_TIMEOUT_S, connect_rem))
                sock.connect(self._target)
            except TimeoutError:
                raise GatewayError("timeout", "Gateway IPC connection timed out") from None
            except OSError:
                raise GatewayError("upstream", "Unable to connect to gateway IPC endpoint") from None

            remaining = ipc_deadline - time.monotonic()
            if remaining <= 0:
                raise GatewayError("timeout", "Gateway IPC send deadline expired")
            # Leave time for the gateway to return attempt metadata over IPC.
            reserve = 0.2 if remaining > 0.5 else 0.0
            request_frame["timeout_ms"] = max(1, int(min(remaining - reserve, max_budget) * 1000))
            try:
                _send_ipc_frame(sock, request_frame, ipc_deadline, MAX_IPC_REQUEST_BYTES)
            except GatewayError:
                raise
            except TimeoutError:
                raise GatewayError("timeout", "Gateway IPC send timed out before transmit") from None
            except OSError:
                raise GatewayError("upstream", "Failed to send IPC request") from None

            try:
                resp = _recv_ipc_frame(
                    sock,
                    ipc_deadline,
                    MAX_IPC_RESPONSE_BYTES,
                    wait_first_byte_full_deadline=True,
                )
            except (GatewayError, TimeoutError, EOFError, OSError):
                raise GatewayError("ipc_unknown", "Gateway IPC response lost or malformed") from None
        finally:
            sock.close()

        if set(resp.keys()) != _IPC_RESPONSE_KEYS:
            raise GatewayError("ipc_unknown", "Malformed gateway IPC response")
        if resp["request_id"] != req_id:
            raise GatewayError("ipc_unknown", "Mismatched gateway IPC request_id")
        if not all(isinstance(resp[key], bool) for key in ("ok", "blocked", "auth_error")):
            raise GatewayError("ipc_unknown", "Malformed gateway IPC status fields")

        max_attempts = 1 if op == "complete" else 2
        try:
            attempts = validate_attempts_list(resp["attempts"], max_attempts=max_attempts)
            usage = _validate_usage_dict(resp["usage"])
        except GatewayError:
            raise GatewayError("ipc_unknown", "Invalid attempts or usage metadata from gateway") from None

        if usage is not None and (not attempts or op != "complete"):
            raise GatewayError("ipc_unknown", "Usage metadata is not allowed for this response", attempts=attempts)
        if usage is not None and op == "complete" and usage["actual_model"] != payload.get("model"):
            raise GatewayError("ipc_unknown", "Usage model does not match requested model", attempts=attempts)

        if not resp["ok"]:
            err_code = resp["error_code"]
            if not isinstance(err_code, str) or err_code not in ALLOWED_REASONS:
                raise GatewayError("ipc_unknown", "Invalid error code from gateway", attempts=attempts)
            raise GatewayError(
                err_code, blocked=resp["blocked"], auth_error=resp["auth_error"], attempts=attempts, usage=usage
            )

        if (
            resp["error_code"] is not None or resp["blocked"] or resp["auth_error"]
            or usage is not None or not attempts
            or attempts[-1]["status"] != "ok" or attempts[-1]["reason"] is not None
        ):
            raise GatewayError("ipc_unknown", "Inconsistent success response from gateway", attempts=attempts)
        return resp["data"], attempts

    def complete_checked(
        self, request: dict[str, Any], deadline: float
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        data, attempts = self._call("complete", request, deadline)
        if not isinstance(data, dict):
            raise GatewayError("schema", "Gateway returned non-object completion data", attempts=attempts)
        return data, attempts

    def complete(self, request: dict[str, Any], deadline: float) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        try:
            return self.complete_checked(request, deadline)
        except GatewayError as err:
            raise LLMError(
                err.reason,
                "Gateway request failed",
                blocked=err.blocked,
                auth_error=err.auth_error,
                kind="auth_error" if err.auth_error else None,
                attempts=err.attempts,
                usage=err.usage,
            ) from None

    def status(self, deadline: float) -> tuple[str, list[dict[str, Any]]]:
        data, attempts = self._call("status", {}, deadline)
        if not isinstance(data, dict):
            raise GatewayError("schema", "Gateway returned invalid status payload", attempts=attempts)
        normalized = data.get("status")
        if not isinstance(normalized, str) or normalized not in ALLOWED_NORMALIZED_STATUSES:
            raise GatewayError("schema", "Gateway returned unknown normalized status", attempts=attempts)
        return normalized, attempts


def load_gateway_config_from_env(
    environ: dict[str, str] | None = None,
    *,
    live_llm_allowlist: frozenset[tuple[str, str, int, str]] = DEFAULT_LIVE_LLM_ALLOWLIST,
    live_status_allowlist: frozenset[tuple[str, str, int, str]] = DEFAULT_LIVE_STATUS_ALLOWLIST,
    mock_allowlist: frozenset[tuple[str, str, int, str]] | None = None,
) -> GatewayConfig:
    env = os.environ if environ is None else environ
    mode_raw = env.get("GATEWAY_MODE", "mock")
    if mode_raw not in ALLOWED_GATEWAY_MODES:
        raise GatewayError("input", "GATEWAY_MODE must be 'mock' or 'live'")
    mode: Literal["mock", "live"] = "live" if mode_raw == "live" else "mock"

    listen = env.get("GATEWAY_LISTEN", "")
    _parse_endpoint_spec(listen)
    ipc_token = validate_ipc_token(env.get("GATEWAY_IPC_TOKEN", ""))

    peer_uid_raw = env.get("GATEWAY_ALLOWED_PEER_UID")
    allowed_peer_uid: int | None = None
    if peer_uid_raw is not None and peer_uid_raw != "":
        if not re.fullmatch(r"[0-9]{1,10}", peer_uid_raw):
            raise GatewayError("input", "GATEWAY_ALLOWED_PEER_UID must be a non-negative integer")
        allowed_peer_uid = int(peer_uid_raw)
        if allowed_peer_uid > 0xFFFFFFFF:
            raise GatewayError("input", "GATEWAY_ALLOWED_PEER_UID exceeds unsigned 32-bit range")

    llm_url = env.get("LLM_API_URL", "")
    status_url = env.get("STATUS_API_URL", "")

    if mode == "mock":
        if "LLM_API_KEY" in env:
            raise GatewayError("policy", "LLM_API_KEY must not be set in mock mode", blocked=True)
        llm_mock_allowed = DEFAULT_MOCK_LLM_ALLOWLIST if mock_allowlist is None else mock_allowlist
        status_mock_allowed = DEFAULT_MOCK_STATUS_ALLOWLIST if mock_allowlist is None else mock_allowlist
        llm_ep = parse_and_validate_url(llm_url, allowlist=llm_mock_allowed, require_https=False)
        status_ep = parse_and_validate_url(status_url, allowlist=status_mock_allowed, require_https=False)
        if llm_ep.scheme != "http" or status_ep.scheme != "http":
            raise GatewayError("policy", "Mock endpoints must use HTTP", blocked=True)
        api_key = None
    else:
        api_key = validate_api_key(env.get("LLM_API_KEY"))
        llm_ep = parse_and_validate_url(llm_url, allowlist=live_llm_allowlist, require_https=True)
        status_ep = parse_and_validate_url(status_url, allowlist=live_status_allowlist, require_https=True)

    return GatewayConfig(
        mode=mode,
        listen=listen,
        ipc_token=ipc_token,
        llm_endpoint=llm_ep,
        status_endpoint=status_ep,
        api_key=api_key,
        allowed_peer_uid=allowed_peer_uid,
    )


def main() -> int:
    try:
        config = load_gateway_config_from_env()
        service = GatewayService(config)
        server = GatewayServer(service)
        server.start()
    except GatewayError as err:
        ru_msg = _RU_CLI_ERROR_MESSAGES.get(err.reason, "Ошибка запуска шлюза")
        print(f"[ERROR] {err.reason}: {ru_msg}", file=sys.stderr)
        return 2
    except OSError:
        print("[ERROR] io: Не удалось запустить слушатель шлюза", file=sys.stderr)
        return 2

    print(f"[OK] Шлюз запущен на {server.endpoint} (режим={config.mode})", flush=True)
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        return 0
    finally:
        server.stop()


if __name__ == "__main__":
    raise SystemExit(main())

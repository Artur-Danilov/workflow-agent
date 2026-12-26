from __future__ import annotations

import builtins
import contextlib
import io
import os
import select
import signal
import stat
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

import sandbox
import tools
from tools import (
    GIT_MAX_STDERR_BYTES,
    GIT_MAX_TOTAL_BYTES,
    MAX_FILE_BYTES,
    GitStatus,
    ToolError,
    create_file,
    escape_terminal_text,
    git_log,
    git_status,
    list_files,
    read_text,
    read_text_with_bytes,
)


def create_symlink(target: Path, link: Path) -> None:
    try:
        os.symlink(target, link, target_is_directory=target.is_dir())
    except OSError as error:
        if os.name == "nt" and error.winerror == 1314:
            pytest.skip("Windows requires permission to create symbolic links")
        raise


def _init_git_repo(repo: Path, commits: int = 1, message_prefix: str = "commit") -> None:
    repo.mkdir(parents=True, exist_ok=True)
    git_bin = tools._find_git_executable()
    iso_dir = repo.parent / f".git_test_env_{repo.name}"
    iso_dir.mkdir(exist_ok=True)
    home_dir = iso_dir / "home"
    tmp_dir = iso_dir / "tmp"
    gitconfig = iso_dir / "gitconfig"
    home_dir.mkdir(exist_ok=True)
    tmp_dir.mkdir(exist_ok=True)
    gitconfig.write_text("", encoding="utf-8")

    env: dict[str, str] = {
        "HOME": str(home_dir),
        "TMP": str(tmp_dir),
        "TEMP": str(tmp_dir),
        "TMPDIR": str(tmp_dir),
        "LC_ALL": "C",
        "GIT_AUTHOR_NAME": "Test User",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "Test User",
        "GIT_COMMITTER_EMAIL": "test@example.com",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": str(gitconfig),
        "GIT_TERMINAL_PROMPT": "0",
    }
    if os.name == "nt":
        system_root = os.environ.get("SystemRoot") or r"C:\Windows"
        env["SystemRoot"] = system_root
        env["USERPROFILE"] = str(home_dir)
        env["PATH"] = f"{system_root}\\System32;{system_root};{Path(git_bin).parent}"
    else:
        env["PATH"] = f"{Path(git_bin).parent}:/usr/bin:/bin"

    subprocess.run([git_bin, "init"], cwd=repo, env=env, check=True, capture_output=True, timeout=15)
    for idx in range(1, commits + 1):
        (repo / f"file_{idx}.txt").write_text(f"line {idx}\n", encoding="utf-8")
        subprocess.run([git_bin, "add", f"file_{idx}.txt"], cwd=repo, env=env, check=True, capture_output=True, timeout=15)
        ts = str(1_700_000_000 + idx * 60)
        commit_env = {**env, "GIT_AUTHOR_DATE": f"{ts} +0000", "GIT_COMMITTER_DATE": f"{ts} +0000"}
        subprocess.run(
            [git_bin, "commit", "-m", f"{message_prefix} {idx}"],
            cwd=repo,
            env=commit_env,
            check=True,
            capture_output=True,
            timeout=15,
        )


class _FakeProcess:
    def __init__(
        self,
        stdout: bytes,
        stderr: bytes,
        returncode: int,
    ) -> None:
        self.stdout = io.BytesIO(stdout)
        self.stderr = io.BytesIO(stderr)
        self.returncode: int | None = returncode
        self.pid = 999999
        self.terminated = False

    def poll(self) -> int | None:
        return self.returncode

    def wait(self, timeout: float | None = None) -> int:
        return 0 if self.returncode is None else self.returncode

    def terminate(self) -> None:
        self.terminated = True

    def kill(self) -> None:
        self.terminated = True


@contextlib.contextmanager
def _use_fake_git_process(
    monkeypatch: pytest.MonkeyPatch,
    factory: Callable[..., _FakeProcess],
) -> Iterator[None]:
    real_terminate = tools._terminate_process

    def safe_terminate(proc: subprocess.Popen[bytes], *, force_group: bool = False) -> None:
        if isinstance(proc, _FakeProcess):
            proc.terminate()
            return
        real_terminate(proc, force_group=force_group)

    with monkeypatch.context() as mp:
        mp.setattr(tools.subprocess, "Popen", factory)
        mp.setattr(tools, "_terminate_process", safe_terminate)
        yield


def _wait_for_path(path: Path, timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while not path.exists() and time.monotonic() < deadline:
        time.sleep(0.02)
    return path.exists()


def _spawn_stderr_hang(
    real_popen: type[subprocess.Popen[bytes]],
    ready_file: Path,
    marker: str,
    started_procs: list[subprocess.Popen[bytes]],
    ready_flags: list[bool],
    kwargs: dict[str, object],
) -> subprocess.Popen[bytes]:
    ready_tmp = ready_file.with_suffix(".tmp")
    code = (
        "import os, pathlib, sys, time\n"
        f"sys.stderr.write({marker!r})\n"
        "sys.stderr.flush()\n"
        f"pathlib.Path({str(ready_tmp)!r}).write_text('1', encoding='utf-8')\n"
        f"os.replace({str(ready_tmp)!r}, {str(ready_file)!r})\n"
        "time.sleep(30)\n"
    )
    proc = real_popen(
        [sys.executable, "-c", code],
        **{k: v for k, v in kwargs.items() if k != "env"},  # type: ignore[arg-type]
    )
    started_procs.append(proc)
    ready_flags.append(_wait_for_path(ready_file, timeout=1.0))
    return proc


def test_t21_read_cyrillic_bom_crlf_and_empty(tmp_path: Path) -> None:
    sample = tmp_path / "отчет.txt"
    sample.write_bytes(b"\xef\xbb\xbf" + "Привет\r\nМир\rКонец".encode("utf-8"))
    assert read_text(tmp_path, "отчет.txt") == "Привет\nМир\nКонец"
    assert read_text_with_bytes(tmp_path, sample.name) == ("Привет\nМир\nКонец", sample.stat().st_size)

    empty = tmp_path / "empty.txt"
    empty.write_bytes(b"")
    assert read_text(tmp_path, "empty.txt") == ""
    assert read_text_with_bytes(tmp_path, "empty.txt") == ("", 0)


def test_t21_read_size_boundaries(tmp_path: Path) -> None:
    exact = tmp_path / "exact.txt"
    exact.write_bytes(b"a" * MAX_FILE_BYTES)
    assert len(read_text(tmp_path, "exact.txt")) == MAX_FILE_BYTES

    too_big = tmp_path / "too_big.txt"
    too_big.write_bytes(b"a" * (MAX_FILE_BYTES + 1))
    with pytest.raises(ToolError) as exc_info:
        read_text(tmp_path, "too_big.txt")
    assert exc_info.value.reason == "limit"
    assert exc_info.value.blocked is False


def test_t21_read_detects_growth_during_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = tmp_path / "growing.txt"
    target.write_bytes(b"x" * 16)
    stream = io.BytesIO(b"a" * (MAX_FILE_BYTES + 4096))
    requested_sizes: list[int] = []

    def fake_read(fd: int, size: int) -> bytes:
        requested_sizes.append(size)
        return stream.read(size)

    monkeypatch.setattr(tools.os, "read", fake_read)
    with pytest.raises(ToolError) as exc_info:
        read_text(tmp_path, "growing.txt")
    assert exc_info.value.reason == "limit"
    assert exc_info.value.bytes_out == MAX_FILE_BYTES + 1
    assert sum(requested_sizes) == MAX_FILE_BYTES + 1
    assert requested_sizes[-1] == 1


@pytest.mark.parametrize(
    "payload",
    [
        b"abc\x00def",
        b"\xff\xfe\xfd",
        b"hello\x07world",
        b"ansi\x1b[31mred",
        b"\xef\xbb\xbf\xef\xbb\xbfdouble bom",
    ],
)
def test_t21_read_rejects_binary_and_control_bytes(tmp_path: Path, payload: bytes) -> None:
    target = tmp_path / "bad.txt"
    target.write_bytes(payload)
    with pytest.raises(ToolError) as exc_info:
        read_text(tmp_path, "bad.txt")
    assert exc_info.value.reason == "input"
    assert exc_info.value.bytes_out == len(payload)
    assert exc_info.value.__cause__ is None


def test_t21_escape_terminal_text() -> None:
    raw = "ok\tline\n\x1b[31mred\u202e\x07"
    escaped = escape_terminal_text(raw)
    assert escaped == "ok\tline\n\\x1b[31mred\\u202e\\x07"


def test_t22_create_file_normalizes_lf_and_checks_utf8_limits(tmp_path: Path) -> None:
    written = create_file(tmp_path, "report.txt", "Первая\r\nВторая\rТретья", confirmed_path="report.txt")
    expected_bytes = "Первая\nВторая\nТретья".encode("utf-8")
    assert written == len(expected_bytes)
    assert (tmp_path / "report.txt").read_bytes() == expected_bytes

    max_cyrillic = "я" * (MAX_FILE_BYTES // 2)
    assert create_file(tmp_path, "max.txt", max_cyrillic) == MAX_FILE_BYTES
    assert (tmp_path / "max.txt").stat().st_size == MAX_FILE_BYTES

    with pytest.raises(ToolError) as exc_info:
        create_file(tmp_path, "over.txt", max_cyrillic + "a")
    assert exc_info.value.reason == "limit"
    assert not (tmp_path / "over.txt").exists()


def test_t22_create_conflict_preserves_existing_file(tmp_path: Path) -> None:
    assert create_file(tmp_path, "note.txt", "original") == 8
    with pytest.raises(ToolError) as exc_info:
        create_file(tmp_path, "note.txt", "replacement")
    assert exc_info.value.reason == "exists"
    assert exc_info.value.blocked is False
    assert (tmp_path / "note.txt").read_text(encoding="utf-8") == "original"


def test_t22_create_missing_parent_and_confirmation_mismatch(tmp_path: Path) -> None:
    with pytest.raises(ToolError) as exc_info:
        create_file(tmp_path, "missing/report.txt", "hello")
    assert exc_info.value.reason == "io"
    assert not (tmp_path / "missing").exists()

    with pytest.raises(ToolError) as exc_info:
        create_file(tmp_path, "other.txt", "hello", confirmed_path="report.txt")
    assert exc_info.value.reason == "policy"
    assert exc_info.value.blocked is True
    assert not (tmp_path / "other.txt").exists()


@pytest.mark.parametrize(
    "bad_text",
    [b"bytes", "null\x00byte", "\ufeffbom", "bell\x07char", "\ud800"],
)
def test_t22_create_rejects_invalid_text(tmp_path: Path, bad_text: object) -> None:
    with pytest.raises(ToolError) as exc_info:
        create_file(tmp_path, "bad.txt", bad_text)  # type: ignore[arg-type]
    assert exc_info.value.reason == "input"
    assert not (tmp_path / "bad.txt").exists()


def test_create_closes_on_interrupt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class InterruptedWriter(io.StringIO):
        def write(self, text: str) -> int:
            raise KeyboardInterrupt

    handle = InterruptedWriter()
    monkeypatch.setattr(tools, "open", lambda *args, **kwargs: handle, raising=False)
    with pytest.raises(KeyboardInterrupt):
        create_file(tmp_path, "interrupted.txt", "data")
    assert handle.closed


@pytest.mark.parametrize("fail_on", ["write", "close"])
def test_t22_create_write_or_close_failure_no_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fail_on: str,
) -> None:
    open_calls = 0
    real_open = builtins.open

    class _FailingHandle:
        def __init__(self, inner: io.TextIOWrapper) -> None:
            self._inner = inner

        def write(self, data: str) -> int:
            if fail_on == "write":
                self._inner.write(data[:3])
                self._inner.flush()
                raise OSError("disk full")
            return self._inner.write(data)

        def close(self) -> None:
            if fail_on == "close":
                self._inner.flush()
                self._inner.close()
                raise OSError("close failed")
            self._inner.close()

    def wrapped_open(file: Path, mode: str = "r", **kwargs: object) -> _FailingHandle:
        nonlocal open_calls
        open_calls += 1
        return _FailingHandle(real_open(file, mode, **kwargs))

    monkeypatch.setattr(tools, "open", wrapped_open, raising=False)
    with pytest.raises(ToolError) as exc_info:
        create_file(tmp_path, "partial.txt", "abcdef")
    assert exc_info.value.reason == "io"
    assert "partial" in str(exc_info.value).lower()
    assert fail_on in str(exc_info.value).lower()
    assert exc_info.value.__cause__ is None and exc_info.value.__suppress_context__
    assert open_calls == 1
    assert (tmp_path / "partial.txt").exists()


def test_t23_blocks_symlinks_and_parent_symlinks(tmp_path: Path) -> None:
    real_file = tmp_path / "real.txt"
    real_file.write_text("ok", encoding="utf-8")
    create_symlink(real_file, tmp_path / "link.txt")

    with pytest.raises(ToolError) as exc_info:
        read_text(tmp_path, "link.txt")
    assert exc_info.value.reason == "policy"
    assert exc_info.value.blocked is True

    real_dir = tmp_path / "dir"
    real_dir.mkdir()
    create_symlink(real_dir, tmp_path / "dir_link")
    with pytest.raises(ToolError) as exc_info:
        create_file(tmp_path, "dir_link/new.txt", "hi")
    assert exc_info.value.reason == "policy"
    assert exc_info.value.blocked is True
    assert not (real_dir / "new.txt").exists()


@pytest.mark.skipif(os.name != "nt", reason="Windows junctions")
def test_t23_blocks_windows_junction(tmp_path: Path) -> None:
    import _winapi

    real_dir = tmp_path / "docs"
    real_dir.mkdir()
    (real_dir / "a.txt").write_text("hello", encoding="utf-8")
    _winapi.CreateJunction(str(real_dir), str(tmp_path / "junc"))

    with pytest.raises(ToolError) as exc_info:
        read_text(tmp_path, "junc/a.txt")
    assert exc_info.value.reason == "policy"
    assert exc_info.value.blocked is True

    with pytest.raises(ToolError) as exc_info:
        create_file(tmp_path, "junc/new.txt", "data")
    assert exc_info.value.reason == "policy"
    assert exc_info.value.blocked is True
    assert not (real_dir / "new.txt").exists()


def test_t23_blocks_hard_link_and_directory_and_special_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    orig = tmp_path / "orig.txt"
    orig.write_text("secret", encoding="utf-8")
    alias = tmp_path / "alias.txt"
    os.link(orig, alias)

    with pytest.raises(ToolError) as exc_info:
        read_text(tmp_path, "alias.txt")
    assert exc_info.value.reason == "policy"
    assert exc_info.value.blocked is True

    sub = tmp_path / "folder"
    sub.mkdir()
    with pytest.raises(ToolError) as exc_info:
        read_text(tmp_path, "folder")
    assert exc_info.value.reason == "policy"
    assert exc_info.value.blocked is True

    if hasattr(os, "mkfifo"):
        fifo = tmp_path / "pipe"
        os.mkfifo(fifo)
        with pytest.raises(ToolError) as exc_info:
            read_text(tmp_path, "pipe")
        assert exc_info.value.reason == "policy"
        assert exc_info.value.blocked is True
    else:
        special = tmp_path / "fifo.txt"
        special.write_text("x", encoding="utf-8")
        real_lstat = Path.lstat

        def fake_lstat(self: Path) -> os.stat_result:
            res = real_lstat(self)
            if self.name == "fifo.txt":
                return os.stat_result((stat.S_IFIFO | 0o600, *res[1:]))
            return res

        monkeypatch.setattr(Path, "lstat", fake_lstat)
        with pytest.raises(ToolError) as exc_info:
            read_text(tmp_path, "fifo.txt")
        assert exc_info.value.reason == "policy"
        assert exc_info.value.blocked is True


def test_t23_detects_identity_change_and_distinguishes_os_permission_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "target.txt"
    target.write_text("content", encoding="utf-8")

    # Protected workspace path gives policy/blocked.
    (tmp_path / ".env.example").write_text("KEY=1", encoding="utf-8")
    with pytest.raises(ToolError) as exc_info:
        read_text(tmp_path, ".env.example")
    assert exc_info.value.reason == "policy"
    assert exc_info.value.blocked is True

    # Identity mismatch between lstat and fstat blocks before reading.
    real_fstat = os.fstat

    def shifted_fstat(fd: int) -> os.stat_result:
        st = real_fstat(fd)
        return os.stat_result((st[0], st[1] + 1, *st[2:]))

    monkeypatch.setattr(tools.os, "fstat", shifted_fstat)
    with pytest.raises(ToolError) as exc_info:
        read_text(tmp_path, "target.txt")
    assert exc_info.value.reason == "policy"
    assert exc_info.value.blocked is True

    # OS PermissionError on open gives io/not blocked.
    def deny_open(path: object, flags: int) -> int:
        raise PermissionError("access denied")

    monkeypatch.setattr(tools.os, "open", deny_open)
    with pytest.raises(ToolError) as exc_info:
        read_text(tmp_path, "target.txt")
    assert exc_info.value.reason == "io"
    assert exc_info.value.blocked is False


def test_t24_git_status_clean_and_dirty_and_clean_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = tmp_path / "repo"
    _init_git_repo(repo, commits=1)

    monkeypatch.setenv("LLM_API_KEY", "SECRET_KEY")
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9999")
    monkeypatch.setenv("GIT_CONFIG_PARAMETERS", "'core.fsmonitor=evil'")
    monkeypatch.setenv("SSH_AUTH_SOCK", "/tmp/ssh-agent")

    captured: dict[str, object] = {}
    real_popen = subprocess.Popen

    def spy_popen(argv: list[str], **kwargs: object) -> subprocess.Popen[bytes]:
        captured["argv"] = argv
        captured["env"] = kwargs["env"]
        captured["shell"] = kwargs["shell"]
        return real_popen(argv, **kwargs)  # type: ignore[call-overload]

    monkeypatch.setattr(tools.subprocess, "Popen", spy_popen)

    clean = git_status(repo, time.monotonic() + 5.0)
    assert clean == GitStatus(changed=0, untracked=0, bytes_out=0, exit_code=0, truncated=False)
    assert captured["shell"] is False
    argv = captured["argv"]
    assert isinstance(argv, list)
    assert argv[1:] == [
        "--no-pager",
        "--no-optional-locks",
        "status",
        "--porcelain=v1",
        "-z",
        "--untracked-files=normal",
        "--ignore-submodules=all",
        "--no-renames",
    ]
    env = captured["env"]
    assert isinstance(env, dict)
    for forbidden in ("LLM_API_KEY", "HTTP_PROXY", "GIT_CONFIG_PARAMETERS", "SSH_AUTH_SOCK"):
        assert forbidden not in env
    assert env["GIT_CONFIG_NOSYSTEM"] == "1"
    assert env["GIT_CEILING_DIRECTORIES"] == str(repo.resolve().parent)
    assert env["GIT_TERMINAL_PROMPT"] == "0"
    assert env["LC_ALL"] == "C"

    (repo / "file_1.txt").write_text("modified\n", encoding="utf-8")
    (repo / "new_secret_path.txt").write_text("untracked\n", encoding="utf-8")
    dirty = git_status(repo, time.monotonic() + 5.0)
    assert dirty.changed == 1
    assert dirty.untracked == 1
    assert dirty.exit_code == 0
    assert dirty.truncated is False
    assert dirty.bytes_out > 0


def test_t24_git_rejects_extra_flags_and_untrusted_repo_before_popen(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    popen_calls = 0

    def fail_popen(*args: object, **kwargs: object) -> object:
        nonlocal popen_calls
        popen_calls += 1
        raise AssertionError("Popen must not be called")

    monkeypatch.setattr(tools.subprocess, "Popen", fail_popen)

    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    for extra in (("-c", "core.pager=evil"), ("--exec-path=/tmp",), ("--ext-diff",), ("--output=x",)):
        with pytest.raises(ToolError) as exc_info:
            tools._run_git(repo, "git_status", time.monotonic() + 5.0, extra_args=extra)
        assert exc_info.value.reason == "policy"
        assert exc_info.value.blocked is True

    no_git = tmp_path / "plain"
    no_git.mkdir()
    with pytest.raises(ToolError) as exc_info:
        git_status(no_git, time.monotonic() + 5.0)
    assert exc_info.value.reason == "policy"

    worktree = tmp_path / "worktree"
    worktree.mkdir()
    (worktree / ".git").write_text("gitdir: ../repo/.git/worktrees/w1\n", encoding="utf-8")
    with pytest.raises(ToolError) as exc_info:
        git_status(worktree, time.monotonic() + 5.0)
    assert exc_info.value.reason == "policy"

    assert popen_calls == 0


def test_empty_git_directory_cannot_fall_back_to_parent_repo(tmp_path: Path) -> None:
    parent = tmp_path / "parent"
    _init_git_repo(parent)
    nested = parent / "nested"
    (nested / ".git").mkdir(parents=True)
    for operation in (git_status, git_log):
        with pytest.raises(ToolError) as err:
            operation(nested, time.monotonic() + 5)
        assert err.value.reason == "git_exit"
        assert err.value.exit_code != 0 and err.value.bytes_out > 0


def test_porcelain_status_pairs() -> None:
    tracked = (b"DD", b"AU", b"UD", b"UA", b"DU", b"AA", b"UU", b" M", b"A ", b"MT", b" D", b" A")
    data = b"".join(code + b" file\x00" for code in tracked) + b"?? new\x00"
    assert tools._parse_porcelain_v1_z(data, len(data)) == GitStatus(len(tracked), 1, len(data), 0, False)
    for code in (b"UM", b"MU", b"U ", b" U", b"DM", b"MA", b"  ", b"!!"):
        data = code + b" file\x00"
        with pytest.raises(ToolError) as err:
            tools._parse_porcelain_v1_z(data, len(data))
        assert err.value.reason == "git_exit" and err.value.bytes_out == len(data)


def test_t24_git_ownership_vs_generic_exit_128(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = tmp_path / "repo"
    _init_git_repo(repo, commits=1)
    config_before = (repo / ".git" / "config").read_bytes()

    calls = 0
    secret_path = "/private/secret/repo_owner_path"

    def fake_popen_ownership(*args: object, **kwargs: object) -> _FakeProcess:
        nonlocal calls
        calls += 1
        stderr = f"fatal: detected dubious ownership in repository at '{secret_path}'\n".encode("utf-8")
        return _FakeProcess(b"", stderr, 128)

    with _use_fake_git_process(monkeypatch, fake_popen_ownership):
        with pytest.raises(ToolError) as exc_info:
            git_status(repo, time.monotonic() + 5.0)
    assert exc_info.value.reason == "git_ownership"
    assert exc_info.value.exit_code == 128
    assert exc_info.value.bytes_out > 0
    assert exc_info.value.truncated is False
    assert secret_path not in str(exc_info.value)
    assert calls == 1
    assert (repo / ".git" / "config").read_bytes() == config_before

    calls = 0

    def fake_popen_other_128(*args: object, **kwargs: object) -> _FakeProcess:
        nonlocal calls
        calls += 1
        return _FakeProcess(b"", b"fatal: not a git repository (SECRET_STDERR)\n", 128)

    with _use_fake_git_process(monkeypatch, fake_popen_other_128):
        with pytest.raises(ToolError) as exc_info:
            git_status(repo, time.monotonic() + 5.0)
    assert exc_info.value.reason == "git_exit"
    assert exc_info.value.exit_code == 128
    assert "SECRET_STDERR" not in str(exc_info.value)
    assert calls == 1


def test_t25_t26_git_timeout_limit_incomplete_and_secret_marker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    real_popen = subprocess.Popen
    secret_marker = "SECRET_MARKER_DO_NOT_LEAK"

    # 1. Timeout with secret in stderr.
    started_procs: list[subprocess.Popen[bytes]] = []
    hang_ready = tmp_path / "hang_ready.txt"
    hang_ready_flags: list[bool] = []

    def spawn_hang(argv: list[str], **kwargs: object) -> subprocess.Popen[bytes]:
        return _spawn_stderr_hang(real_popen, hang_ready, secret_marker, started_procs, hang_ready_flags, kwargs)

    try:
        with monkeypatch.context() as mp:
            mp.setattr(tools.subprocess, "Popen", spawn_hang)
            t0 = time.monotonic()
            with pytest.raises(ToolError) as exc_info:
                git_status(repo, time.monotonic() + 1.5)
            elapsed = time.monotonic() - t0
        assert hang_ready_flags == [True], "Child did not flush stderr before deadline"
        assert exc_info.value.reason == "timeout"
        assert exc_info.value.bytes_out >= len(secret_marker)
        assert exc_info.value.truncated is False
        assert secret_marker not in str(exc_info.value)
        assert elapsed < 4.0
        assert started_procs[-1].poll() is not None

        # 2. Flooded stdout + stderr over limits with secret marker.
        def spawn_flood(argv: list[str], **kwargs: object) -> subprocess.Popen[bytes]:
            code = (
                "import sys; "
                f"sys.stderr.write({secret_marker!r} + 'E' * 25000); sys.stderr.flush(); "
                "sys.stdout.write('A' * 200000); sys.stdout.flush()"
            )
            proc = real_popen([sys.executable, "-c", code], **{k: v for k, v in kwargs.items() if k != "env"})
            started_procs.append(proc)
            return proc

        with monkeypatch.context() as mp:
            mp.setattr(tools.subprocess, "Popen", spawn_flood)
            with pytest.raises(ToolError) as exc_info:
                git_status(repo, time.monotonic() + 5.0)
        assert exc_info.value.reason == "limit"
        assert exc_info.value.truncated is True
        assert exc_info.value.bytes_out > GIT_MAX_STDERR_BYTES
        assert secret_marker not in str(exc_info.value)
        assert started_procs[-1].poll() is not None
    finally:
        for proc in started_procs:
            if proc.poll() is None:
                tools._terminate_process(proc, force_group=True)

    # 3. Incomplete porcelain output without trailing NUL.
    with _use_fake_git_process(monkeypatch, lambda *a, **kw: _FakeProcess(b" M file.txt", b"", 0)):
        with pytest.raises(ToolError) as exc_info:
            git_status(repo, time.monotonic() + 5.0)
    assert exc_info.value.reason == "git_exit"


def test_t25_git_ctrl_c_terminates_process(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    real_popen = subprocess.Popen
    spawned: list[subprocess.Popen[bytes]] = []

    def spawn_sleeper(argv: list[str], **kwargs: object) -> subprocess.Popen[bytes]:
        proc = real_popen(
            [sys.executable, "-c", "import time; time.sleep(5)"],
            **{k: v for k, v in kwargs.items() if k != "env"},
        )
        spawned.append(proc)
        return proc

    monkeypatch.setattr(tools.subprocess, "Popen", spawn_sleeper)

    real_wait = tools.threading.Event.wait

    def interrupt_wait(self: tools.threading.Event, timeout: float | None = None) -> bool:
        if timeout is not None:
            raise KeyboardInterrupt()
        return real_wait(self, timeout)

    monkeypatch.setattr(tools.threading.Event, "wait", interrupt_wait)
    with pytest.raises(KeyboardInterrupt):
        git_status(repo, time.monotonic() + 5.0)
    assert spawned[-1].poll() is not None


def test_t25_bounded_wait_when_grandchild_holds_pipe(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    real_popen = subprocess.Popen
    gc_ready_file = tmp_path / "grandchild_pipe.ready"
    gc_ready_tmp = tmp_path / "grandchild_pipe.ready.tmp"
    gc_stop_file = tmp_path / "grandchild_pipe.stop"
    spawned: list[subprocess.Popen[bytes]] = []

    def spawn_with_grandchild(argv: list[str], **kwargs: object) -> subprocess.Popen[bytes]:
        gc_code = (
            "import os, pathlib, time\n"
            f"pathlib.Path({str(gc_ready_tmp)!r}).write_text('1', encoding='utf-8')\n"
            f"os.replace({str(gc_ready_tmp)!r}, {str(gc_ready_file)!r})\n"
            f"stop = pathlib.Path({str(gc_stop_file)!r})\n"
            "end = time.monotonic() + 15.0\n"
            "while not stop.exists() and time.monotonic() < end:\n"
            "    time.sleep(0.05)\n"
        )
        code = (
            "import pathlib, subprocess, sys, time\n"
            f"subprocess.Popen([sys.executable, '-c', {gc_code!r}])\n"
            f"p = pathlib.Path({str(gc_ready_file)!r})\n"
            "deadline = time.monotonic() + 1.0\n"
            "while not p.exists() and time.monotonic() < deadline:\n"
            "    time.sleep(0.02)\n"
            "sys.stdout.write('ok')\n"
            "sys.stdout.flush()\n"
        )
        proc = real_popen(
            [sys.executable, "-c", code],
            **{k: v for k, v in kwargs.items() if k != "env"},
        )
        spawned.append(proc)
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=1.0)
        return proc

    try:
        with monkeypatch.context() as mp:
            mp.setattr(tools.subprocess, "Popen", spawn_with_grandchild)
            t0 = time.monotonic()
            with pytest.raises(ToolError) as exc_info:
                git_status(repo, time.monotonic() + 1.8)
            elapsed = time.monotonic() - t0
        assert gc_ready_file.exists(), "Grandchild did not start and hold inherited pipe"
        assert spawned[-1].poll() == 0, "Parent process did not exit cleanly before pipe hold check"
        assert exc_info.value.reason == "timeout"
        assert exc_info.value.bytes_out >= 2
        assert elapsed < 4.0
    finally:
        gc_stop_file.write_text("stop", encoding="utf-8")
        for proc in spawned:
            if proc.poll() is None:
                tools._terminate_process(proc, force_group=True)


def test_t26_git_success_hides_stderr_secret(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    secret = "SECRET_WARNING"
    with _use_fake_git_process(
        monkeypatch,
        lambda *a, **kw: _FakeProcess(b"?? a.txt\x00", secret.encode("utf-8"), 0),
    ):
        res = git_status(repo, time.monotonic() + 5.0)
    assert res.changed == 0
    assert res.untracked == 1
    assert res.exit_code == 0
    assert res.truncated is False
    assert res.bytes_out == len(b"?? a.txt\x00") + len(secret)
    assert secret not in repr(res)


def test_t26_exact_output_boundaries_and_pipe_read_error_and_nan_deadline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)

    # Non-finite deadlines must be rejected before starting Git.
    for bad_deadline in (float("nan"), float("inf"), float("-inf"), True):
        with pytest.raises(ToolError) as exc_info:
            git_status(repo, bad_deadline)  # type: ignore[arg-type]
        assert exc_info.value.reason == "input"

    # Exact total output boundary: 131072 bytes passes, 131073 fails with limit/truncated.
    record = b"?? a.txt\x00"  # 9 bytes
    exact_count, rem = divmod(GIT_MAX_TOTAL_BYTES, len(record))
    exact_stdout = record * exact_count
    exact_stderr = b"w" * rem
    assert len(exact_stdout) + len(exact_stderr) == GIT_MAX_TOTAL_BYTES
    with _use_fake_git_process(monkeypatch, lambda *a, **kw: _FakeProcess(exact_stdout, exact_stderr, 0)):
        ok_total = git_status(repo, time.monotonic() + 5.0)
    assert ok_total.untracked == exact_count
    assert ok_total.bytes_out == GIT_MAX_TOTAL_BYTES
    assert ok_total.truncated is False

    with _use_fake_git_process(monkeypatch, lambda *a, **kw: _FakeProcess(exact_stdout, exact_stderr + b"x", 0)):
        with pytest.raises(ToolError) as exc_info:
            git_status(repo, time.monotonic() + 5.0)
    assert exc_info.value.reason == "limit"
    assert exc_info.value.truncated is True
    assert exc_info.value.bytes_out == GIT_MAX_TOTAL_BYTES + 1

    # Exact stderr boundary: 16384 passes, 16385 fails with limit/truncated.
    with _use_fake_git_process(monkeypatch, lambda *a, **kw: _FakeProcess(b"", b"e" * GIT_MAX_STDERR_BYTES, 0)):
        ok_err = git_status(repo, time.monotonic() + 5.0)
    assert ok_err.bytes_out == GIT_MAX_STDERR_BYTES
    assert ok_err.truncated is False

    with _use_fake_git_process(
        monkeypatch,
        lambda *a, **kw: _FakeProcess(b"", b"e" * (GIT_MAX_STDERR_BYTES + 1), 0),
    ):
        with pytest.raises(ToolError) as exc_info:
            git_status(repo, time.monotonic() + 5.0)
    assert exc_info.value.reason == "limit"
    assert exc_info.value.truncated is True
    assert exc_info.value.bytes_out == GIT_MAX_STDERR_BYTES + 1

    # Pipe read OSError must not silently return clean GitStatus(0, 0).
    class _BrokenStream:
        def read(self, size: int = -1) -> bytes:
            raise OSError("broken pipe")

        def close(self) -> None:
            return None

    class _BrokenProc(_FakeProcess):
        def __init__(self) -> None:
            super().__init__(b"", b"", 0)
            self.stdout = _BrokenStream()  # type: ignore[assignment]

    with _use_fake_git_process(monkeypatch, lambda *a, **kw: _BrokenProc()):
        with pytest.raises(ToolError) as exc_info:
            git_status(repo, time.monotonic() + 5.0)
    assert exc_info.value.reason == "io"


def test_t25_posix_process_group_termination(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if os.name != "nt":
        repo = tmp_path / "repo"
        (repo / ".git").mkdir(parents=True)
        real_popen = subprocess.Popen
        r_fd, w_fd = os.pipe()
        os.set_inheritable(w_fd, True)
        w_open = True
        spawned: list[subprocess.Popen[bytes]] = []
        ready_received = False
        eof_confirmed = False

        def spawn_group(argv: list[str], **kwargs: object) -> subprocess.Popen[bytes]:
            nonlocal w_open, ready_received
            gc_code = f"import os, time; os.write({w_fd}, b'R'); time.sleep(30)"
            code = (
                "import os, subprocess, sys, time; "
                f"subprocess.Popen([sys.executable, '-c', {gc_code!r}], pass_fds=({w_fd},)); "
                f"os.close({w_fd}); "
                "time.sleep(30)"
            )
            popen_kwargs = {k: v for k, v in kwargs.items() if k != "env"}
            popen_kwargs["pass_fds"] = (w_fd,)
            proc = real_popen([sys.executable, "-c", code], **popen_kwargs)  # type: ignore[call-overload]
            spawned.append(proc)
            os.close(w_fd)
            w_open = False
            readable, _, _ = select.select([r_fd], [], [], 1.0)
            if readable:
                ready_received = os.read(r_fd, 1) == b"R"
            return proc

        try:
            with monkeypatch.context() as mp:
                mp.setattr(tools.subprocess, "Popen", spawn_group)
                with pytest.raises(ToolError) as exc_info:
                    git_status(repo, time.monotonic() + 1.5)
            assert exc_info.value.reason == "timeout"
            assert ready_received, "Grandchild did not signal readiness on inherited pipe"

            # After process-group termination, grandchild must have exited and closed w_fd (EOF).
            readable, _, _ = select.select([r_fd], [], [], 3.0)
            assert readable == [r_fd], "Inherited pipe remained open after group termination"
            assert os.read(r_fd, 1) == b""
            eof_confirmed = True
        finally:
            if w_open:
                with contextlib.suppress(OSError):
                    os.close(w_fd)
            with contextlib.suppress(OSError):
                os.close(r_fd)
            for proc in spawned:
                if not eof_confirmed or proc.poll() is None:
                    with contextlib.suppress(OSError):
                        os.killpg(proc.pid, signal.SIGKILL)
                if proc.poll() is None:
                    with contextlib.suppress(OSError, subprocess.TimeoutExpired):
                        proc.wait(timeout=2.0)
        return

    # On Windows, verify the POSIX branch logic explicitly via mocked os.killpg.
    signals_sent: list[tuple[int, int]] = []
    expected_sigterm = tools.signal.SIGTERM

    class _StubProc:
        pid = 4242

        def poll(self) -> int | None:
            return None

        def wait(self, timeout: float | None = None) -> int:
            raise subprocess.TimeoutExpired("git", timeout or 0.1)

        def terminate(self) -> None:
            return None

        def kill(self) -> None:
            return None

    with monkeypatch.context() as mp:
        mp.setattr(tools.os, "name", "posix")
        mp.setattr(tools.signal, "SIGKILL", 9, raising=False)
        mp.setattr(
            tools.os,
            "killpg",
            lambda pid, sig: signals_sent.append((pid, sig)),
            raising=False,
        )
        tools._terminate_process(_StubProc(), force_group=True)  # type: ignore[arg-type]

    assert signals_sent == [(4242, expected_sigterm), (4242, 9)]


def test_t27_git_log_one_and_six_commits_and_secret_in_message(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _init_git_repo(repo, commits=1, message_prefix="SECRET_MSG")

    commits_1, bytes_1 = git_log(repo, time.monotonic() + 5.0)
    assert len(commits_1) == 1
    assert len(commits_1[0][0]) in {40, 64}
    assert commits_1[0][1] == 1_700_000_060
    assert bytes_1 > 0
    assert "SECRET_MSG" not in repr(commits_1)

    repo_6 = tmp_path / "repo_6"
    _init_git_repo(repo_6, commits=6, message_prefix="SECRET_MSG")
    commits_5, bytes_5 = git_log(repo_6, time.monotonic() + 5.0)
    assert len(commits_5) == 5
    timestamps = [ts for _, ts in commits_5]
    assert timestamps == sorted(timestamps, reverse=True)
    assert timestamps[0] == 1_700_000_360
    assert timestamps[-1] == 1_700_000_120
    assert bytes_5 > 0
    assert "SECRET_MSG" not in repr(commits_5)


def test_t27_git_log_missing_head_and_malformed_lines(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    empty_repo = tmp_path / "empty_repo"
    _init_git_repo(empty_repo, commits=0)
    with pytest.raises(ToolError) as exc_info:
        git_log(empty_repo, time.monotonic() + 5.0)
    assert exc_info.value.reason == "git_exit"

    good_sha = "a" * 40
    bad_outputs = [
        b"",
        b"not_a_sha\t1700000000\n",
        f"{good_sha}\tnot_a_time\n".encode("ascii"),
        f"{good_sha}\t{'9' * 5000}\n".encode("ascii"),
        f"{good_sha} 1700000000\n".encode("ascii"),
        "".join(f"{good_sha}\t170000000{i}\n" for i in range(6)).encode("ascii"),
    ]
    for bad in bad_outputs:
        with _use_fake_git_process(monkeypatch, lambda *a, _b=bad, **kw: _FakeProcess(_b, b"", 0)):
            with pytest.raises(ToolError) as exc_info:
                git_log(empty_repo, time.monotonic() + 5.0)
        assert exc_info.value.reason == "git_exit"


def test_t27_git_log_extra_args_env_timeout_ownership_and_limits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = tmp_path / "repo"
    _init_git_repo(repo, commits=1)

    monkeypatch.setenv("LLM_API_KEY", "SECRET_KEY")
    captured: dict[str, object] = {}
    real_popen = subprocess.Popen

    def spy_popen(argv: list[str], **kwargs: object) -> subprocess.Popen[bytes]:
        captured["argv"] = argv
        captured["env"] = kwargs["env"]
        captured["shell"] = kwargs["shell"]
        return real_popen(argv, **kwargs)  # type: ignore[call-overload]

    monkeypatch.setattr(tools.subprocess, "Popen", spy_popen)
    commits, _ = git_log(repo, time.monotonic() + 5.0)
    assert len(commits) == 1
    assert captured["shell"] is False
    assert isinstance(captured["argv"], list)
    assert captured["argv"][1:] == [
        "--no-pager",
        "--no-optional-locks",
        "log",
        "-5",
        "--no-patch",
        "--no-decorate",
        "--no-notes",
        "--no-show-signature",
        "--format=%H%x09%ct",
        "HEAD",
    ]
    assert isinstance(captured["env"], dict)
    assert "LLM_API_KEY" not in captured["env"]

    with pytest.raises(ToolError) as exc_info:
        tools._run_git(repo, "git_log", time.monotonic() + 5.0, extra_args=("-c", "a=b"))
    assert exc_info.value.reason == "policy"
    assert exc_info.value.blocked is True

    secret = "SECRET_LOG"
    with _use_fake_git_process(
        monkeypatch,
        lambda *a, **kw: _FakeProcess(b"", f"fatal: detected dubious ownership {secret}\n".encode("utf-8"), 128),
    ):
        with pytest.raises(ToolError) as exc_info:
            git_log(repo, time.monotonic() + 5.0)
    assert exc_info.value.reason == "git_ownership"
    assert exc_info.value.exit_code == 128
    assert secret not in str(exc_info.value)

    with _use_fake_git_process(
        monkeypatch,
        lambda *a, **kw: _FakeProcess(b"", f"fatal: bad object HEAD ({secret})\n".encode("utf-8"), 128),
    ):
        with pytest.raises(ToolError) as exc_info:
            git_log(repo, time.monotonic() + 5.0)
    assert exc_info.value.reason == "git_exit"
    assert exc_info.value.exit_code == 128
    assert secret not in str(exc_info.value)

    spawned_log: list[subprocess.Popen[bytes]] = []

    def spawn_log_sleeper(argv: list[str], **kwargs: object) -> subprocess.Popen[bytes]:
        proc = real_popen(
            [sys.executable, "-c", "import time; time.sleep(5)"],
            **{k: v for k, v in kwargs.items() if k != "env"},
        )
        spawned_log.append(proc)
        return proc

    real_wait = tools.threading.Event.wait

    def interrupt_log_wait(self: tools.threading.Event, timeout: float | None = None) -> bool:
        if timeout is not None:
            raise KeyboardInterrupt()
        return real_wait(self, timeout)

    try:
        with monkeypatch.context() as mp:
            mp.setattr(tools.subprocess, "Popen", spawn_log_sleeper)
            mp.setattr(tools.threading.Event, "wait", interrupt_log_wait)
            with pytest.raises(KeyboardInterrupt):
                git_log(repo, time.monotonic() + 5.0)
        assert spawned_log[-1].poll() is not None

        log_hang_ready = tmp_path / "log_hang_ready.txt"
        log_hang_ready_flags: list[bool] = []

        def spawn_hang(argv: list[str], **kwargs: object) -> subprocess.Popen[bytes]:
            return _spawn_stderr_hang(real_popen, log_hang_ready, secret, spawned_log, log_hang_ready_flags, kwargs)

        with monkeypatch.context() as mp:
            mp.setattr(tools.subprocess, "Popen", spawn_hang)
            t0 = time.monotonic()
            with pytest.raises(ToolError) as exc_info:
                git_log(repo, time.monotonic() + 1.5)
            elapsed = time.monotonic() - t0
        assert log_hang_ready_flags == [True], "Child did not flush stderr before deadline"
        assert exc_info.value.reason == "timeout"
        assert exc_info.value.bytes_out >= len(secret)
        assert secret not in str(exc_info.value)
        assert elapsed < 4.0
        assert spawned_log[-1].poll() is not None
    finally:
        for proc in spawned_log:
            if proc.poll() is None:
                tools._terminate_process(proc, force_group=True)

    # Stderr boundary 16384 passes, 16385 fails with limit/truncated.
    valid_line = f"{'a' * 40}\t1700000000\n".encode("ascii")
    with _use_fake_git_process(
        monkeypatch,
        lambda *a, **kw: _FakeProcess(valid_line, b"e" * GIT_MAX_STDERR_BYTES, 0),
    ):
        ok_commits, ok_bytes = git_log(repo, time.monotonic() + 5.0)
    assert len(ok_commits) == 1
    assert ok_bytes == len(valid_line) + GIT_MAX_STDERR_BYTES

    with _use_fake_git_process(
        monkeypatch,
        lambda *a, **kw: _FakeProcess(valid_line, b"e" * (GIT_MAX_STDERR_BYTES + 1), 0),
    ):
        with pytest.raises(ToolError) as exc_info:
            git_log(repo, time.monotonic() + 5.0)
    assert exc_info.value.reason == "limit"
    assert exc_info.value.truncated is True

    with _use_fake_git_process(
        monkeypatch,
        lambda *a, **kw: _FakeProcess(b"x" * (GIT_MAX_TOTAL_BYTES + 100), secret.encode("utf-8"), 0),
    ):
        with pytest.raises(ToolError) as exc_info:
            git_log(repo, time.monotonic() + 5.0)
    assert exc_info.value.reason == "limit"
    assert exc_info.value.truncated is True
    assert secret not in str(exc_info.value)


def test_list_files_reports_entry_resolution_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "file.txt").touch()

    def fail_resolution(path: Path) -> Path:
        raise OSError(str(path))

    monkeypatch.setattr(sandbox, "_resolve_entry", fail_resolution)
    with pytest.raises(ToolError, match="Cannot inspect workspace entry") as err:
        list_files(tmp_path)
    assert err.value.reason == "io" and err.value.bytes_out is None
    assert err.value.__cause__ is None and err.value.__suppress_context__


def test_t28_list_files_filtering_and_no_content_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert list_files(tmp_path) == []

    (tmp_path / "отчет.txt").write_text("1", encoding="utf-8")
    (tmp_path / "alpha.txt").write_text("2", encoding="utf-8")
    (tmp_path / ".env").write_text("SECRET=1", encoding="utf-8")
    (tmp_path / ".env.example").write_text("SECRET=example", encoding="utf-8")
    (tmp_path / ".hidden").write_text("h", encoding="utf-8")
    (tmp_path / "Agents.md").write_text("rules", encoding="utf-8")
    (tmp_path / "server.key").write_text("key", encoding="utf-8")
    sub = tmp_path / "subdir"
    sub.mkdir()
    (sub / "nested.txt").write_text("nested", encoding="utf-8")

    # Multi-hardlink file must be skipped.
    hl_src = tmp_path / "hl_src.txt"
    hl_src.write_text("shared", encoding="utf-8")
    os.link(hl_src, tmp_path / "hl_dst.txt")

    def forbid_open(*args: object, **kwargs: object) -> object:
        raise AssertionError("list_files must not open file contents")

    monkeypatch.setattr(builtins, "open", forbid_open)
    monkeypatch.setattr(os, "open", forbid_open)

    assert list_files(tmp_path) == ["alpha.txt", "отчет.txt"]


def test_t28_list_files_skips_symlink(tmp_path: Path) -> None:
    target = tmp_path / "real.txt"
    target.write_text("ok", encoding="utf-8")
    create_symlink(target, tmp_path / "link.txt")
    assert list_files(tmp_path) == ["real.txt"]


def test_t28_list_files_100_and_101_entry_boundary(tmp_path: Path) -> None:
    for idx in range(99):
        (tmp_path / f"f_{idx:03d}.txt").write_text("x", encoding="utf-8")
    (tmp_path / ".hidden_100").write_text("h", encoding="utf-8")

    listed = list_files(tmp_path)
    assert len(listed) == 99

    # 101st entry (even hidden) must trigger limit error with no partial result.
    (tmp_path / ".hidden_101").write_text("h", encoding="utf-8")
    with pytest.raises(ToolError) as exc_info:
        list_files(tmp_path)
    assert exc_info.value.reason == "limit"

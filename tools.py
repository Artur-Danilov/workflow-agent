import errno
import math
import os
import shutil
import signal
import stat
import subprocess
import tempfile
import threading
import time
import unicodedata
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from sandbox import resolve_safe_path, resolve_workspace, validate_tool_path

MAX_FILE_BYTES = 65_536
MAX_LIST_ENTRIES = 100
GIT_TIMEOUT_SECONDS = 5.0
GIT_MAX_TOTAL_BYTES = 128 * 1024
GIT_MAX_STDERR_BYTES = 16 * 1024
_READ_CHUNK_BYTES = 4096
_JOIN_TIMEOUT_SECONDS = 0.25
_KILL_WAIT_SECONDS = 0.5
_HEX_CHARS = frozenset("0123456789abcdef")
_UNMERGED_STATUSES = {b"DD", b"AU", b"UD", b"UA", b"DU", b"AA", b"UU"}
_TRACKED_STATUSES = {
    b" M", b" T", b" D", b" A",
    b"M ", b"MM", b"MT", b"MD",
    b"T ", b"TM", b"TT", b"TD",
    b"A ", b"AM", b"AT", b"AD",
    b"D ",
}

_GIT_OP_ARGS: dict[str, tuple[str, ...]] = {
    "git_status": (
        "status",
        "--porcelain=v1",
        "-z",
        "--untracked-files=normal",
        "--ignore-submodules=all",
        "--no-renames",
    ),
    "git_log": (
        "log",
        "-5",
        "--no-patch",
        "--no-decorate",
        "--no-notes",
        "--no-show-signature",
        "--format=%H%x09%ct",
        "HEAD",
    ),
}
_GIT_BASE_ARGS = ("--no-pager", "--no-optional-locks")


@dataclass(frozen=True)
class GitStatus:
    changed: int
    untracked: int
    bytes_out: int
    exit_code: int
    truncated: bool


class ToolError(Exception):
    def __init__(
        self,
        reason: str,
        message: str,
        *,
        blocked: bool = False,
        exit_code: int | None = None,
        bytes_out: int | None = None,
        truncated: bool = False,
    ) -> None:
        super().__init__(message)
        self.reason = reason
        self.blocked = blocked
        self.exit_code = exit_code
        self.bytes_out = bytes_out
        self.truncated = truncated


def escape_terminal_text(text: str) -> str:
    if not isinstance(text, str):
        raise ToolError("input", "Text to escape must be a string")
    out: list[str] = []
    for char in text:
        if char in {"\n", "\t"}:
            out.append(char)
            continue
        category = unicodedata.category(char)
        if category in {"Cc", "Cf", "Cs"}:
            code = ord(char)
            if code <= 0xFF:
                out.append(f"\\x{code:02x}")
            elif code <= 0xFFFF:
                out.append(f"\\u{code:04x}")
            else:
                out.append(f"\\U{code:08x}")
        else:
            out.append(char)
    return "".join(out)


def _has_unexpected_control_chars(text: str) -> bool:
    for char in text:
        if char in {"\n", "\t"}:
            continue
        category = unicodedata.category(char)
        if category in {"Cc", "Cs"}:
            return True
    return False


def validate_create_text(text: str) -> str:
    if not isinstance(text, str):
        raise ToolError("input", "File content must be a string")
    if "\x00" in text or "\ufeff" in text:
        raise ToolError("input", "File content contains forbidden NUL or BOM")
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    if _has_unexpected_control_chars(normalized):
        raise ToolError("input", "File content contains invalid control characters")
    try:
        encoded = normalized.encode("utf-8", errors="strict")
    except UnicodeEncodeError:
        raise ToolError("input", "File content is not valid Unicode") from None
    if len(encoded) > MAX_FILE_BYTES:
        raise ToolError("limit", "File content exceeds 64 KiB limit")
    return normalized


def _is_link_or_reparse(st: os.stat_result) -> bool:
    if stat.S_ISLNK(st.st_mode):
        return True
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
    file_attrs = getattr(st, "st_file_attributes", 0) or 0
    if reparse_flag and (file_attrs & reparse_flag):
        return True
    return (getattr(st, "st_reparse_tag", 0) or 0) != 0


def _resolve_root(root: Path) -> Path:
    try:
        base_dir = resolve_workspace(root)
    except (TypeError, ValueError):
        raise ToolError("policy", "Invalid workspace root", blocked=True) from None
    try:
        root_stat = base_dir.lstat()
    except OSError:
        raise ToolError("io", "Cannot inspect workspace root") from None
    if _is_link_or_reparse(root_stat) or not stat.S_ISDIR(root_stat.st_mode):
        raise ToolError("policy", "Workspace root must be a regular directory", blocked=True)
    return base_dir


def _validate_and_walk_parents(root: Path, path: str) -> tuple[Path, Path]:
    base_dir = _resolve_root(root)
    try:
        raw_path = validate_tool_path(path)
    except (TypeError, ValueError):
        raise ToolError("input", "Invalid tool path") from None
    except PermissionError:
        raise ToolError("policy", "Restricted tool path", blocked=True) from None

    try:
        resolved = resolve_safe_path(base_dir, raw_path)
    except (TypeError, ValueError):
        raise ToolError("input", "Invalid workspace path") from None
    except PermissionError:
        raise ToolError("policy", "Path is blocked by workspace policy", blocked=True) from None

    parts = raw_path.split("/")
    current = base_dir
    for part in parts[:-1]:
        current = current / part
        try:
            parent_stat = current.lstat()
        except (FileNotFoundError, NotADirectoryError):
            raise ToolError("io", "Parent directory does not exist") from None
        except OSError:
            raise ToolError("io", "Cannot inspect parent directory") from None
        if _is_link_or_reparse(parent_stat):
            raise ToolError("policy", "Links and reparse points are not allowed", blocked=True)
        if not stat.S_ISDIR(parent_stat.st_mode):
            raise ToolError("io", "Parent path is not a directory")

    target = current / parts[-1]
    return target, resolved


def _same_file_identity(st_before: os.stat_result, st_after: os.stat_result) -> bool:
    if not os.path.samestat(st_before, st_after):
        return False
    if st_before.st_ino == 0 and st_after.st_ino == 0:
        return (
            st_before.st_size == st_after.st_size
            and st_before.st_mtime_ns == st_after.st_mtime_ns
        )
    return True


def read_text(root: Path, path: str) -> str:
    return read_text_with_bytes(root, path)[0]


def read_text_with_bytes(root: Path, path: str) -> tuple[str, int]:
    target, resolved = _validate_and_walk_parents(root, path)
    try:
        st_before = target.lstat()
    except FileNotFoundError:
        raise ToolError("io", "File does not exist") from None
    except OSError:
        raise ToolError("io", "Cannot inspect target file") from None

    if _is_link_or_reparse(st_before):
        raise ToolError("policy", "Links and reparse points are not allowed", blocked=True)
    if not stat.S_ISREG(st_before.st_mode):
        raise ToolError("policy", "Target is not a regular file", blocked=True)
    if st_before.st_nlink != 1:
        raise ToolError("policy", "Files with multiple hard links are not allowed", blocked=True)
    if target != resolved:
        raise ToolError("policy", "Resolved target differs from checked path", blocked=True)
    if st_before.st_size > MAX_FILE_BYTES:
        raise ToolError("limit", "File exceeds 64 KiB limit")

    flags = (
        os.O_RDONLY
        | getattr(os, "O_BINARY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
    )
    try:
        fd = os.open(target, flags)
    except OSError as error:
        if error.errno == errno.ELOOP:
            raise ToolError("policy", "Links are not allowed", blocked=True) from None
        raise ToolError("io", "Cannot open target file") from None

    chunks: list[bytes] = []
    total_read = 0
    try:
        try:
            st_after = os.fstat(fd)
        except OSError:
            raise ToolError("io", "Cannot verify opened file") from None
        if (
            not stat.S_ISREG(st_after.st_mode)
            or st_after.st_nlink != 1
            or not _same_file_identity(st_before, st_after)
        ):
            raise ToolError("policy", "File changed or failed verification after open", blocked=True)
        if st_after.st_size > MAX_FILE_BYTES:
            raise ToolError("limit", "File exceeds 64 KiB limit")

        # Read up to MAX_FILE_BYTES + 1 bytes to detect file growth during reading.
        while total_read <= MAX_FILE_BYTES:
            to_read = min(_READ_CHUNK_BYTES, MAX_FILE_BYTES + 1 - total_read)
            try:
                chunk = os.read(fd, to_read)
            except OSError:
                raise ToolError("io", "Cannot read target file") from None
            if not chunk:
                break
            chunks.append(chunk)
            total_read += len(chunk)
    finally:
        with suppress(OSError):
            os.close(fd)

    if total_read > MAX_FILE_BYTES:
        raise ToolError("limit", "File exceeds 64 KiB limit", bytes_out=total_read)

    raw_bytes = b"".join(chunks)
    if raw_bytes.startswith(b"\xef\xbb\xbf"):
        raw_bytes = raw_bytes[3:]
    if b"\x00" in raw_bytes:
        raise ToolError("input", "Binary or NUL bytes are not allowed", bytes_out=total_read)

    try:
        text = raw_bytes.decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        raise ToolError("input", "File is not valid UTF-8", bytes_out=total_read) from None

    if "\ufeff" in text:
        raise ToolError("input", "Unexpected BOM inside file content", bytes_out=total_read)
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    if _has_unexpected_control_chars(normalized):
        raise ToolError("input", "File contains unexpected control characters", bytes_out=total_read)
    return normalized, total_read


def create_file(
    root: Path,
    path: str,
    text: str,
    *,
    confirmed_path: str | None = None,
) -> int:
    prepared = validate_create_text(text)
    encoded_len = len(prepared.encode("utf-8"))

    if confirmed_path is not None:
        try:
            expected_path = validate_tool_path(confirmed_path)
        except (TypeError, ValueError, PermissionError):
            raise ToolError("policy", "Invalid confirmed target path", blocked=True) from None
        if path != expected_path:
            raise ToolError("policy", "Target path does not match confirmed path", blocked=True)

    target, resolved = _validate_and_walk_parents(root, path)
    if target != resolved:
        raise ToolError("policy", "Resolved target differs from checked path", blocked=True)

    try:
        existing_stat = target.lstat()
    except FileNotFoundError:
        existing_stat = None
    except OSError:
        raise ToolError("io", "Cannot inspect target path") from None

    if existing_stat is not None and _is_link_or_reparse(existing_stat):
        raise ToolError("policy", "Links and reparse points are not allowed", blocked=True)

    try:
        handle = open(target, "x", encoding="utf-8", newline="\n")
    except FileExistsError:
        raise ToolError("exists", "Target file already exists") from None
    except OSError:
        raise ToolError("io", "Cannot create target file") from None

    written = False
    try:
        handle.write(prepared)
        written = True
    except OSError:
        raise ToolError("io", "Write failed; verify whether a partial file remains on disk") from None
    finally:
        try:
            handle.close()
        except OSError:
            if written:
                raise ToolError("io", "Close failed; verify whether a partial file remains on disk") from None

    return encoded_len


def list_files(root: Path) -> list[str]:
    base_dir = _resolve_root(root)
    names: list[str] = []
    seen = 0
    try:
        with os.scandir(base_dir) as entries:
            for entry in entries:
                seen += 1
                if seen > MAX_LIST_ENTRIES:
                    raise ToolError("limit", "Workspace directory exceeds 100 entries")

                name = entry.name
                if name.startswith("."):
                    continue
                try:
                    validate_tool_path(name)
                except (TypeError, ValueError, PermissionError):
                    continue

                try:
                    # Use lstat directly because DirEntry.stat() leaves st_nlink=0 on Windows.
                    entry_stat = (base_dir / name).lstat()
                except OSError:
                    raise ToolError("io", "Cannot inspect workspace entry") from None

                if _is_link_or_reparse(entry_stat):
                    continue
                if not stat.S_ISREG(entry_stat.st_mode):
                    continue
                if entry_stat.st_nlink != 1:
                    continue

                try:
                    resolved = resolve_safe_path(base_dir, name)
                except PermissionError as error:
                    if isinstance(error.__cause__, OSError):
                        raise ToolError("io", "Cannot inspect workspace entry") from None
                    continue
                except (TypeError, ValueError):
                    continue
                if resolved != base_dir / name:
                    continue

                names.append(name)
    except OSError:
        raise ToolError("io", "Cannot scan workspace directory") from None

    names.sort()
    return names


def _find_git_executable() -> str:
    if os.name == "nt":
        system_drive = Path(os.environ.get("SystemRoot") or r"C:\Windows").drive or "C:"
        candidates = (
            Path(f"{system_drive}\\Program Files\\Git\\cmd\\git.exe"),
            Path(f"{system_drive}\\Program Files\\Git\\bin\\git.exe"),
            Path(f"{system_drive}\\Program Files (x86)\\Git\\cmd\\git.exe"),
            Path(f"{system_drive}\\Program Files (x86)\\Git\\bin\\git.exe"),
        )
        for candidate in candidates:
            try:
                resolved = candidate.resolve(strict=True)
                st = resolved.lstat()
            except OSError:
                continue
            if not _is_link_or_reparse(st) and stat.S_ISREG(st.st_mode):
                return str(resolved)
        raise ToolError("io", "Trusted Git executable was not found")

    git_bin = shutil.which("git", path="/usr/bin:/bin:/usr/local/bin")
    if not git_bin:
        raise ToolError("io", "Trusted Git executable was not found")
    try:
        git_path = Path(git_bin).resolve(strict=True)
    except OSError:
        raise ToolError("io", "Git executable path is not valid") from None
    if not git_path.is_absolute() or not git_path.is_file():
        raise ToolError("io", "Git executable path is not valid")
    return str(git_path)


def _validate_git_repo(repo: Path) -> Path:
    try:
        repo_dir = resolve_workspace(repo)
    except (TypeError, ValueError):
        raise ToolError("policy", "Invalid Git repository directory", blocked=True) from None

    git_dir = repo_dir / ".git"
    try:
        git_stat = git_dir.lstat()
    except FileNotFoundError:
        raise ToolError("policy", "Trusted repository root must contain a .git directory", blocked=True) from None
    except OSError:
        raise ToolError("io", "Cannot inspect repository metadata") from None

    if _is_link_or_reparse(git_stat) or not stat.S_ISDIR(git_stat.st_mode):
        raise ToolError("policy", "Bare repos, linked worktrees, and .git links are not allowed", blocked=True)
    return repo_dir


def _build_git_argv(git_bin: str, op: str, extra_args: tuple[str, ...] = ()) -> list[str]:
    if op not in _GIT_OP_ARGS:
        raise ToolError("policy", "Unsupported Git operation", blocked=True)
    if extra_args:
        raise ToolError("policy", "Extra Git arguments are not allowed", blocked=True)
    expected = [git_bin, *_GIT_BASE_ARGS, *_GIT_OP_ARGS[op]]
    return expected


def _build_git_env(git_bin: str, isolated_dir: Path, repo_dir: Path) -> dict[str, str]:
    home_dir = isolated_dir / "home"
    tmp_dir = isolated_dir / "tmp"
    gitconfig = isolated_dir / "gitconfig"
    home_dir.mkdir()
    tmp_dir.mkdir()
    gitconfig.write_text("", encoding="utf-8")

    git_dir = str(Path(git_bin).parent)
    env: dict[str, str] = {
        "HOME": str(home_dir),
        "TMP": str(tmp_dir),
        "TEMP": str(tmp_dir),
        "TMPDIR": str(tmp_dir),
        "LC_ALL": "C",
        "LANG": "C",
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": str(gitconfig),
        "GIT_CEILING_DIRECTORIES": str(repo_dir.parent),
        "GIT_PAGER": "cat",
        "GIT_OPTIONAL_LOCKS": "0",
    }

    if os.name == "nt":
        system_root = os.environ.get("SystemRoot") or r"C:\Windows"
        env["SystemRoot"] = system_root
        env["USERPROFILE"] = str(home_dir)
        env["PATH"] = f"{system_root}\\System32;{system_root};{git_dir}"
    else:
        path_parts = ["/usr/bin", "/bin"]
        if git_dir not in path_parts:
            path_parts.insert(0, git_dir)
        env["PATH"] = ":".join(path_parts)

    return env


def _terminate_process(proc: subprocess.Popen[bytes], *, force_group: bool = False) -> None:
    if os.name == "nt":
        if proc.poll() is not None:
            return
        try:
            proc.terminate()
        except OSError:
            return
        with suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=_KILL_WAIT_SECONDS)
            return
        try:
            proc.kill()
        except OSError:
            return
        with suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=_KILL_WAIT_SECONDS)
        return

    if proc.poll() is not None and not force_group:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except OSError:
        if proc.poll() is None:
            try:
                proc.terminate()
            except OSError:
                return
    with suppress(subprocess.TimeoutExpired):
        proc.wait(timeout=_KILL_WAIT_SECONDS)
        if not force_group:
            return
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except OSError:
        if proc.poll() is None:
            try:
                proc.kill()
            except OSError:
                return
    with suppress(subprocess.TimeoutExpired):
        proc.wait(timeout=_KILL_WAIT_SECONDS)


def _close_finished_pipes(
    proc: subprocess.Popen[bytes],
    t_out: threading.Thread,
    t_err: threading.Thread,
) -> None:
    for stream, thread in ((proc.stdout, t_out), (proc.stderr, t_err)):
        if stream is not None and not thread.is_alive():
            with suppress(OSError):
                stream.close()


def _run_git(
    repo: Path,
    op: str,
    deadline: float,
    *,
    extra_args: tuple[str, ...] = (),
) -> tuple[bytes, bytes, int, int]:
    if (
        not isinstance(deadline, (int, float))
        or isinstance(deadline, bool)
        or not math.isfinite(deadline)
    ):
        raise ToolError("input", "Deadline must be a finite number")

    repo_dir = _validate_git_repo(repo)
    git_bin = _find_git_executable()
    argv = _build_git_argv(git_bin, op, extra_args=extra_args)

    now = time.monotonic()
    effective_deadline = min(float(deadline), now + GIT_TIMEOUT_SECONDS)
    if effective_deadline <= now:
        raise ToolError("timeout", "Git operation deadline already expired")

    try:
        tmp_dir_obj = tempfile.TemporaryDirectory(prefix="wf_git_", ignore_cleanup_errors=True)
    except OSError:
        raise ToolError("io", "Cannot prepare isolated Git environment") from None

    try:
        try:
            env = _build_git_env(git_bin, Path(tmp_dir_obj.name), repo_dir)
        except OSError:
            raise ToolError("io", "Cannot prepare isolated Git environment") from None

        popen_kwargs: dict[str, object] = {
            "cwd": str(repo_dir),
            "env": env,
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "bufsize": 0,
            "shell": False,
        }
        if os.name != "nt":
            popen_kwargs["start_new_session"] = True

        try:
            proc = subprocess.Popen(argv, **popen_kwargs)  # type: ignore[call-overload]
        except OSError:
            raise ToolError("io", "Cannot start Git process") from None

        stdout_chunks: list[bytes] = []
        stderr_chunks: list[bytes] = []
        state = {"total": 0, "stderr": 0, "truncated": False, "read_error": False}
        lock = threading.Lock()
        stop_event = threading.Event()

        def _drain(stream: BinaryIO | None, is_stderr: bool) -> None:
            if stream is None:
                return
            while not stop_event.is_set():
                try:
                    chunk = stream.read(_READ_CHUNK_BYTES)
                except (OSError, ValueError):
                    with lock:
                        if not stop_event.is_set():
                            state["read_error"] = True
                            stop_event.set()
                    break
                if not chunk:
                    break
                with lock:
                    state["total"] += len(chunk)
                    if is_stderr:
                        state["stderr"] += len(chunk)
                    if (
                        state["total"] > GIT_MAX_TOTAL_BYTES
                        or state["stderr"] > GIT_MAX_STDERR_BYTES
                    ):
                        state["truncated"] = True
                        stop_event.set()
                        break
                    if is_stderr:
                        stderr_chunks.append(chunk)
                    else:
                        stdout_chunks.append(chunk)

        t_out = threading.Thread(target=_drain, args=(proc.stdout, False), daemon=True)
        t_err = threading.Thread(target=_drain, args=(proc.stderr, True), daemon=True)

        timed_out = False
        try:
            t_out.start()
            t_err.start()
            while True:
                if stop_event.is_set():
                    break
                remaining = effective_deadline - time.monotonic()
                if remaining <= 0:
                    timed_out = True
                    break
                if proc.poll() is not None:
                    break
                stop_event.wait(timeout=min(0.05, remaining))

            if stop_event.is_set() or timed_out:
                _terminate_process(proc, force_group=True)
                t_out.join(timeout=_JOIN_TIMEOUT_SECONDS)
                t_err.join(timeout=_JOIN_TIMEOUT_SECONDS)
                _close_finished_pipes(proc, t_out, t_err)
            else:
                for thread in (t_out, t_err):
                    remaining = effective_deadline - time.monotonic()
                    wait_sec = max(0.0, min(remaining, _JOIN_TIMEOUT_SECONDS * 2))
                    thread.join(timeout=wait_sec)
                if (t_out.is_alive() or t_err.is_alive()) and not stop_event.is_set():
                    timed_out = True
                    _terminate_process(proc, force_group=True)
                    t_out.join(timeout=_JOIN_TIMEOUT_SECONDS)
                    t_err.join(timeout=_JOIN_TIMEOUT_SECONDS)
                _close_finished_pipes(proc, t_out, t_err)
        except KeyboardInterrupt:
            stop_event.set()
            _terminate_process(proc, force_group=True)
            for thread in (t_out, t_err):
                if thread.ident is not None:
                    thread.join(timeout=_JOIN_TIMEOUT_SECONDS)
            _close_finished_pipes(proc, t_out, t_err)
            raise

        with lock:
            total_bytes = int(state["total"])
            truncated = bool(state["truncated"])
            read_error = bool(state["read_error"])
            stdout_data = b"".join(stdout_chunks)
            stderr_data = b"".join(stderr_chunks)

        exit_code = proc.poll()
        if truncated:
            raise ToolError(
                "limit",
                "Git output exceeded size limit",
                exit_code=exit_code,
                bytes_out=total_bytes,
                truncated=True,
            )
        if read_error:
            raise ToolError(
                "io",
                "Failed to read Git output",
                exit_code=exit_code,
                bytes_out=total_bytes,
                truncated=False,
            )
        if timed_out:
            raise ToolError(
                "timeout",
                "Git command timed out",
                exit_code=exit_code,
                bytes_out=total_bytes,
                truncated=False,
            )
        if exit_code != 0:
            if exit_code == 128 and b"detected dubious ownership" in stderr_data.lower():
                raise ToolError(
                    "git_ownership",
                    "Git rejected repository ownership; check repository owner against current user",
                    exit_code=exit_code,
                    bytes_out=total_bytes,
                    truncated=False,
                )
            raise ToolError(
                "git_exit",
                "Git command exited with an error",
                exit_code=exit_code,
                bytes_out=total_bytes,
                truncated=False,
            )

        return stdout_data, stderr_data, total_bytes, exit_code
    finally:
        with suppress(OSError):
            tmp_dir_obj.cleanup()


def _parse_porcelain_v1_z(stdout_data: bytes, total_bytes: int) -> GitStatus:
    if not stdout_data:
        return GitStatus(changed=0, untracked=0, bytes_out=total_bytes, exit_code=0, truncated=False)
    if not stdout_data.endswith(b"\x00"):
        raise ToolError(
            "git_exit",
            "Incomplete git status output",
            exit_code=0,
            bytes_out=total_bytes,
            truncated=False,
        )

    changed = 0
    untracked = 0
    records = stdout_data[:-1].split(b"\x00")
    for record in records:
        if len(record) < 4 or record[2:3] != b" ":
            raise ToolError(
                "git_exit",
                "Invalid git status record",
                exit_code=0,
                bytes_out=total_bytes,
                truncated=False,
            )
        xy = record[:2]
        if xy == b"??":
            untracked += 1
        elif xy in _TRACKED_STATUSES or xy in _UNMERGED_STATUSES:
            changed += 1
        else:
            raise ToolError(
                "git_exit",
                "Unsupported git status code",
                exit_code=0,
                bytes_out=total_bytes,
                truncated=False,
            )

    return GitStatus(
        changed=changed,
        untracked=untracked,
        bytes_out=total_bytes,
        exit_code=0,
        truncated=False,
    )


def _parse_git_log(stdout_data: bytes, total_bytes: int) -> list[tuple[str, int]]:
    if not stdout_data:
        raise ToolError(
            "git_exit",
            "Empty git log output",
            exit_code=0,
            bytes_out=total_bytes,
            truncated=False,
        )
    try:
        text = stdout_data.decode("ascii", errors="strict")
    except UnicodeDecodeError:
        raise ToolError(
            "git_exit",
            "Invalid encoding in git log output",
            exit_code=0,
            bytes_out=total_bytes,
            truncated=False,
        ) from None

    lines = text.splitlines()
    if not (1 <= len(lines) <= 5):
        raise ToolError(
            "git_exit",
            "Unexpected number of commits in git log output",
            exit_code=0,
            bytes_out=total_bytes,
            truncated=False,
        )

    commits: list[tuple[str, int]] = []
    for line in lines:
        parts = line.split("\t")
        if len(parts) != 2:
            raise ToolError(
                "git_exit",
                "Invalid git log line format",
                exit_code=0,
                bytes_out=total_bytes,
                truncated=False,
            )
        commit_id, ts_text = parts
        if len(commit_id) not in {40, 64} or not all(ch in _HEX_CHARS for ch in commit_id):
            raise ToolError(
                "git_exit",
                "Invalid commit ID in git log output",
                exit_code=0,
                bytes_out=total_bytes,
                truncated=False,
            )
        if not (1 <= len(ts_text) <= 20 and ts_text.isascii() and ts_text.isdigit()):
            raise ToolError(
                "git_exit",
                "Invalid timestamp in git log output",
                exit_code=0,
                bytes_out=total_bytes,
                truncated=False,
            )
        commits.append((commit_id, int(ts_text)))

    return commits


def git_status(repo: Path, deadline: float) -> GitStatus:
    stdout_data, _, total_bytes, _ = _run_git(repo, "git_status", deadline)
    return _parse_porcelain_v1_z(stdout_data, total_bytes)


def git_log(repo: Path, deadline: float) -> tuple[list[tuple[str, int]], int]:
    stdout_data, _, total_bytes, _ = _run_git(repo, "git_log", deadline)
    commits = _parse_git_log(stdout_data, total_bytes)
    return commits, total_bytes

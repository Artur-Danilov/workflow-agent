import os
import unicodedata
from pathlib import Path


_PROTECTED_NAMES = {
    ".git", ".env", ".venv", ".ssh", ".codex", ".agents", "agents.md",
    "agent.toml", "agent.yaml", "agent.yml", "agent.json",
    "id_rsa", "id_dsa", "id_ecdsa", "id_ed25519",
}
_KEY_EXTENSIONS = (".pem", ".key", ".p12", ".pfx", ".ppk")
# Windows also recognizes superscript 1, 2 and 3 in COM and LPT names.
_WINDOWS_DEVICES = {"con", "prn", "aux", "nul", "conin$", "conout$"} | {
    prefix + digit for prefix in ("com", "lpt") for digit in "123456789\xb9\xb2\xb3"
}


def _validate_path(value: str | Path) -> Path:
    if not isinstance(value, (str, Path)):
        raise TypeError("Expected a string or Path")
    raw = str(value)
    if not raw.strip() or "\x00" in raw:
        raise ValueError("Path must not be blank or contain a null byte")
    return Path(value)


def resolve_workspace(workspace: str | Path) -> Path:
    path = _validate_path(workspace)
    try:
        base_dir = path.resolve(strict=True)
        if base_dir == base_dir.parent:
            raise ValueError("Workspace cannot be a filesystem root")
        if not base_dir.is_dir():
            raise ValueError("Workspace must be a directory")
    except (OSError, RuntimeError) as error:
        raise ValueError("Cannot resolve workspace directory") from error
    return base_dir


def _check_windows_name(name: str) -> None:
    # Windows treats device names with extensions as devices too.
    stem = name.partition(".")[0].rstrip(" ").casefold()
    if ":" in name or name.endswith((" ", ".")) or stem in _WINDOWS_DEVICES:
        raise PermissionError("Restricted Windows path")


def validate_tool_path(raw: str) -> str:
    if not isinstance(raw, str):
        raise TypeError("Tool path must be a string")
    if not raw or len(raw) > 240:
        raise ValueError("Tool path must be 1 to 240 UTF-8 bytes")

    # Check the original spelling before Path can collapse dots or separators.
    if any(unicodedata.category(char) in {"Cc", "Cf", "Cs"} for char in raw):
        raise ValueError("Invalid character in tool path")
    if len(raw.encode("utf-8")) > 240:
        raise ValueError("Tool path must be 1 to 240 UTF-8 bytes")

    parts = raw.split("/")
    for part in parts:
        if part in {"", ".", ".."} or any(char in '<>"\\|?*' for char in part):
            raise PermissionError("Restricted tool path")
        _check_windows_name(part)
    if len(parts) > 8:
        raise ValueError("Tool path exceeds 8 components")
    for part in parts:
        if len(part.encode("utf-8")) > 100:
            raise ValueError("Tool path component exceeds 100 UTF-8 bytes")
    return raw


def _check_path(base_dir: Path, path: Path) -> None:
    if not path.is_relative_to(base_dir):
        raise PermissionError("Path is outside the workspace")

    for part in path.relative_to(base_dir).parts:
        if part == "..":
            continue
        if os.name == "nt":
            _check_windows_name(part)

        name = part.casefold()
        if (
            name in _PROTECTED_NAMES
            or name.startswith(".env.")
            or name.endswith(_KEY_EXTENSIONS)
        ):
            raise PermissionError("Protected workspace path")


def _resolve_entry(path: Path) -> Path:
    # lstat sees a dangling link even when its destination does not exist.
    try:
        path.lstat()
    except FileNotFoundError:
        return path.resolve(strict=False)
    return path.resolve(strict=True)


def resolve_safe_path(workspace: str | Path, user_path: str | Path) -> Path:
    base_dir = resolve_workspace(workspace)
    path = _validate_path(user_path)
    if path.drive and not path.root:
        raise PermissionError("Drive-relative paths are not allowed")

    candidate = base_dir / path
    _check_path(base_dir, candidate)

    # Check each parent before allowing a new file beneath it.
    target = base_dir
    for part in candidate.relative_to(base_dir).parts:
        try:
            target = target.parent if part == ".." else _resolve_entry(target / part)
        except (OSError, RuntimeError) as error:
            raise PermissionError("Cannot verify path inside the workspace") from error
        _check_path(base_dir, target)
    return target

import os
from pathlib import Path


_PROTECTED_NAMES = {
    ".git", ".env", ".ssh", ".codex", ".agents", "agents.md",
    "agent.toml", "agent.yaml", "agent.yml", "agent.json",
    "id_rsa", "id_dsa", "id_ecdsa", "id_ed25519",
}
_KEY_EXTENSIONS = (".pem", ".key", ".p12", ".pfx", ".ppk")
# Windows also recognizes superscript 1, 2 and 3 in COM and LPT names.
_WINDOWS_DEVICES = {"con", "prn", "aux", "nul", "conin$", "conout$"} | {
    prefix + digit for prefix in ("com", "lpt") for digit in "123456789\xb9\xb2\xb3"
}


def resolve_workspace(workspace: str | Path) -> Path:
    try:
        base_dir = Path(workspace).resolve(strict=True)
        if not base_dir.is_dir():
            raise ValueError("Workspace must be a directory")
    except (OSError, RuntimeError) as error:
        raise ValueError("Cannot resolve workspace directory") from error
    return base_dir


def _check_path(base_dir: Path, path: Path) -> None:
    if not path.is_relative_to(base_dir):
        raise PermissionError("Path is outside the workspace")

    for part in path.relative_to(base_dir).parts:
        if part == "..":
            continue
        name = part.casefold()
        if os.name == "nt":
            # Windows treats device names with extensions as devices too.
            stem = name.partition(".")[0].rstrip(" ")
            if ":" in name or name.endswith((" ", ".")) or stem in _WINDOWS_DEVICES:
                raise PermissionError("Restricted Windows path")

        if (
            name in _PROTECTED_NAMES
            or name.startswith(".env.")
            or name.endswith(_KEY_EXTENSIONS)
        ):
            raise PermissionError("Protected workspace path")


def resolve_safe_path(workspace: str | Path, user_path: str | Path) -> Path:
    base_dir = resolve_workspace(workspace)
    raw_path = str(user_path)
    if not raw_path.strip() or "\x00" in raw_path:
        raise ValueError("Path must not be blank or contain a null byte")

    path = Path(raw_path)
    if path.drive and not path.root:
        raise PermissionError("Drive-relative paths are not allowed")

    # Check both the requested name and the destination of any symbolic links.
    candidate = base_dir / path
    _check_path(base_dir, candidate)
    try:
        target = candidate.resolve(strict=False)
    except (OSError, RuntimeError) as error:
        raise PermissionError("Cannot verify path inside the workspace") from error

    _check_path(base_dir, target)
    return target

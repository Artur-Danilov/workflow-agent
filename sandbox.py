from pathlib import Path


def resolve_workspace(workspace: str | Path) -> Path:
    try:
        base_dir = Path(workspace).resolve(strict=True)
        if not base_dir.is_dir():
            raise ValueError("Workspace must be a directory")
    except (OSError, RuntimeError) as error:
        raise ValueError("Cannot resolve workspace directory") from error
    return base_dir


def resolve_safe_path(workspace: str | Path, user_path: str | Path) -> Path:
    base_dir = resolve_workspace(workspace)
    raw_path = str(user_path)
    if not raw_path.strip() or "\x00" in raw_path:
        raise ValueError("Path must not be blank or contain a null byte")

    path = Path(raw_path)
    # On Windows, reject other drives and UNC shares before filesystem access.
    if path.drive and path.drive.casefold() != base_dir.drive.casefold():
        raise PermissionError("Path is outside the workspace")

    try:
        target = (base_dir / path).resolve(strict=False)
    except (OSError, RuntimeError) as error:
        raise PermissionError("Cannot verify path inside the workspace") from error

    if not target.is_relative_to(base_dir):
        raise PermissionError("Path is outside the workspace")
    return target

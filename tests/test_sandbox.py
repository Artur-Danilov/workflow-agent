import os
from pathlib import Path

import pytest

from sandbox import resolve_safe_path, resolve_workspace


def test_resolve_workspace(tmp_path: Path) -> None:
    assert resolve_workspace(str(tmp_path)) == tmp_path.resolve()


@pytest.mark.parametrize("kind", ["missing", "file"])
def test_invalid_workspace(tmp_path: Path, kind: str) -> None:
    workspace = tmp_path / "work"
    if kind == "file":
        workspace.touch()

    with pytest.raises(ValueError):
        resolve_workspace(workspace)
    with pytest.raises(ValueError):
        resolve_safe_path(workspace, "file.txt")


@pytest.mark.parametrize("name", ["file.txt", "sub/file.txt"])
def test_existing_file(tmp_path: Path, name: str) -> None:
    file = tmp_path / name
    file.parent.mkdir(exist_ok=True)
    file.touch()

    assert resolve_safe_path(tmp_path, name) == file.resolve()
    assert resolve_safe_path(tmp_path, file) == file.resolve()


def test_new_file(tmp_path: Path) -> None:
    target = resolve_safe_path(tmp_path, Path("new.txt"))
    assert target == tmp_path.resolve() / "new.txt"
    assert not target.exists()


@pytest.mark.parametrize(
    ("name", "expected"), [(".", "."), ("sub/../file.txt", "file.txt")]
)
def test_normalization(tmp_path: Path, name: str, expected: str) -> None:
    (tmp_path / "sub").mkdir()
    assert resolve_safe_path(tmp_path, name) == tmp_path.resolve() / expected


@pytest.mark.parametrize("name", ["", "  \t ", "file.txt\x00.txt"])
def test_invalid_path(tmp_path: Path, name: str) -> None:
    with pytest.raises(ValueError):
        resolve_safe_path(tmp_path, name)


@pytest.mark.parametrize(
    "name",
    ["../secret.txt", "a/b/../../../../secret.txt", "../work_other/secret.txt"],
)
def test_escape_workspace(tmp_path: Path, name: str) -> None:
    workspace = tmp_path / "work"
    workspace.mkdir()
    with pytest.raises(PermissionError, match="outside the workspace"):
        resolve_safe_path(workspace, name)


def test_absolute_path_outside_workspace(tmp_path: Path) -> None:
    workspace = tmp_path / "work"
    workspace.mkdir()
    with pytest.raises(PermissionError):
        resolve_safe_path(workspace, tmp_path / "secret.txt")


@pytest.mark.skipif(os.name != "nt", reason="Windows path syntax")
def test_other_drive_and_unc_share(tmp_path: Path) -> None:
    drive = "D:" if tmp_path.drive.upper() == "C:" else "C:"
    for path in (drive + r"\secret.txt", r"\\server\share\secret.txt"):
        with pytest.raises(PermissionError):
            resolve_safe_path(tmp_path, path)


@pytest.mark.parametrize(
    ("is_directory", "name"),
    [(False, "link"), (True, "link"), (True, "link/new.txt")],
)
def test_external_symlink(tmp_path: Path, is_directory: bool, name: str) -> None:
    workspace = tmp_path / "work"
    workspace.mkdir()
    outside = tmp_path / "outside"
    if is_directory:
        outside.mkdir()
    else:
        outside.touch()

    try:
        os.symlink(outside, workspace / "link", target_is_directory=is_directory)
    except OSError as error:
        if os.name == "nt" and error.winerror == 1314:
            pytest.skip("Windows requires permission to create symbolic links")
        raise

    with pytest.raises(PermissionError, match="outside the workspace"):
        resolve_safe_path(workspace, name)

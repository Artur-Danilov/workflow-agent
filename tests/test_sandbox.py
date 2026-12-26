import os
from pathlib import Path

import pytest

from sandbox import resolve_safe_path, resolve_workspace, validate_tool_path


@pytest.mark.parametrize(
    "raw", ["x", "Отчеты/Итоги года.txt", "a/b/c/d/e/f/g/h", "COM10.txt"]
)
def test_tool_path_preserves_input(raw: str) -> None:
    assert validate_tool_path(raw) == raw


def test_tool_path_utf8_limits() -> None:
    component = "я" * 50
    path = f"{component}/{component}/" + "я" * 19
    assert len(path.encode("utf-8")) == 240
    assert validate_tool_path(path) == path
    with pytest.raises(ValueError):
        validate_tool_path(path + "a")
    with pytest.raises(ValueError):
        validate_tool_path(component + "a")


@pytest.mark.parametrize("raw", [None, 42, Path("file.txt")])
def test_tool_path_requires_string(raw: object) -> None:
    with pytest.raises(TypeError):
        validate_tool_path(raw)


@pytest.mark.parametrize(
    "raw",
    [
        "", "a" * 241, "a/b/c/d/e/f/g/h/i", "file\x00.txt", "a\nb", "a\x7fb",
        "a\x85b", "a\u202eb", "\ud800", "\udfff",
    ],
)
def test_invalid_tool_path(raw: str) -> None:
    with pytest.raises(ValueError):
        validate_tool_path(raw)


@pytest.mark.parametrize(
    "raw",
    [
        ".", "..", "  ", "./a", "a/./b", "a/../b", "a//b", "a/", "/a",
        "/a/b/c/d/e/f/g/h/i/report.txt", "../../../../../../../../etc/passwd",
        "a" * 101 + "/..",
        r"\file", r"a\b", "D:file", "D:/file", r"\\server\share\file",
        "//server/share/file", r"\\?\C:\file", "file.txt:hidden", "dir./a",
        "dir /a", "CON", "sub/nul.txt", "LPT9.log", "cOm\xb2.txt", "aux .txt",
        "CONIN$", "conout$/file", "a<b", "a>b", 'a"b', "a|b", "a?b", "a*b",
    ],
)
def test_restricted_tool_path_on_any_platform(raw: str) -> None:
    with pytest.raises(PermissionError):
        validate_tool_path(raw)


@pytest.mark.parametrize("raw", [
    r"\\server\share\file", "//server/share/file", r"\\?\UNC\server\share\file",
    r"\\?\C:\file", r"\\.\PhysicalDrive0", r"\\.\pipe\name", "//?/C:/file",
])
def test_unc_and_device_paths_rejected_without_filesystem(raw: str, monkeypatch: pytest.MonkeyPatch) -> None:
    def unexpected_access(*args, **kwargs):
        pytest.fail("Tool path validation accessed the filesystem")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "resolve", unexpected_access)
        patch.setattr(Path, "stat", unexpected_access)
        patch.setattr(Path, "lstat", unexpected_access)
        with pytest.raises(PermissionError):
            validate_tool_path(raw)


def test_absolute_workspace_path_is_not_a_tool_path(tmp_path: Path) -> None:
    target = tmp_path / "report.txt"
    raw_target = str(target)
    assert resolve_safe_path(tmp_path, raw_target) == target.resolve()
    expected = PermissionError if len(raw_target.encode("utf-8")) <= 240 else ValueError
    with pytest.raises(expected):
        validate_tool_path(raw_target)


def test_tool_path_still_requires_workspace_check(tmp_path: Path) -> None:
    name = validate_tool_path(".env.example")
    with pytest.raises(PermissionError, match="Protected workspace path"):
        resolve_safe_path(tmp_path, name)


def test_resolve_workspace(tmp_path: Path) -> None:
    assert resolve_workspace(str(tmp_path)) == tmp_path.resolve()


@pytest.mark.parametrize("workspace", ["", "   ", "\t", "work\x00space"])
def test_invalid_workspace_string(workspace: str) -> None:
    with pytest.raises(ValueError):
        resolve_workspace(workspace)


def test_workspace_cannot_be_filesystem_root(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        resolve_workspace(tmp_path.anchor)


@pytest.mark.parametrize("value", [None, 42, 1.5, True, [], {}])
def test_invalid_path_type(tmp_path: Path, value: object) -> None:
    with pytest.raises(TypeError):
        resolve_workspace(value)
    with pytest.raises(TypeError):
        resolve_safe_path(tmp_path, value)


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


@pytest.mark.parametrize("name", ["new.txt", "missing/sub/new.txt"])
def test_new_file(tmp_path: Path, name: str) -> None:
    target = resolve_safe_path(tmp_path, Path(name))
    assert target == tmp_path.resolve() / name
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


@pytest.mark.parametrize(
    "name",
    [
        ".git", ".git/config", ".git/HEAD", "repo/.git/hooks/pre-commit",
        "repo/.GiT/config", ".env", ".ENV", "app/.env.local", "app/.ENV.LOCAL",
        ".venv", ".venv/pyvenv.cfg", "sub/.VeNv/lib/a.py",
        "Agents.md", "agents.md", ".codex/config.toml", ".agents/settings.json",
        "agent.yaml", "keys/private.pem", "keys/PRIVATE.PEM",
        "server.key", "SERVER.KEY", "cert.p12", "id_ed25519", ".ssh/config",
    ],
)
def test_protected_path(tmp_path: Path, name: str) -> None:
    with pytest.raises(PermissionError, match="Protected workspace path"):
        resolve_safe_path(tmp_path, name)


@pytest.mark.parametrize(
    "name", [".gitignore", ".github/info.md", ".environment", "key.txt"]
)
def test_similar_names_are_allowed(tmp_path: Path, name: str) -> None:
    assert resolve_safe_path(tmp_path, name) == tmp_path.resolve() / name


@pytest.mark.skipif(os.name != "nt", reason="Windows path syntax")
def test_other_drive_and_unc_share(tmp_path: Path) -> None:
    drive = "D:" if tmp_path.drive.upper() == "C:" else "C:"
    for path in (drive + r"\secret.txt", r"\\server\share\secret.txt"):
        with pytest.raises(PermissionError):
            resolve_safe_path(tmp_path, path)


@pytest.mark.skipif(os.name != "nt", reason="Windows path syntax")
@pytest.mark.parametrize(
    "name",
    [
        "/secret.txt", r"\secret.txt", r"..\../secret.txt", r"repo\.GiT/config",
        ".git.", ".env ", "file.txt:hidden",
        "CON", "nul.txt", "sub/PRN", "AUX", "COM1", "LPT9.log",
        "sub/CONOUT$/file.txt", "COM\xb2.txt",
    ],
)
def test_restricted_windows_path(tmp_path: Path, name: str) -> None:
    with pytest.raises(PermissionError):
        resolve_safe_path(tmp_path, name)


@pytest.mark.skipif(os.name != "nt", reason="Windows path syntax")
def test_drive_relative_path(tmp_path: Path) -> None:
    with pytest.raises(PermissionError, match="Drive-relative"):
        resolve_safe_path(tmp_path, tmp_path.drive + "secret.txt")


@pytest.mark.skipif(os.name != "nt", reason="Windows path syntax")
def test_mixed_separators_inside_workspace(tmp_path: Path) -> None:
    target = resolve_safe_path(tmp_path, r"docs\sub/../report.txt")
    assert target == tmp_path.resolve() / "docs" / "report.txt"


def create_symlink(target: Path, link: Path) -> None:
    try:
        os.symlink(target, link, target_is_directory=target.is_dir())
    except OSError as error:
        if os.name == "nt" and error.winerror == 1314:
            pytest.skip("Windows requires permission to create symbolic links")
        raise


@pytest.mark.parametrize(
    ("target", "link"), [(".env", "report.txt"), ("notes.txt", ".env")]
)
def test_protected_symlink(tmp_path: Path, target: str, link: str) -> None:
    (tmp_path / target).touch()
    create_symlink(tmp_path / target, tmp_path / link)
    with pytest.raises(PermissionError, match="Protected workspace path"):
        resolve_safe_path(tmp_path, link)


def test_link_to_protected_directory(tmp_path: Path) -> None:
    (tmp_path / ".git").mkdir()
    create_symlink(tmp_path / ".git", tmp_path / "alias")
    with pytest.raises(PermissionError, match="Protected workspace path"):
        resolve_safe_path(tmp_path, "alias/config")


def test_safe_symlink(tmp_path: Path) -> None:
    target = tmp_path / "report.txt"
    target.touch()
    create_symlink(target, tmp_path / "link")
    assert resolve_safe_path(tmp_path, "link") == target.resolve()


@pytest.mark.parametrize("name", ["link", "link/new.txt"])
def test_broken_symlink(tmp_path: Path, name: str) -> None:
    target = tmp_path / "target"
    if name == "link":
        target.touch()
        create_symlink(target, tmp_path / "link")
        target.unlink()
    else:
        target.mkdir()
        create_symlink(target, tmp_path / "link")
        target.rmdir()

    with pytest.raises(PermissionError):
        resolve_safe_path(tmp_path, name)
    assert not target.exists()


def test_symlink_loop(tmp_path: Path) -> None:
    create_symlink(tmp_path / "second", tmp_path / "first")
    create_symlink(tmp_path / "first", tmp_path / "second")
    with pytest.raises(PermissionError):
        resolve_safe_path(tmp_path, "first")


@pytest.mark.parametrize(
    ("name", "allowed"),
    [("work/notes.txt", True), ("work/.env", False), ("outside.txt", False)],
)
def test_symlink_chain(tmp_path: Path, name: str, allowed: bool) -> None:
    workspace = tmp_path / "work"
    workspace.mkdir()
    target = tmp_path / name
    target.touch()
    create_symlink(target, workspace / "first")
    create_symlink(workspace / "first", workspace / "second")

    if allowed:
        assert resolve_safe_path(workspace, "second") == target.resolve()
    else:
        with pytest.raises(PermissionError):
            resolve_safe_path(workspace, "second")


@pytest.mark.skipif(os.name != "nt", reason="Windows junctions")
def test_windows_junction(tmp_path: Path) -> None:
    import _winapi

    workspace = tmp_path / "work"
    workspace.mkdir()
    docs = workspace / "docs"
    docs.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    _winapi.CreateJunction(str(docs), str(workspace / "inside"))
    _winapi.CreateJunction(str(outside), str(workspace / "external"))

    assert resolve_safe_path(workspace, "inside/new.txt") == docs.resolve() / "new.txt"
    with pytest.raises(PermissionError):
        resolve_safe_path(workspace, "external/new.txt")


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

    create_symlink(outside, workspace / "link")

    with pytest.raises(PermissionError, match="outside the workspace"):
        resolve_safe_path(workspace, name)

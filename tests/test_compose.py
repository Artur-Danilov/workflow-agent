import json
import os
import re
import secrets
import subprocess
from pathlib import Path
from textwrap import dedent
from uuid import UUID

import pytest


ROOT = Path(__file__).resolve().parents[1]
MODULES = "sandbox tools metrics llm planner gateway mock_api main experiment dashboard".split()
DATA = {"plan.schema.json", "prompts/a.txt", "prompts/b.txt", "experiments/cases.jsonl"}
SOURCES = {name + ".py" for name in MODULES} | DATA
PROXY_NAMES = ("HTTP_PROXY", "HTTPS_PROXY", "FTP_PROXY", "ALL_PROXY", "NO_PROXY",
               "http_proxy", "https_proxy", "ftp_proxy", "all_proxy", "no_proxy")
LIMITS = {
    # UID, МиБ, CPU, PID
    "mock_api": (10003, 128, 0.25, 16),
    "gateway": (10002, 256, 0.5, 32),
    "agent": (10001, 512, 1.0, 64),
}


# Статические проверки без Docker

@pytest.mark.parametrize("name", [
    "Dockerfile", ".dockerignore", "compose.yaml", "compose.live.yaml", ".gitattributes",
])
def test_utf8_lf(name):
    raw = (ROOT / name).read_bytes()
    assert raw.decode("utf-8").strip() and not raw.startswith(b"\xef\xbb\xbf")
    assert b"\r" not in raw and raw.endswith(b"\n")


def test_attributes():
    patterns = """
        /.gitattributes /.dockerignore *.py Dockerfile* *.yaml *.yml *.json *.jsonl /prompts/*.txt
        /experiments/cases.jsonl /experiments/results/*.csv /experiments/results/*.json
        /experiments/results/*.md *.sh
    """.split()
    lines = (ROOT / ".gitattributes").read_text("utf-8").splitlines()
    assert len(lines) == len(set(lines))
    assert {f"{pattern} text eol=lf" for pattern in patterns} <= set(lines)


def test_build_context():
    lines = (ROOT / ".dockerignore").read_text("utf-8").splitlines()
    assert lines[0] == "*"
    assert len(lines) == len(set(lines))
    expected = {"!" + name for name in SOURCES}
    for folder in ("prompts", "experiments"):
        # После включения каталога снова закрываем всё, кроме указанных файлов.
        start = lines.index(f"!{folder}/")
        assert lines[start + 1] == f"{folder}/*"
        assert all(lines.index(item) > start + 1 for item in expected if item.startswith(f"!{folder}/"))
        expected.update({f"!{folder}/", f"{folder}/*"})
    assert set(lines[1:]) == expected


def test_image_stages():
    dockerfile = (ROOT / "Dockerfile").read_text("utf-8").replace("\\\n", " ")
    digest = "632b142d1919e68b62ff253ce73cec78dc0ea7ae7809f096f50e36311ac3d0b2"
    assert dockerfile.splitlines()[0] == f"FROM python:3.12-slim-bookworm@sha256:{digest} AS base"
    assert not re.search(r"(?im)^\s*(ADD|ARG|ONBUILD)\b|pytest|safe\.directory|secret|token|api[_-]?key|password",
                         dockerfile)
    assert len(re.findall(r"(?im)^\s*FROM\s", dockerfile)) == 4
    base, *parts = re.split(r"(?m)^FROM base AS (\w+)\n", dockerfile)
    assert "COPY" not in base and "WORKDIR /app" in base
    assert "PYTHONDONTWRITEBYTECODE=1" in base and "PYTHONUNBUFFERED=1" in base
    cleanup = "&& find / -xdev -type f -perm /6000 -exec chmod a-s {} +"
    assert any(line.startswith("RUN groupadd ") and cleanup in line for line in base.splitlines())
    stages = dict(zip(parts[::2], parts[1::2], strict=True))
    assert stages.keys() == LIMITS.keys()
    files = {
        "gateway": {"gateway.py", "llm.py", "metrics.py"},
        "mock_api": {"mock_api.py", "planner.py", "tools.py", "sandbox.py"} | DATA,
        "agent": SOURCES,
    }
    for service, body in stages.items():
        uid = LIMITS[service][0]
        assert re.findall(r"(?im)^\s*USER (.+)$", body) == [f"{uid}:10010"]
        expected = ["python", f"/app/{service}.py"]
        if service == "agent":
            expected = ["python", "/app/main.py", "--workspace", "/workspace", "--repo", "/repo"]
            install = next(line for line in body.splitlines() if "apt-get install" in line)
            assert install.index(" git ") < install.index(cleanup)
            assert body.index("USER ") < body.index("git init")
        entries = re.findall(r"(?im)^\s*ENTRYPOINT (.+)$", body)
        assert [json.loads(entry) for entry in entries] == [expected]
        copied = []
        for args in re.findall(r"(?im)^\s*COPY (.+)$", body):
            *paths, dest = args.split()
            for path in paths:
                assert dest + path.split("/")[-1] == "/app/" + path
            copied.extend(paths)
        assert sorted(copied) == sorted(files[service])


def test_compose_defaults():
    base = (ROOT / "compose.yaml").read_text("utf-8")
    live = (ROOT / "compose.live.yaml").read_text("utf-8")
    for content in (base, live):
        assert not re.search(
            r"(?i)privileged|docker\.sock|seccomp\s*[:=]\s*unconfined|cap_add|"
            r"\b(?:ports|env_file|pid|ipc_mode|uts|userns_mode|name)\s*:|"
            r"\b(?:ipc|network_mode)\s*:\s*['\"]?host|\br?shared\b", content)
    assert "LLM_API_KEY" not in base
    assert "LLM_API_KEY" not in live.split("\n  agent:\n")[1]
    assert "  mock_api: !reset null" in live.splitlines()
    assert "depends_on: !reset {}" in live and 'networks: !override ["egress"]' in live
    for name in ("MODEL_ID", "LLM_API_KEY", "LLM_API_URL"):
        assert "${" + name + ":?" + name + " is required}" in live
    assert base.count("${GATEWAY_IPC_TOKEN:?GATEWAY_IPC_TOKEN is required}") == 2
    assert 'profiles: ["mock"]' in base and '"${MOCK_API_PROFILE:-demo}"' in base
    assert 'network_mode: "none"' in base and "internal: true" in base
    assert 'GATEWAY_ALLOWED_PEER_UID: "10001"' in base
    proxies = base.split("x-no-proxy: &no-proxy\n")[1].split("\n\n")[0].splitlines()
    for name in PROXY_NAMES:
        assert f'  {name}: ""' in proxies
    services = base.split("\nservices:")[1].split("\nvolumes:\n")[0]
    for service in LIMITS:
        body = services.split(f"\n  {service}:\n")[1].split("\n\n")[0]
        assert "    environment:\n      <<: *no-proxy\n" in body
    agent = services.split("\n  agent:\n")[1]
    assert "nocopy: true" in agent
    assert "    stop_signal: SIGTERM" in agent.splitlines()
    assert "    stop_grace_period: 45s" in agent.splitlines()
    assert base.count("condition: service_healthy") == 2
    checks = re.findall(r"(?m)^        - CMD\n        - python\n        - -B\n        - -c\n"
                        r"        - \|\n((?:          .+\n)+)", base)
    assert len(checks) == 2
    for check in checks:
        compile(dedent(check), "healthcheck", "exec")
    for setting in ('cap_drop: ["ALL"]', 'security_opt: ["no-new-privileges:true"]',
                    'restart: "no"', 'init: true', "noexec,nosuid,nodev,size=16m"):
        assert base.count(setting) == 3


def compose_environment(environment):
    # После слияния файлов config --no-interpolate может вернуть список.
    if isinstance(environment, dict):
        return environment
    assert isinstance(environment, list)
    result = {}
    for entry in environment:
        assert isinstance(entry, str)
        name, separator, value = entry.partition("=")
        assert name
        result[name] = value if separator else None
    return result


def test_compose_environment():
    entries = ["AGENT_MODE=mock", "HTTP_PROXY=", "LLM_API_KEY", "TOKEN=a=b", "AGENT_MODE=live"]
    expected = {"AGENT_MODE": "live", "HTTP_PROXY": "", "LLM_API_KEY": None, "TOKEN": "a=b"}
    assert compose_environment(entries) == expected
    assert compose_environment(expected) == expected
    assert compose_environment(entries[::-1])["AGENT_MODE"] == "mock"


# Интеграционные проверки Linux-контейнеров

docker_test = pytest.mark.skipif(
    os.environ.get("RUN_DOCKER_INTEGRATION") != "1",
    reason="Для проверки Docker задайте RUN_DOCKER_INTEGRATION=1",
)
DEMO = ("--task", "Проверь репозиторий и статус сервиса, сохрани сводку в report.txt",
        "--allow-write", "report.txt")
LOG = ("--task", "Покажи последние коммиты")
RUN = ("run", "--rm", "-T", "--pull", "never")
UP = ("up", "-d", "--wait", "--wait-timeout", "45", "--no-build", "--pull", "never", "gateway")


class Project:
    def __init__(self, directory):
        self.name = "wf_test_" + secrets.token_hex(8)
        self.empty = directory / "empty.env"
        self.empty.write_bytes(b"")
        keep = ("PATH", "HOME", "USERPROFILE", "SYSTEMROOT", "TEMP", "TMP", "XDG_RUNTIME_DIR",
                "PROGRAMFILES", "PROGRAMDATA", "LOCALAPPDATA", "APPDATA", "SYSTEMDRIVE",
                "DOCKER_HOST", "DOCKER_CONTEXT", "DOCKER_CONFIG", "DOCKER_CERT_PATH", "DOCKER_TLS_VERIFY")
        self.env = {key: os.environ[key] for key in keep if key in os.environ}
        self.env["GATEWAY_IPC_TOKEN"] = secrets.token_hex(32)
        self.files = []
        self.detached = []

    def docker(self, *args, expected=0, timeout=120):
        config = "config" in args
        try:
            result = subprocess.run(
                ["docker", *args], cwd=ROOT, env=self.env, capture_output=True,
                encoding="utf-8", errors="replace", timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            pytest.fail(f"Docker превысил {timeout} с", pytrace=False)
        if expected is None:
            if result.returncode == 0:
                pytest.fail("Compose принял неполную конфигурацию", pytrace=False)
            return result.stderr
        if result.returncode != expected:
            details = "" if config else result.stderr
            for key in ("LLM_API_KEY", "GATEWAY_IPC_TOKEN"):
                if self.env.get(key):
                    details = details.replace(self.env[key], "[скрыто]")
            pytest.fail(f"Docker вернул {result.returncode}, ожидался {expected}\n{details[-1500:]}", pytrace=False)
        return result.stdout.strip()

    def compose(self, *args, profile=True, **kwargs):
        options = ["compose", "--env-file", str(self.empty), "-p", self.name, "-f", "compose.yaml"]
        for file in self.files:
            options.extend(["-f", str(file)])
        if profile:
            options.extend(["--profile", "mock"])
        return self.docker(*options, *args, **kwargs)

    def python(self, source, *args, options=()):
        return self.compose(*RUN, "--no-deps", *options, "--entrypoint", "python",
                            "agent", "-c", dedent(source), *args)

    def background(self, *args):
        name = self.name + "_agent"
        self.compose("run", "-d", "-T", "--pull", "never", "--no-deps", "--name", name, *args)
        self.detached.append(name)
        return name

    def cleanup(self):
        try:
            for name in self.detached:
                self.docker("rm", "-f", name)
        finally:
            self.compose("down", "-v", "--remove-orphans")


@pytest.fixture(scope="session")
def images(tmp_path_factory):
    directory = tmp_path_factory.mktemp("images")
    build = Project(directory)
    tags = {service: f"{build.name}-{service}:local" for service in LIMITS}
    override = directory / "images.json"
    override.write_text(json.dumps({"services": {k: {"image": v} for k, v in tags.items()}}), "utf-8")
    build.files.append(override)
    try:
        build.compose("build", timeout=900)
        yield override, tags["agent"]
    finally:
        build.compose("down", "-v", "--remove-orphans", "--rmi", "all")


@pytest.fixture
def stack(tmp_path, images):
    project = Project(tmp_path)
    project.files.append(images[0])
    try:
        yield project
    finally:
        project.cleanup()


@docker_test
@pytest.mark.parametrize("live", [False, True])
def test_config(tmp_path, live):
    project = Project(tmp_path)
    required = ["GATEWAY_IPC_TOKEN"]
    if live:
        project.files.append("compose.live.yaml")
        project.env.update(LLM_API_KEY=secrets.token_hex(32),
                           LLM_API_URL="https://api.openai.com/v1/chat/completions",
                           MODEL_ID="integration-test")
        required.extend(["LLM_API_KEY", "LLM_API_URL", "MODEL_ID"])
    else:
        project.compose("config", "--format", "json", profile=False, expected=None)
    for name in required:
        value = project.env.pop(name)
        errors = project.compose("config", "--format", "json", profile=not live, expected=None)
        if name not in errors:
            pytest.fail(f"Нет диагностики обязательной переменной {name}", pytrace=False)
        project.env[name] = value

    renders = [(("--no-interpolate",), not live), ((), not live)]
    if live:
        renders.append(((), True))  # Явно включённый профиль mock не должен вернуть сервис.
    for flags, profile in renders:
        raw = project.compose("config", *flags, "--format", "json", profile=profile)
        # Исключаем значения секретов из диагностики pytest даже при ошибках сравнения.
        for key in ("GATEWAY_IPC_TOKEN", "LLM_API_KEY"):
            if key in project.env:
                raw = raw.replace(project.env[key], f"<{key}>")
        config = json.loads(raw)
        services = config["services"]
        assert set(services) == ({"gateway", "agent"} if live else set(LIMITS))
        for spec in services.values():
            spec["environment"] = compose_environment(spec["environment"])
        agent, gateway = services["agent"], services["gateway"]
        assert agent["network_mode"] == "none" and not agent.get("networks")
        assert agent["depends_on"]["gateway"]["condition"] == "service_healthy"
        mode = "live" if live else "mock"
        assert agent["environment"]["AGENT_MODE"] == gateway["environment"]["GATEWAY_MODE"] == mode
        for service, spec in services.items():
            keys = set(spec["environment"])
            for name in PROXY_NAMES:
                assert spec["environment"][name] == ""
            assert ("LLM_API_KEY" in keys) == (live and service == "gateway")
            assert ("GATEWAY_IPC_TOKEN" in keys) == (service != "mock_api")
            assert not spec.get("ports")
        assert set(gateway["networks"]) == ({"egress"} if live else {"mock_internal"})
        if live:
            assert not gateway.get("depends_on")
            assert not config["networks"]["egress"].get("internal")
        else:
            assert config["networks"]["mock_internal"]["internal"]
            assert gateway["depends_on"]["mock_api"]["condition"] == "service_healthy"
            assert set(services["mock_api"]["networks"]) == {"mock_internal"}
        if not flags:
            assert agent["environment"]["MODEL_ID"] == project.env.get("MODEL_ID", "mock-planner-v1")
            if live:
                assert gateway["environment"]["LLM_API_URL"] == project.env["LLM_API_URL"]
                assert gateway["environment"]["STATUS_API_URL"] == "https://www.githubstatus.com/api/v2/status.json"
            else:
                assert services["mock_api"]["command"] == ["--profile", "demo"]
            ipc = next(v for v in agent["volumes"] if v["target"] == "/run/ipc")
            assert ipc["read_only"] and ipc["volume"]["nocopy"]
            assert not (gateway["volumes"][0].get("volume") or {}).get("nocopy")
            for spec in (agent, gateway):
                if spec["environment"].get("GATEWAY_IPC_TOKEN") != "<GATEWAY_IPC_TOKEN>":
                    pytest.fail("Токен IPC не передан", pytrace=False)
            if live and gateway["environment"].get("LLM_API_KEY") != "<LLM_API_KEY>":
                pytest.fail("Ключ не передан шлюзу", pytrace=False)


RUNTIME = f"""
import os, sys
from pathlib import Path

uid, mib, cpu, pids = sys.argv[1:]
assert os.getuid() == int(uid) and os.getgid() == 10010
assert "LLM_API_KEY" not in os.environ
assert ("GATEWAY_IPC_TOKEN" in os.environ) == (uid != "10003")
for name in {PROXY_NAMES!r}:
    assert os.environ.get(name, "") == "", name
group = Path("/sys/fs/cgroup")
assert (group / "cgroup.controllers").exists(), "Требуется cgroup v2"
assert int((group / "memory.max").read_text()) == int(mib) * 1024**2
assert (group / "memory.swap.max").read_text().strip() == "0", "Запрет swap не применён"
assert int((group / "pids.max").read_text()) == int(pids)
quota, period = map(int, (group / "cpu.max").read_text().split())
assert quota / period == float(cpu)
status = dict(line.split(":", 1) for line in Path("/proc/self/status").read_text().splitlines())
assert status["NoNewPrivs"].strip() == "1"
assert status["CapEff"].strip() == "0000000000000000"
assert "Max processes" in Path("/proc/self/limits").read_text()
mounts = Path("/proc/self/mountinfo").read_text().splitlines()
tmp = next(line for line in mounts if line.split()[4] == "/tmp")
assert " - tmpfs " in tmp
assert {{"noexec", "nosuid", "nodev", "rw"}} <= set(tmp.split()[5].split(","))
fs = os.statvfs("/tmp")
assert fs.f_blocks * fs.f_frsize == 16 * 1024**2
Path("/tmp/check").write_bytes(b"ok")
"""


def check_container(stack, name, service):
    uid, mib, cpu, pids = LIMITS[service]
    fields = ["Config.User", "HostConfig", "Mounts", "NetworkSettings.Ports", "Config.StopSignal"]
    fields.append("Config.StopTimeout" if service == "agent" else "State.Health.Status")
    template = "\n".join("{{json ." + key + "}}" for key in fields)
    data = stack.docker("inspect", "--format", template, name)
    user, host, mounts, ports, stop_signal, timeout_or_health = map(json.loads, data.splitlines())
    if service == "agent":
        assert stop_signal == "SIGTERM" and timeout_or_health == 45
    else:
        assert stop_signal == "SIGINT" and timeout_or_health == "healthy"
    assert user == f"{uid}:10010"
    assert host["ReadonlyRootfs"] is True and host["Privileged"] is False
    assert host["CapDrop"] == ["ALL"] and not host["CapAdd"]
    assert "no-new-privileges:true" in host["SecurityOpt"]
    assert not {"seccomp:unconfined", "seccomp=unconfined"}.intersection(host["SecurityOpt"])
    for key in ("PidMode", "UTSMode", "UsernsMode"):
        assert not host[key]
    assert host["IpcMode"] in ("", "private", "shareable")
    assert host["Init"] is True and host["RestartPolicy"]["Name"] == "no"
    assert not host["PortBindings"] and not any((ports or {}).values())
    network = "none" if service == "agent" else stack.name + "_mock_internal"
    assert host["NetworkMode"] == network
    assert host["Memory"] == host["MemorySwap"] == mib * 1024**2
    assert host["NanoCpus"] == int(cpu * 1e9) and host["PidsLimit"] == pids
    assert host["LogConfig"]["Type"] == "json-file"
    assert host["LogConfig"]["Config"]["max-size"] == "10m"
    assert host["LogConfig"]["Config"]["max-file"] == "3"
    expected = {
        "agent": {"/workspace": True, "/state": True, "/run/ipc": False},
        "gateway": {"/run/ipc": True},
        "mock_api": {},
    }
    volumes = {}
    for mount in mounts:
        assert "docker.sock" not in str(mount)
        assert mount.get("Propagation") not in ("shared", "rshared")
        if mount["Type"] == "tmpfs":
            assert mount["Destination"] == "/tmp"
            continue
        assert mount["Type"] == "volume"
        path = mount["Destination"]
        assert mount["Name"] == stack.name + "_" + path.split("/")[-1]
        volumes[path] = mount["RW"]
    assert volumes == expected[service]
    stack.docker("exec", name, "python", "-c", RUNTIME, *map(str, LIMITS[service]))


@docker_test
def test_runtime_limits(stack):
    stack.compose(*UP)
    agent = stack.background("--entrypoint", "python", "agent", "-c", "import time; time.sleep(120)")
    for service in LIMITS:
        name = agent if service == "agent" else stack.compose("ps", "-q", service)
        check_container(stack, name, service)


def report_snapshot(stack):
    return stack.python("""
        from pathlib import Path
        file = Path("/workspace/report.txt")
        print(file.stat().st_ino, file.stat().st_mtime_ns, file.read_bytes().hex())
    """)


def check_conflict(stack):
    before = report_snapshot(stack)
    stack.compose(*RUN, "agent", *DEMO, expected=4)
    assert report_snapshot(stack) == before
    stack.python("""
        import sqlite3
        db = sqlite3.connect("file:/state/metrics.sqlite3?mode=ro", uri=True)
        row = db.execute("SELECT status, reason FROM runs ORDER BY rowid DESC LIMIT 1").fetchone()
        assert row == ("error", "exists"), row
    """)


@docker_test
def test_demo_offline_and_dashboard(stack):
    stack.compose(*UP)
    stack.compose(*RUN, "agent", *DEMO)
    summary = bytes.fromhex(report_snapshot(stack).split()[-1]).decode("utf-8")
    assert summary == "Изменено: 0\nНовых записей: 0\nСервис: ok"
    stack.compose("down")
    stack.compose(*UP)
    stack.compose(*RUN, "agent", *LOG)
    stack.compose(*RUN, "agent", "--task", "Покажи файлы в рабочей папке и прочитай report.txt")
    check_conflict(stack)

    stack.compose("down")
    stack.env.update(MOCK_API_PROFILE="ab", MODEL_ID="mock-planner-ab-v1")
    stack.compose(*UP)
    result = stack.compose(*RUN, "-e", "AB_CODE_COMMIT=" + "a" * 40, "--entrypoint", "python",
                           "agent", "/app/experiment.py", "--mode", "mock", "--limit", "4", "--repeats", "1",
                           timeout=240)
    match = re.search(r"Серия ([a-f0-9-]+) complete \(8\)", result)
    assert match and UUID(match[1]).version == 4
    stack.compose(*RUN, "--no-deps", "--entrypoint", "python",
                  "agent", "/app/dashboard.py", "--batch-id", match[1])
    stack.python("""
        import sys
        from pathlib import Path
        html = (Path("/state") / sys.argv[1] / "dashboard.html").read_text("utf-8")
        assert sys.argv[1] in html and "<html" in html
    """, match[1])


NO_ROUTE = """
import errno, socket, sys
if sys.argv[1] == "agent":
    assert [name for _, name in socket.if_nameindex()] == ["lo"]
    assert len(open("/proc/net/route").read().splitlines()) == 1
with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as client:
    client.settimeout(2)
    result = client.connect_ex((sys.argv[2], int(sys.argv[3])))
    assert result in (errno.ENETUNREACH, errno.EHOSTUNREACH, errno.EACCES), result
"""

STATUS = """
import os, socket, time
from gateway import GatewayClient, GatewayError

assert socket.SO_PEERCRED
with socket.socket(socket.AF_UNIX) as probe:
    probe.settimeout(1)
    probe.connect("/run/ipc/gateway.sock")
client = GatewayClient(os.environ["GATEWAY_ENDPOINT"], ipc_token=os.environ["GATEWAY_IPC_TOKEN"],
                       expected_mode="mock")
try:
    value, attempts = client.status(time.monotonic() + 8)
except GatewayError as error:
    assert os.getuid() == 10003 and error.reason in ("ipc_unknown", "upstream") and not error.attempts
else:
    assert os.getuid() == 10001 and value == "ok" and len(attempts) == 1
"""


@docker_test
def test_isolation_and_volume_reuse(stack):
    # Первый клиент не должен заполнять новый том сокета.
    stack.python('from pathlib import Path; assert not Path("/run/ipc/gateway.sock").exists()')
    stack.compose(*UP)
    mock = stack.compose("ps", "-q", "mock_api")
    ip = stack.docker("inspect", "--format", "{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}", mock)
    stack.python(NO_ROUTE, "agent", ip, "18080")
    stack.python(NO_ROUTE, "agent", "1.1.1.1", "443")
    for service in ("mock_api", "gateway"):
        stack.compose("exec", "-T", service, "python", "-c", NO_ROUTE, service, "1.1.1.1", "443")
    stack.compose("exec", "-T", "gateway", "python", "-c",
                  'from pathlib import Path; Path("/run/ipc/replacement").touch()')
    stack.python("""
        import errno, socket, stat
        from pathlib import Path

        ipc = Path("/run/ipc")
        path = ipc / "gateway.sock"
        for directory, uid, mode in ((ipc, 10002, 0o750), (path, 10002, 0o660),
                                     (Path("/workspace"), 10001, 0o700), (Path("/state"), 10001, 0o700)):
            info = directory.stat()
            assert (info.st_uid, info.st_gid, stat.S_IMODE(info.st_mode)) == (uid, 10010, mode)
        assert path.is_socket()
        with socket.socket(socket.AF_UNIX) as sock:
            for change in (lambda: sock.bind(str(ipc / "other.sock")), path.unlink,
                           lambda: path.rename(ipc / "moved.sock"), lambda: (ipc / "replacement").replace(path),
                           lambda: Path("/app/write").touch(), lambda: Path("/repo/write").touch()):
                try:
                    change()
                except OSError as error:
                    assert error.errno in (errno.EROFS, errno.EACCES), error
                else:
                    raise AssertionError("Запись разрешена")
    """)
    stack.python(STATUS)
    stack.python(STATUS, options=("--user", "10003:10010"))
    stack.python(STATUS)
    stack.compose("stop", "gateway")
    stack.compose(*RUN, "--no-deps", "agent", *LOG, expected=4)
    stack.python("""
        import sqlite3
        db = sqlite3.connect("file:/state/metrics.sqlite3?mode=ro", uri=True)
        calls = db.execute("SELECT kind, attempt, status, reason FROM calls").fetchall()
        assert calls == [("llm", 0, "error", "upstream")], calls
        assert not db.execute("SELECT 1 FROM steps").fetchone()
    """)
    stack.compose(*UP)
    stack.python(STATUS)


@docker_test
def test_files_git_and_journal(stack):
    stack.python(r"""
        import time
        from pathlib import Path
        import metrics, tools

        work = Path("/workspace")
        name = "я" * 48 + ".txt"
        tools.create_file(work, name, "первая\r\nвторая\n")
        (work / "link").symlink_to(name)
        (work / ("x" * 101)).touch()
        assert tools.list_files(work) == [name]
        for action, reason in ((lambda: tools.create_file(work, name, "replace"), "exists"),
                               (lambda: tools.read_text(work, "link"), "policy")):
            try:
                action()
            except tools.ToolError as error:
                assert error.reason == reason
            else:
                raise AssertionError(reason)
        assert (work / name).read_bytes() == "первая\nвторая\n".encode()
        assert tools.read_text(work, name) == "первая\nвторая\n"

        repo = Path("/repo")
        assert repo.stat().st_uid == 10001
        config = (repo / ".git/config").read_text().lower()
        assert not any(word in config for word in ("fsmonitor", "filter", "include", "safe", "directory"))
        assert tools.list_files(repo) == ["README.txt"]
        status = tools.git_status(repo, time.monotonic() + 10)
        assert status.changed == status.untracked == status.exit_code == 0
        log, _ = tools.git_log(repo, time.monotonic() + 10)
        assert len(log) == 1 and log[0][1] == 1704067200

        state = Path("/state")
        with metrics.open_metrics(state / "metrics.sqlite3") as session:
            assert (state / ".metrics.lock").is_file()
            db = session.db
            assert db.execute("PRAGMA journal_mode").fetchone() == ("delete",)
            db.execute("BEGIN IMMEDIATE")
            db.execute("CREATE TABLE probe (id INTEGER)")
            assert (state / "metrics.sqlite3-journal").stat().st_size > 0
            db.rollback()
            assert not (state / "metrics.sqlite3-journal").exists()
    """)


@docker_test
def test_git_ownership(stack, images, tmp_path):
    directory = tmp_path / "build"
    directory.mkdir()
    (directory / "Dockerfile").write_text(dedent(f"""\
        FROM {images[1]}
        USER 0
        RUN cp -R /repo /foreign && chown -R 10002:10010 /foreign && chmod -R a+rX /foreign
        USER 10001:10010
    """), encoding="utf-8", newline="\n")
    tag = stack.name + "-foreign:local"
    stack.docker("build", "--pull=false", "-t", tag, str(directory))
    try:
        stack.docker("run", "--rm", "--pull", "never", "--read-only", "--network", "none",
                     "--cap-drop", "ALL", "--security-opt", "no-new-privileges:true",
                     "--tmpfs", "/tmp:rw,noexec,nosuid,nodev,size=16m,mode=1777",
                     "--entrypoint", "python", tag, "-c", dedent("""
            import os, subprocess, time
            from pathlib import Path
            import tools

            repo = Path("/foreign")
            assert os.getuid() == 10001 and repo.stat().st_uid == 10002
            config = repo / ".git/config"
            original = config.read_bytes()
            assert b"safe" not in original.lower()
            empty = Path("/tmp/global")
            empty.touch()
            env = dict(PATH="/usr/bin:/bin", HOME="/tmp", LC_ALL="C", GIT_CONFIG_NOSYSTEM="1",
                       GIT_CONFIG_GLOBAL=str(empty), GIT_TERMINAL_PROMPT="0")
            result = subprocess.run(["git", "--no-optional-locks", "status"], cwd=repo,
                                    capture_output=True, timeout=10, env=env)
            assert result.returncode == 128 and b"detected dubious ownership" in result.stderr
            for operation in (tools.git_status, tools.git_log):
                try:
                    operation(repo, time.monotonic() + 10)
                except tools.ToolError as error:
                    assert error.reason == "git_ownership" and error.exit_code == 128
                else:
                    raise AssertionError("Git принял чужой репозиторий")
            assert config.read_bytes() == original and empty.read_bytes() == b""
        """))
    finally:
        stack.docker("image", "rm", tag)


WAIT_RUNNING = """
import sqlite3, sys, time
from contextlib import closing
from pathlib import Path

kind = sys.argv[1]
deadline = time.monotonic() + 25
uri = "file:/state/metrics.sqlite3?mode=ro"
while time.monotonic() < deadline:
    if Path("/state/metrics.sqlite3").exists():
        try:
            with closing(sqlite3.connect(uri, uri=True, timeout=0)) as db:
                if db.execute("SELECT 1 FROM sqlite_master WHERE name='calls'").fetchone():
                    row = db.execute(
                        "SELECT run_id FROM runs JOIN calls USING (run_id) "
                        "WHERE runs.status='running' AND calls.status='running' AND calls.kind=?", (kind,)
                    ).fetchone()
                    if row and (kind != "create_file" or Path("/workspace/report.txt").is_file()):
                        print(row[0])
                        break
        except sqlite3.OperationalError as error:
            if not any(word in str(error).lower() for word in ("locked", "busy")):
                raise
    time.sleep(0.05)
else:
    raise AssertionError("Активный вызов не найден")
"""

PAUSE_AFTER_WRITE = """
import time
from pathlib import Path
import metrics, tools

with metrics.open_metrics("/state/metrics.sqlite3") as session:
    db = session.db
    run = metrics.start_run(db, "cli_mock", "mock-planner-v1", "a")
    metrics.record_plan(db, run, ("create_file",))
    metrics.begin_call(db, run, 1, "create_file", 1)
    tools.create_file(Path("/workspace"), "report.txt", "сохранено", confirmed_path="report.txt")
    time.sleep(90)
"""


@docker_test
@pytest.mark.parametrize("signal,kind", [("TERM", "llm"), ("KILL", "llm"), ("KILL", "create_file")])
def test_interruption(stack, tmp_path, signal, kind):
    if kind == "llm":
        delay = tmp_path / "delay.json"
        command = ["--profile", "demo", "--scenario", "delay", "--delay-s", "15"]
        delay.write_text(json.dumps({"services": {"mock_api": {"command": command}}}), "utf-8")
        stack.files.append(delay)
    stack.compose(*UP)
    if kind == "llm":
        agent = stack.background("agent", *LOG)
    else:
        agent = stack.background("--entrypoint", "python", "agent", "-c", PAUSE_AFTER_WRITE)
    run_id = str(UUID(stack.python(WAIT_RUNNING, kind)))
    if signal == "TERM":
        stack.docker("stop", agent)
    else:
        stack.docker("kill", "--signal=KILL", agent)
    assert stack.docker("wait", agent, timeout=45) == ("143" if signal == "TERM" else "137")
    assert stack.docker("inspect", "--format", "{{.State.OOMKilled}}", agent) == "false"

    if signal == "TERM":
        # Пишущая сессия восстановила бы оставшийся running и скрыла исход остановки.
        stack.python("""
            import sqlite3, sys
            db = sqlite3.connect("file:/state/metrics.sqlite3?mode=ro", uri=True)
            row = db.execute("SELECT status FROM runs WHERE run_id=?", (sys.argv[1],)).fetchone()
            assert row == ("cancelled",), row
        """, run_id)
        return

    stack.python("""
        import sys
        import metrics
        with metrics.open_metrics("/state/metrics.sqlite3") as session:
            db = session.db
            assert db.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
            for table in ("runs", "calls", "steps"):
                assert not db.execute(f"SELECT 1 FROM {table} WHERE status='running'").fetchone()
                if table == "steps" and sys.argv[2] == "llm":
                    continue
                rows = db.execute(f"SELECT status, reason FROM {table} WHERE run_id=?", (sys.argv[1],))
                assert rows.fetchall() == [("error", "interrupted")]
    """, run_id, kind)
    if kind == "create_file":
        assert bytes.fromhex(report_snapshot(stack).split()[-1]).decode() == "сохранено"
        check_conflict(stack)

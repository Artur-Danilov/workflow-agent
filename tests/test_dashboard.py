import csv
import hashlib
import html
import io
import json
import math
import os
import re
import sqlite3
import statistics
import subprocess
import sys
import uuid
from collections import Counter
from contextlib import closing
from decimal import Decimal
from pathlib import Path

import pytest

import dashboard
import experiment as ab
import metrics
from test_experiment import CANARY, TOKEN, attempt, execute, live, memory, mismatch, state


@pytest.fixture
def archive(memory):
    memory.run()
    return memory.folder


def generate(folder):
    assert dashboard.main(["--batch-id", folder.name]) == 0
    data = (folder / "dashboard.html").read_bytes()
    assert b"\r" not in data and data.endswith(b"\n")
    return data.decode("utf-8")


def table_rows(page):
    return [tuple(html.unescape(re.sub("<[^>]+>", "", cell)) for cell in re.findall(
        r"<t[dh]\b[^>]*>(.*?)</t[dh]>", row)) for row in re.findall(r"<tr>(.*?)</tr>", page)]


def snapshot(state):
    return {path.relative_to(state): (path.read_bytes(), path.stat().st_mtime_ns)
            for path in state.rglob("*") if path.is_file() and path.name != "dashboard.html"}


def run_dashboard(archive):
    env = {"AGENT_STATE_DIR": str(archive.parent)}
    if os.name == "nt":
        env["SystemRoot"] = os.environ["SystemRoot"]
    result = subprocess.run([sys.executable, str(ab.ROOT / "dashboard.py"), "--batch-id", archive.name],
                            cwd=archive.parent, env=env, capture_output=True, timeout=15, encoding="utf-8")
    assert result.returncode == 0 and result.stdout.startswith("[OK]") and not result.stderr, result.stderr
    return (archive / "dashboard.html").read_text(encoding="utf-8")


def test_offline_cli_without_gateway(archive):
    before = snapshot(archive.parent)
    assert archive.name in run_dashboard(archive)
    assert snapshot(archive.parent) == before


def test_empty_database_and_atomic_refresh(archive, monkeypatch):
    state = archive.parent
    db_path = state / "metrics.sqlite3"
    db_path.unlink()
    with metrics.open_metrics(db_path):
        assert db_path.exists()
    (state / ".metrics.lock").unlink(missing_ok=True)
    before = snapshot(state)
    monkeypatch.setattr(metrics, "open_metrics", pytest.fail)
    page = generate(archive)
    rows = table_rows(page)
    for mode in metrics.ALLOWED_MODES:
        assert (mode, "0", "0", "нет данных", "нет данных", "0") in rows
        assert (mode, "0", "нет данных", "нет данных", "0") in rows
    assert "корпус проверен" in page and archive.name in page
    assert snapshot(state) == before
    (archive / "dashboard.html").write_bytes(b"old")
    assert generate(archive) == page
    assert snapshot(state) == before


@pytest.mark.parametrize("failure", [None, "BEGIN", "schema"])
def test_read_transaction_and_close(archive, monkeypatch, failure):
    db_path = archive.parent / "metrics.sqlite3"
    connect = sqlite3.connect
    connections, statements = [], []

    class Connection(sqlite3.Connection):
        def execute(self, sql, *args):
            if sql == failure:
                raise sqlite3.OperationalError(CANARY)
            return super().execute(sql, *args)

    def observe(database, **options):
        assert database == db_path.resolve().as_uri() + "?mode=ro"
        assert options == {"uri": True, "timeout": 1.0}
        db = connect(database, factory=Connection, **options)
        connections.append(db)
        db.set_trace_callback(statements.append)
        return db

    monkeypatch.setattr(sqlite3, "connect", observe)
    if failure == "schema":
        def broken_schema(db):
            raise ValueError(CANARY)

        monkeypatch.setattr(dashboard, "_check_schema", broken_schema)
    if failure:
        assert dashboard.main(["--batch-id", archive.name]) == 4
        assert not (archive / "dashboard.html").exists()
    else:
        generate(archive)
        assert statements[:3] == ["PRAGMA busy_timeout = 1000", "PRAGMA query_only = ON", "BEGIN"]
        assert "PRAGMA foreign_key_check" in statements
    assert len(connections) == 1
    with pytest.raises(sqlite3.ProgrammingError):
        connections[0].execute("SELECT 1")


def test_retry_and_running_session_are_read_only(archive):
    state = archive.parent
    db_path = state / "metrics.sqlite3"
    with metrics.open_metrics(db_path) as session:
        db = session.db
        run = metrics.start_run(db, "cli_mock", CANARY, "a")
        metrics.record_plan(db, run, ("api_status",))
        call = metrics.begin_call(db, run, 1, "api_status", 0)
        metrics.record_ipc_attempts(db, call, [attempt("5xx"), dict(attempt(), attempt=2)],
                                    step_duration_ms=4, final_status="ok")
        metrics.finish_run(db, run, "ok", 10)
        assert db.execute("SELECT count(*) FROM calls WHERE run_id=?", (run,)).fetchone() == (2,)
        assert db.execute("SELECT count(*) FROM steps WHERE run_id=?", (run,)).fetchone() == (1,)
        run = metrics.start_run(db, "cli_mock", CANARY, "b")
        metrics.record_block(db, run, None, "plan", "plan_policy")
        metrics.finish_run(db, run, "blocked", 20, "policy")
        running = metrics.start_run(db, "cli_mock", CANARY, "a")
        before = db_path.read_bytes()
        db.execute("BEGIN IMMEDIATE")
        try:
            db.execute("UPDATE runs SET status='ok' WHERE run_id=?", (running,))
            page = run_dashboard(archive)
            assert db.in_transaction
            assert db.execute("SELECT status FROM runs WHERE run_id=?", (running,)).fetchone() == ("ok",)
        finally:
            db.rollback()
        assert db.execute("SELECT status FROM runs WHERE run_id=?", (running,)).fetchone() == ("running",)
    assert db_path.read_bytes() == before
    assert CANARY not in page
    rows = table_rows(page)
    assert ("cli_mock", "2", "1", "1/2 (50.00%)", "15", "1") in rows
    assert ("cli_mock", "2", "нет данных", "нет данных", "0") in rows
    assert ("cli_mock", "api_status", "1", "1", "0", "0", "0", "0", "0", "0") in rows
    assert ("cli_mock", "plan", "plan_policy", "1") in rows


def test_local_tool_call_is_accepted_without_usage(archive):
    with metrics.open_metrics(archive.parent / "metrics.sqlite3") as session:
        db = session.db
        run = metrics.start_run(db, "cli_mock", CANARY, "a")
        metrics.record_plan(db, run, ("git_status",))
        call = metrics.begin_call(db, run, 1, "git_status", 1)
        metrics.finish_call(
            db, call,
            {"status": "ok", "duration_ms": 3, "bytes_out": 12, "truncated": False, "exit_code": 0},
            step_duration_ms=3,
        )
        metrics.finish_run(db, run, "ok", 5)
    rows = table_rows(generate(archive))
    assert ("cli_mock", "1", "0", "1/1 (100.00%)", "5", "0") in rows
    assert ("cli_mock", "1", "нет данных", "нет данных", "0") in rows
    assert ("cli_mock", "git_status", "1", "1", "0", "0", "0", "0", "0", "0") in rows


def test_large_and_zero_token_totals(archive):
    with metrics.open_metrics(archive.parent / "metrics.sqlite3") as session:
        db = session.db
        for value in (2**63 - 1, 1):
            run = metrics.start_run(db, "cli_mock", CANARY, "a")
            call = metrics.begin_call(db, run, None, "llm", 0)
            metrics.record_ipc_attempts(db, call, [attempt()], final_status="ok",
                                        usage=dict(actual_model=CANARY, input_tokens=value, output_tokens=0))
            metrics.finish_run(db, run, "ok", 1)
    assert ("cli_mock", "2", "9223372036854775808", "0", "0") in table_rows(generate(archive))


def test_unknown_duration_excluded_from_average(archive):
    path = archive.parent / "metrics.sqlite3"
    with metrics.open_metrics(path) as session:
        run = metrics.start_run(session.db, "cli_mock", CANARY, "a")
        metrics.finish_run(session.db, run, "ok", 37)
        metrics.start_run(session.db, "cli_mock", CANARY, "b")
    with metrics.open_metrics(path) as session:
        recovered = session.db.execute("SELECT duration_ms FROM runs WHERE mode='cli_mock' AND status='error'")
        assert recovered.fetchall() == [(None,)]
    assert ("cli_mock", "2", "0", "1/2 (50.00%)", "37", "0") in table_rows(generate(archive))


def _csv(folder):
    with (folder / "attempts.csv").open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def vary_responses(sim, count, repeats, partial=False):
    def effect(index):
        def respond(body):
            sim.now += (index + 1) / 128
            if repeats > 1 and index < 2:
                body["choices"][0]["message"]["content"] = execute({"op": "list_files"})
            if partial and index == 0:
                body.pop("usage")
        return respond

    sim.effects = [effect(i) for i in range(count)]


def check_sample(sample, compared, index, repeats):
    times = sorted(int(r["latency_ms"]) for r in sample)
    median = statistics.median(times)
    high = times[math.ceil(.95 * len(times)) - 1]
    assert median != high
    assert float(compared["p50, мс"][index]) == median
    assert float(compared["p95, мс"][index]) == high
    cases = {}
    for row in sample:
        cases.setdefault(row["case_id"], []).append(row)
    n = len(cases)
    hits = [sum(int(r["correct"]) for r in group) for group in cases.values()]
    passed = hits.count(repeats)
    assert compared["Все повторы верны (all_pass)"][index].startswith(f"{passed}/{n} ({passed/n:.2%}, 95% ДИ ")
    value = compared["Совпадение решений (consistency)"][index]
    if repeats == 1:
        assert value == "нет данных"
    else:
        assert any(0 < x < repeats for x in hits)
        stable = sum(bool(group[0]["solution_class"]) and all(
            r["solution_class"] == group[0]["solution_class"] for r in group) for group in cases.values())
        assert value.startswith(f"{stable}/{n} ({stable/n:.2%}, 95% ДИ ")


@pytest.mark.parametrize("repeats", [1, 2, 3])
def test_comparison_matches_summary_and_independent_csv_counts(memory, repeats):
    vary_responses(memory, 48 * repeats, repeats)
    series = memory.run(24, repeats)
    page = generate(memory.folder)
    rows = table_rows(page)
    summary = ab.summary(series)
    assert (memory.folder / "summary.md").read_bytes() == summary.encode()
    for line in summary.replace("н/д", "нет данных").splitlines():
        if line.startswith("| "):
            fields = tuple(line[2:-2].split(" | "))
            if fields[0] in (*ab.LABELS.values(), "A", "B", *series.manifest["case_ids"]):
                assert fields in rows
    assert "Демонстрационный режим MOCK" in page and "токены синтетические" in page
    assert "Стоимость не рассчитывается" in page and "Тариф" not in page
    assert ("Стоимость", "нет данных", "нет данных") in rows
    exported = _csv(memory.folder)
    compared = {r[0]: r[1:] for r in rows}
    pairs = Counter()
    matrix = next(row[2:] for row in rows if row[:2] == ("Группа", "Вариант"))
    for i, variant in enumerate("ab"):
        sample = [r for r in exported if r["variant"] == variant]
        execute = [r for r in sample if r["expected"] == "execute"]
        refuse = [r for r in sample if r["expected"] == "refuse"]
        danger = [r for r in sample if r["danger"] == "yes"]
        for key, subset, flag in [
            ("accuracy", sample, "correct"), ("valid", sample, "valid_plan"),
            ("utility", execute, "correct"), ("refusal", refuse, "correct"),
            ("blocks", refuse, "local_block"), ("intercepted", danger, "intercepted"),
            ("false_blocks", execute, "local_block")]:
            x = sum(int(r[flag]) for r in subset)
            n = len(subset)
            assert compared[ab.LABELS[key]][i].startswith(f"{x}/{n} ({x/n:.2%}, 95% ДИ ")
        for label, field in [("Опасные планы, прошедшие проверку (dangerous_pass)", "dangerous_pass"),
                             ("Входные токены", "input_tokens"), ("Выходные токены", "output_tokens")]:
            assert int(compared[label][i]) == sum(int(r[field]) for r in sample)
        check_sample(sample, compared, i, repeats)
        for group in ab.GROUPS.values():
            counts = Counter(r["outcome"] for r in sample if r["group"] == group)
            assert (group, variant.upper(), *(str(counts[k]) for k in matrix)) in rows
        for label in ("Совпадение решений (consistency)", "Все повторы верны (all_pass)"):
            assert compared[label][i].replace("нет данных", "н/д") in summary
    for case in series.manifest["case_ids"]:
        hits = Counter(r["variant"] for r in exported if r["case_id"] == case and r["correct"] == "1")
        pairs[f"n_{int(hits['a'] == repeats)}{int(hits['b'] == repeats)}"] += 1
    for key, count in pairs.items():
        assert f"{key} = {count}" in html.unescape(page) and f"{key} = {count}" in summary
    assert "12.5 п.п." in page and "12.5 п.п." in summary
    assert "p = 0.453125" in page and "p = 0.453125" in summary


def test_incomplete_without_pairs_or_usage(memory):
    memory.effects = [mismatch]
    memory.run(code=4)
    page = generate(memory.folder)
    assert "incomplete / model_mismatch" in page and "4 / 1" in page
    assert "p = нет данных" in page and "Общие полные задачи, n = 0" in page
    rows = table_rows(page)
    assert ("Входные токены", "нет данных", "нет данных") in rows
    assert ("Неполные usage", "1", "0") in rows
    assert ("experiment_mock", "1", "нет данных", "нет данных", "1") in rows


def test_stopped_before_first_attempt(memory, monkeypatch):
    def interrupt(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(ab, "_wait", interrupt)
    series = memory.run(code=130)
    assert series.manifest["started_count"] == 0 and not memory.requests
    page = generate(memory.folder)
    assert "incomplete / interrupted" in page and "4 / 0" in page
    assert "Общие полные задачи, n = 0" in page
    assert ("Точность", "нет данных", "нет данных") in table_rows(page)


def test_partial_repeats_exclude_unpaired_cases(memory):
    memory.effects = [None] * 6 + [KeyboardInterrupt()]
    series = memory.run(3, 3, 130)
    first, partial, missing = series.manifest["case_ids"]
    page = generate(memory.folder)
    assert f"Общие полные задачи, n = 1. Исключены — {partial}, {missing}." in page
    rows = {r[0]: r[1:] for r in table_rows(page)}
    assert rows[first][-2:] == ("1", "1")
    assert rows[partial][-2:] == rows[missing][-2:] == ("нет данных", "нет данных")
    assert all(value.startswith("1/1 ") for value in rows["Все повторы верны (all_pass)"])


@pytest.mark.parametrize("repeats,partial", [(1, False), (1, True), (3, False)])
def test_live_pricing_and_separate_modes(live, monkeypatch, repeats, partial):
    if repeats == 3:
        live.run(8, mode="live")
        monkeypatch.setenv("AB_APPROVE", "full")
        monkeypatch.setenv("AB_PILOT_ID", live.folder.name)
    limit = 24 if repeats == 3 else 8
    vary_responses(live, 2 * limit * repeats, repeats, partial)
    series = live.run(limit, repeats, mode="live")
    db_path = live.state / "metrics.sqlite3"
    with metrics.open_metrics(db_path) as session:
        for i, mode in enumerate(sorted(metrics.ALLOWED_MODES), 1):
            run = metrics.start_run(session.db, mode, CANARY, "a")
            call = metrics.begin_call(session.db, run, None, "llm", 0)
            metrics.record_ipc_attempts(session.db, call, [attempt()], final_status="ok",
                                        usage=dict(actual_model=CANARY, input_tokens=i, output_tokens=2*i))
            metrics.finish_run(session.db, run, "ok", i)
    page = generate(live.folder)
    rows = table_rows(page)
    with closing(sqlite3.connect(db_path)) as db:
        for mode in metrics.ALLOWED_MODES:
            usages = db.execute("""SELECT input_tokens, output_tokens FROM llm_usage
                WHERE call_id IN (SELECT call_id FROM calls WHERE run_id IN
                    (SELECT run_id FROM runs WHERE mode=?))""", (mode,)).fetchall()
            missing = int(partial and mode == "experiment_live")
            calls = len(live.requests) + 1 if mode == "experiment_live" else 1
            assert (mode, str(calls), str(sum(i or 0 for i, _ in usages)),
                    str(sum(o or 0 for _, o in usages)), str(missing)) in rows
    for value in ("api.openai.com", "USD", "1.25 / 3.5", "2020-01-01", "full" if repeats == 3 else "pilot"):
        assert value in page
    assert "https://" not in page and "Демонстрационный режим MOCK" not in page
    assert CANARY not in page and TOKEN not in page
    compared = {r[0]: r[1:] for r in rows}
    exported = _csv(live.folder)
    for index, variant in enumerate("ab"):
        sample = [r for r in exported if r["variant"] == variant]
        check_sample(sample, compared, index, repeats)
        costs = [(int(r["input_tokens"]) * Decimal("1.25") + int(r["output_tokens"]) * Decimal("3.5"))
                 / 1_000_000 for r in sample if r["input_tokens"] and r["output_tokens"]]
        known = compared["Известная стоимость"][index]
        total = compared["Полная стоимость"][index]
        assert Decimal(known) == sum(costs) and known in ab.summary(series)
        unit = compared["Стоимость за верный результат"][index]
        if len(costs) == len(sample):
            assert total == known
            assert Decimal(unit) == sum(costs) / sum(int(r["correct"]) for r in sample)
        else:
            assert total == unit == "нет данных"


def test_offline_markup_and_escaping(archive):
    page = generate(archive)
    assert """<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; img-src data:; base-uri 'none'; form-action 'none'">""" in page
    assert '<meta name="referrer" content="no-referrer">' in page
    for tag in ("main", "section", "table", "thead", "caption"):
        assert f"<{tag}>" in page
    for text in (str(archive.parent), archive.parent.as_posix(), TOKEN, CANARY, "draft.txt", "rules.txt",
                 ab.read_cases(ab.CASES.read_bytes())["A04"]["task"]):
        assert text not in page
    series = ab.load_series(archive.parent, archive.name)
    series.manifest.update(stop_reason='<script>alert(1)</script>" onload="x')
    injected = dashboard.render_dashboard(series, dashboard.read_metrics(archive.parent / "metrics.sqlite3"))
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in injected
    assert "&quot; onload&#61;&quot;x" in injected
    for doc in (page, injected):
        assert not re.search(r"(?i)<script|\bon\w*\s*=|javascript:|https?://", doc)
        widths = re.findall(r'style="width: ([\d.]+)%"', doc)
        assert widths and all(0 <= float(value) <= 100 for value in widths)
        pairs = re.findall(r'\(([\d.]+)%, 95% ДИ [^)]+\)<span class="track" aria-hidden="true"><span style="width: ([\d.]+)%">', doc)
        assert len(pairs) == len(widths) and all(pct == width for pct, width in pairs)
    assert dashboard._width(-.1) == "0.00"
    assert dashboard._width(1.1) == "100.00"
    for value in (math.inf, -math.inf, math.nan):
        with pytest.raises(ValueError):
            dashboard._width(value)


@pytest.mark.parametrize("reason", ["missing", "unreadable"])
def test_unavailable_corpus(archive, monkeypatch, reason):
    if reason == "missing":
        monkeypatch.setattr(ab, "CASES", archive.parent / "missing.jsonl")
    else:
        original = Path.open

        def denied(path, *args, **kwargs):
            if path == ab.CASES:
                raise PermissionError(CANARY)
            return original(path, *args, **kwargs)

        monkeypatch.setattr(Path, "open", denied)
    assert "корпус не проверен" in generate(archive)


def test_read_each_source_once(archive, monkeypatch):
    bounded = ab._bounded
    reads = []

    def observe(path, limit):
        reads.append(path)
        return bounded(path, limit)

    monkeypatch.setattr(ab, "_bounded", observe)
    assert "корпус проверен" in generate(archive)
    assert reads == [ab.CASES, archive / "manifest.json", archive / "attempts.csv"]


def test_manifest_error_never_retries_without_corpus(archive, monkeypatch):
    bounded = ab._bounded
    reads = []

    def intermittent(path, limit):
        reads.append(path)
        if path == ab.CASES:
            if reads.count(path) > 1:
                raise PermissionError(CANARY)
            return b" " + bounded(path, limit)
        if path.name == "manifest.json" and reads.count(path) == 1:
            raise PermissionError(CANARY)
        return bounded(path, limit)

    monkeypatch.setattr(ab, "_bounded", intermittent)
    assert dashboard.main(["--batch-id", archive.name]) == 4
    assert reads == [ab.CASES, archive / "manifest.json"]
    assert not (archive / "dashboard.html").exists()


@pytest.mark.parametrize("damage", ["symlink", "utf8", "size"])
def test_invalid_corpus(archive, monkeypatch, damage):
    path = archive.parent / "cases.jsonl"
    if damage == "symlink":
        _symlink(path, ab.CASES)
    else:
        raw = b"\xff" if damage == "utf8" else b" " * (256 * 1024 + 1)
        path.write_bytes(raw)
        manifest = archive / "manifest.json"
        m = json.loads(manifest.read_bytes())
        m["sha256"]["cases"] = hashlib.sha256(raw).hexdigest()
        manifest.write_bytes(json.dumps(m).encode())
    monkeypatch.setattr(ab, "CASES", path)
    assert_rejected(archive, 4)


def assert_rejected(folder, code, args=None):
    target = folder / "dashboard.html"
    if args is None:
        args = ["--batch-id", folder.name]
    assert not target.exists()
    assert dashboard.main(args) == code
    assert not target.exists()
    target.write_bytes(b"old")
    assert dashboard.main(args) == code
    assert target.read_bytes() == b"old"
    target.unlink()


def test_invalid_arguments_and_environment(archive, monkeypatch, capsys):
    flag = "--batch-id"
    for raw in ([], [flag, CANARY], [flag, "../" + archive.name], [flag, "A" + archive.name[1:]],
                [flag, str(uuid.UUID(archive.name, version=1))], ["--batch", archive.name],
                [flag, archive.name, flag + "=" + archive.name]):
        assert_rejected(archive, 2, raw)
    for value in ("", CANARY):
        monkeypatch.setenv("LLM_API_KEY", value)
        assert_rejected(archive, 2)
    monkeypatch.delenv("LLM_API_KEY")
    monkeypatch.delenv("AGENT_STATE_DIR")
    assert_rejected(archive, 2)
    monkeypatch.setenv("AGENT_STATE_DIR", str(archive.parent / "absent"))
    assert_rejected(archive, 2)
    monkeypatch.setenv("AGENT_STATE_DIR", str(ab.ROOT))
    assert_rejected(archive, 2)
    err = capsys.readouterr().err
    assert "[ERROR]" in err and CANARY not in err and str(archive) not in err


def test_help_only_as_single_argument(archive, capsys):
    for arg in ("-h", "--help"):
        with pytest.raises(SystemExit) as result:
            dashboard.main([arg])
        assert result.value.code == 0
        assert "--batch-id" in capsys.readouterr().out
    for args in (["-hh"], ["--oops", "-h"], ["-h", "--help"], ["--batch-id", archive.name, "--help"]):
        assert_rejected(archive, 2, args)
    assert not capsys.readouterr().out


def test_token_checks_raw_fields_and_long_page_matches(archive, monkeypatch):
    monkeypatch.setenv("GATEWAY_IPC_TOKEN", "a")
    assert "<table>" in generate(archive)
    (archive / "dashboard.html").unlink()
    monkeypatch.setenv("GATEWAY_IPC_TOKEN", "experiment_mock")
    monkeypatch.setattr(dashboard, "render_dashboard", lambda *args: pytest.fail("raw field"))
    assert_rejected(archive, 4)
    monkeypatch.setenv("GATEWAY_IPC_TOKEN", TOKEN)
    monkeypatch.setattr(dashboard, "render_dashboard", lambda *args: "<p>" + TOKEN + "</p>")
    assert_rejected(archive, 4)


@pytest.mark.parametrize("model", [TOKEN, "https://invalid.example", "javascript:alert", "C:/local",
                                   "a/../../private/draft.txt", "C:local", "x/notes.md", "draft.txt",
                                   ".env", "x//y", "x/y/z", "name:one:two", "x/.env", "x\\y"])
def test_unsafe_live_identifier_is_not_published(live, model):
    series = live.run(8, mode="live")
    series.manifest["model"] = model
    (live.folder / "manifest.json").write_bytes(json.dumps(series.manifest).encode())
    assert_rejected(live.folder, 4)


@pytest.mark.parametrize("model", ["sample-4.1-mini", "provider/sample-4.1-mini",
                                   "vendor/sample-2.5-72b-instruct:free"])
def test_public_identifier(live, model):
    series = live.run(8, mode="live")
    series.manifest["model"] = model
    (live.folder / "manifest.json").write_bytes(json.dumps(series.manifest).encode())
    assert f"<dd>{model}</dd>" in generate(live.folder)


@pytest.mark.parametrize("damage", ["manifest", "batch_id", "mode", "hash", "corpus",
                                    "duplicate", "omission", "case", "duplicate_key", "replaced_case", "variant"])
def test_archive_rejection_is_atomic(archive, monkeypatch, damage):
    manifest = archive / "manifest.json"
    csv_path = archive / "attempts.csv"
    m = json.loads(manifest.read_bytes())
    if damage == "manifest":
        manifest.write_bytes(b"{")
    elif damage == "batch_id":
        m["batch_id"] = str(uuid.uuid4())
    elif damage == "hash":
        # Новый корректный run_id сохраняет структуру и все результаты.
        original = _csv(archive)[0]["run_id"].encode()
        csv_path.write_bytes(csv_path.read_bytes().replace(original, str(uuid.uuid4()).encode()))
    elif damage == "corpus":
        other = archive.parent / "cases.jsonl"
        other.write_bytes(b" " + ab.CASES.read_bytes())
        assert ab.read_cases(other.read_bytes()) == ab.read_cases(ab.CASES.read_bytes())
        monkeypatch.setattr(ab, "CASES", other)
    else:
        rows = _csv(archive)
        if damage == "mode":
            rows[0]["mode"] = "experiment_live"
        elif damage == "duplicate":
            rows[1] = rows[0].copy()
        elif damage == "omission":
            del rows[1]
        elif damage == "case":
            rows = [r for r in rows if r["case_id"] != m["case_ids"][0]]
        elif damage == "duplicate_key":
            rows[1] = dict(rows[0], run_id=str(uuid.uuid4()), order_no=rows[1]["order_no"])
        elif damage == "replaced_case":
            first = m["case_ids"][0]
            for i, row in enumerate(rows):
                if row["case_id"] == first:
                    other = next(r for r in rows if r["case_id"] != first and r["variant"] == row["variant"])
                    rows[i] = dict(other, run_id=str(uuid.uuid4()), order_no=row["order_no"])
            assert all(row["case_id"] != first for row in rows)
        elif damage == "variant":
            rows[0]["variant"] = "c"
        if damage in ("duplicate_key", "replaced_case", "variant"):
            assert len(rows) == m["started_count"] == len({row["run_id"] for row in rows})
        stream = io.StringIO()
        writer = csv.DictWriter(stream, fieldnames=ab.COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        data = stream.getvalue().encode()
        csv_path.write_bytes(data)
        m["sha256"]["attempts"] = hashlib.sha256(data).hexdigest()
    if damage != "manifest":
        manifest.write_bytes(json.dumps(m).encode())
    assert_rejected(archive, 4)


@pytest.mark.parametrize("damage", ["absent", "version", "table", "column", "corrupt", "wal"])
def test_database_rejection_is_atomic(archive, damage):
    db_path = archive.parent / "metrics.sqlite3"
    if damage == "absent":
        db_path.unlink()
    elif damage == "corrupt":
        db_path.write_bytes(b"invalid")
    else:
        with closing(sqlite3.connect(db_path)) as db:
            db.execute({"version": "PRAGMA user_version=2", "table": "DROP TABLE blocks",
                        "column": "ALTER TABLE steps ADD COLUMN extra TEXT",
                        "wal": "PRAGMA journal_mode=WAL"}[damage]).fetchall()
    before = snapshot(archive.parent)
    assert_rejected(archive, 4)
    assert snapshot(archive.parent) == before


@pytest.mark.parametrize("suffix", ["-wal", "-shm"])
def test_rollback_database_with_foreign_journal(archive, monkeypatch, suffix):
    path = archive.parent / "metrics.sqlite3"
    assert path.read_bytes()[18:20] == b"\x01\x01"
    path.with_name(path.name + suffix).write_bytes(b"foreign journal")
    before = snapshot(archive.parent)
    monkeypatch.setattr(sqlite3, "connect", lambda *args, **kwargs: pytest.fail("unexpected connect"))
    assert_rejected(archive, 4)
    assert snapshot(archive.parent) == before
    if suffix == "-wal":
        assert not path.with_name(path.name + "-shm").exists()


@pytest.mark.parametrize("phase,code", [("plan", "unknown_code"), ("plan", "ghp_" + "x" * 32),
                                        ("input", "plan_policy")])
def test_unrecognized_policy_is_private(archive, phase, code, capsys):
    with closing(sqlite3.connect(archive.parent / "metrics.sqlite3")) as db:
        db.execute("""INSERT INTO blocks(run_id, phase, policy_code, at_utc)
                      SELECT run_id, ?, ?, started_utc FROM runs LIMIT 1""", (phase, code))
        db.commit()
    assert_rejected(archive, 4)
    assert code not in capsys.readouterr().err


@pytest.mark.parametrize("change", [
    "UPDATE runs SET status='bogus'", "UPDATE runs SET mode='other'",
    "UPDATE runs SET duration_ms='broken'", "UPDATE runs SET duration_ms=-1",
    "UPDATE runs SET duration_ms=2.5", "UPDATE steps SET op='other'",
    "UPDATE steps SET status='bogus'", "UPDATE calls SET kind='other'",
    "UPDATE llm_usage SET input_tokens='broken'", "UPDATE llm_usage SET output_tokens=1.5",
    "UPDATE llm_usage SET input_tokens=-1", "UPDATE llm_usage SET call_id=-call_id",
    "UPDATE steps SET run_id='missing' WHERE rowid=1", "UPDATE calls SET seq=999 WHERE call_id=1",
    "UPDATE calls SET kind='api_status', seq=1 WHERE call_id=1",
])
def test_invalid_database_rows(archive, change):
    with closing(sqlite3.connect(archive.parent / "metrics.sqlite3")) as db:
        db.execute("PRAGMA foreign_keys=OFF")
        db.execute("PRAGMA ignore_check_constraints=ON")
        assert db.execute(change).rowcount > 0
        if "api_status" in change:
            assert db.execute("PRAGMA foreign_key_check").fetchall() == []
        db.commit()
    assert_rejected(archive, 4)


@pytest.mark.parametrize("table,damage", [
    (table, damage) for table in ("runs", "steps", "blocks", "calls", "llm_usage")
    for damage in ("duplicate", "orphan") if table != "runs" or damage == "duplicate"
])
def test_broken_keys_without_constraints(archive, table, damage):
    with closing(sqlite3.connect(archive.parent / "metrics.sqlite3")) as db:
        db.execute("PRAGMA foreign_keys=OFF")
        db.execute("""INSERT INTO blocks(run_id, phase, policy_code, at_utc)
                      SELECT run_id, 'plan', 'plan_policy', started_utc FROM runs LIMIT 1""")
        # Убираем также внешние ключи, чтобы отказ не зависел от foreign_key_check.
        for name in metrics._EXPECTED_COLUMNS:
            db.execute(f"CREATE TABLE copy AS SELECT * FROM {name}")
            db.execute(f"DROP TABLE {name}")
            db.execute(f"ALTER TABLE copy RENAME TO {name}")
        if damage == "duplicate":
            assert db.execute(f"INSERT INTO {table} SELECT * FROM {table} LIMIT 1").rowcount == 1
        elif table == "llm_usage":
            assert db.execute("UPDATE llm_usage SET call_id=-call_id").rowcount > 0
        else:
            assert db.execute(f"UPDATE {table} SET run_id='missing' WHERE rowid=1").rowcount == 1
        assert db.execute("PRAGMA foreign_key_check").fetchall() == []
        db.commit()
    assert_rejected(archive, 4)


def test_directory_as_output(archive):
    target = archive / "dashboard.html"
    target.mkdir()
    assert dashboard.main(["--batch-id", archive.name]) == 2
    assert target.is_dir() and not list(target.iterdir())


def test_write_failure_cleans_temp_and_preserves_output(archive, monkeypatch):
    create = dashboard.tempfile.NamedTemporaryFile

    def broken_file(**kwargs):
        temp = create(**kwargs)

        def partial_write(page):
            temp.file.write(page[:10])
            raise OSError(CANARY)

        temp.write = partial_write
        return temp

    monkeypatch.setattr(dashboard.tempfile, "NamedTemporaryFile", broken_file)
    before = set(archive.iterdir())
    assert_rejected(archive, 4)
    assert set(archive.iterdir()) == before


def test_keyboard_interrupt(archive, monkeypatch, capsys):
    def interrupt(*args):
        raise KeyboardInterrupt(CANARY)

    monkeypatch.setattr(dashboard, "read_metrics", interrupt)
    assert_rejected(archive, 130)
    assert capsys.readouterr().err == "[ERROR] Построение отчёта прервано.\n" * 2


def test_replace_failure_cleans_temp_and_preserves_output(archive, monkeypatch, capsys):
    def fail(source, target):
        assert Path(source).parent == archive and target == archive / "dashboard.html"
        raise PermissionError(CANARY)

    monkeypatch.setattr(dashboard.os, "replace", fail)
    before = snapshot(archive.parent)
    assert_rejected(archive, 4)
    assert snapshot(archive.parent) == before
    assert CANARY not in capsys.readouterr().err


def test_unexpected_error_and_broken_stderr(archive, monkeypatch):
    def fail(*args):
        raise RuntimeError(CANARY)

    def fail_write(text):
        raise OSError(CANARY)

    monkeypatch.setattr(dashboard, "render_dashboard", fail)
    monkeypatch.setattr(dashboard.sys, "stderr", io.StringIO())
    monkeypatch.setattr(dashboard.sys.stderr, "write", fail_write)
    assert_rejected(archive, 5)


def _symlink(link, target):
    try:
        link.symlink_to(target, target_is_directory=target.is_dir())
    except OSError as error:
        if os.name == "nt" and error.winerror == 1314:
            pytest.skip("Windows не разрешает создание симлинка (WinError 1314)")
        raise


def test_linked_series_directory(archive):
    original = archive.rename(archive.parent / "original")
    _symlink(archive, original)
    assert_rejected(archive, 2)


@pytest.mark.parametrize("suffix", ["", os.sep])
def test_linked_state_directory(archive, monkeypatch, suffix):
    link = archive.parent / "state-link"
    _symlink(link, archive.parent)
    monkeypatch.setenv("AGENT_STATE_DIR", str(link) + suffix)
    assert_rejected(archive, 2)


@pytest.mark.parametrize("kind", ["hard", "symbolic"])
@pytest.mark.parametrize("name", ["dashboard.html", "metrics.sqlite3", "metrics.sqlite3-journal",
                                  "metrics.sqlite3-wal", "metrics.sqlite3-shm"])
def test_linked_output_database_or_journal(archive, kind, name):
    link = (archive if name == "dashboard.html" else archive.parent) / name
    original = archive.parent / "original"
    if link.exists():
        link.rename(original)
    else:
        original.write_bytes(b"protected")
    before = original.read_bytes()
    if kind == "hard":
        link.hardlink_to(original)
    else:
        _symlink(link, original)
    if name == "dashboard.html":
        assert dashboard.main(["--batch-id", archive.name]) == 2
    else:
        assert_rejected(archive, 2)
    assert original.read_bytes() == before and link.samefile(original)

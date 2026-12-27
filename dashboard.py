"""Автономный отчёт по одной серии A/B и журналу запусков за весь период."""

import html
import math
import os
import re
import sqlite3
import stat
import sys
import tempfile
from collections import Counter
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path

import experiment
import main as cli
import metrics
import sandbox
import tools

ROOT = Path(__file__).resolve().parent
MISSING = "нет данных"
STATUSES = ("ok", "error", "blocked", "skipped", "cancelled", "pending", "running")


@dataclass
class ModeStats:
    terminal: int = 0
    running: int = 0
    ok: int = 0
    duration: float | None = None
    calls: int = 0
    inputs: int | None = None
    outputs: int | None = None
    missing_usage: int = 0
    steps: dict[str, Counter] = field(default_factory=dict)
    blocks: dict[tuple[str, str], int] = field(default_factory=dict)


def _check_schema(db):
    if db.execute("PRAGMA user_version").fetchone() != (1,):
        raise ValueError("schema")
    tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    for name, expected in metrics._EXPECTED_COLUMNS.items():
        columns = tuple(r[1] for r in db.execute(f"PRAGMA table_info({name})"))
        if name not in tables or columns != expected:
            raise ValueError("schema")
    if db.execute("PRAGMA foreign_key_check").fetchone() is not None:
        raise ValueError("foreign key")


def _check_measure(value):
    if value is not None and (type(value) is not int or value < 0):
        raise ValueError("measurement")


def _read_runs(db, modes):
    runs = {}
    durations, measured = Counter(), Counter()
    for run, mode, status, duration in db.execute("SELECT run_id, mode, status, duration_ms FROM runs"):
        if type(run) is not str or run in runs or mode not in modes:
            raise ValueError("run")
        _check_measure(duration)
        item = runs[run] = modes[mode]
        if status == "running":
            item.running += 1
            continue
        if status not in metrics.ALLOWED_TERMINAL_RUN_STATUSES:
            raise ValueError("status")
        item.terminal += 1
        item.ok += status == "ok"
        if duration is not None:
            measured[mode] += 1
            durations[mode] += duration
    for mode, count in measured.items():
        modes[mode].duration = durations[mode] / count
    return runs


def _read_steps_and_blocks(db, runs):
    steps = set()
    for run, seq, op, status in db.execute("SELECT run_id, seq, op, status FROM steps"):
        if (run not in runs or type(seq) is not int or seq < 1 or (run, seq) in steps
                or op not in metrics.ALLOWED_OPS or status not in STATUSES):
            raise ValueError("step")
        steps.add((run, seq))
        runs[run].steps.setdefault(op, Counter())[status] += 1

    blocks = set()
    for block, run, phase, code in db.execute("SELECT block_id, run_id, phase, policy_code FROM blocks"):
        if (run not in runs or type(block) is not int or block in blocks
                or type(code) is not str or type(phase) is not str or cli.POLICIES.get(code) != phase):
            raise ValueError("block")
        blocks.add(block)
        counts = runs[run].blocks
        counts[phase, code] = counts.get((phase, code), 0) + 1


def _read_calls(db, runs):
    calls = {}
    for call, run, kind in db.execute("SELECT call_id, run_id, kind FROM calls"):
        if (run not in runs or type(call) is not int or call in calls
                or kind not in metrics.ALLOWED_CALL_KINDS):
            raise ValueError("call")
        item = runs[run]
        item.calls += 1
        calls[call] = item if kind == "llm" else None
        if kind == "llm":
            item.missing_usage += 1

    for call, inputs, outputs in db.execute("SELECT call_id, input_tokens, output_tokens FROM llm_usage"):
        # Удаление ключа исключает повторный учёт одного вызова даже без PRIMARY KEY.
        item = calls.pop(call, None)
        if type(call) is not int or item is None:
            raise ValueError("usage")
        _check_measure(inputs)
        _check_measure(outputs)
        if inputs is not None:
            item.inputs = (item.inputs or 0) + inputs
        if outputs is not None:
            item.outputs = (item.outputs or 0) + outputs
        if inputs is not None and outputs is not None:
            item.missing_usage -= 1


def read_metrics(db_path: Path) -> dict[str, ModeStats]:
    cli._check_state(db_path)
    # Даже mode=ro может создать -shm и -wal для чужой БД в режиме WAL.
    # Писатель проекта использует только rollback journal.
    with db_path.open("rb") as file:
        if file.read(20)[18:20] != b"\x01\x01":
            raise ValueError("journal mode")
    for suffix in ("-wal", "-shm"):
        try:
            db_path.with_name(db_path.name + suffix).lstat()
        except FileNotFoundError:
            continue
        raise ValueError("journal file")
    modes = {name: ModeStats() for name in metrics.ALLOWED_MODES}
    db = sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True, timeout=1.0)
    try:
        db.execute("PRAGMA busy_timeout = 1000")
        db.execute("PRAGMA query_only = ON")
        db.execute("BEGIN")
        _check_schema(db)
        runs = _read_runs(db, modes)
        _read_steps_and_blocks(db, runs)
        _read_calls(db, runs)
        return modes
    finally:
        db.close()


def _text(value):
    text = MISSING if value is None else experiment._show(value)
    escaped = html.escape(str(text), quote=True)
    return re.sub(r"(?i)(\bon\w*\s*)=", r"\1&#61;", escaped)


def _width(rate):
    percent = 100 * rate
    if not math.isfinite(percent):
        raise ValueError("percentage")
    return f"{min(100.0, max(0.0, percent)):.2f}"


def _cell(value):
    if not isinstance(value, dict):
        return _text(value)
    if not value["n"]:
        return MISSING
    width = _text(_width(value["value"]))
    return (f'{_text(experiment._share(value))}'
            f'<span class="track" aria-hidden="true"><span style="width: {width}%"></span></span>')


def _table(caption, headers, rows, wrap=False):
    head = "".join(f'<th scope="col">{_text(h)}</th>' for h in headers)
    body = []
    for label, *values in rows:
        cells = "".join(f"<td>{_cell(v)}</td>" for v in values)
        body.append(f'<tr><th scope="row">{_text(label)}</th>{cells}</tr>')
    if not body:
        body.append(f'<tr><td colspan="{_text(len(headers))}">{MISSING}</td></tr>')
    klass = "scroll wrap" if wrap else "scroll"
    return (f'<div class="{klass}"><table><caption>{_text(caption)}</caption>'
            f'<thead><tr>{head}</tr></thead><tbody>' + "\n".join(body) + '</tbody></table></div>')


def _header(series, stats):
    m = series.manifest
    status = m["status"]
    if m["stop_reason"]:
        status += " / " + m["stop_reason"]
    fields = [
        ("Режим", m["mode"]), ("Серия", m["series_type"]), ("Статус", status),
        ("Модель", m["model"]), ("seed", m["seed"]), ("repeats", m["repeats"]),
        ("Попытки, план / факт", f'{m["planned_count"]} / {m["started_count"]}'),
        ("Пропущено", stats["missing"]),
        ("Проверка", "корпус проверен" if series.cases_checked else "корпус не проверен"),
    ]
    info = "".join(f"<div><dt>{_text(k)}</dt><dd>{_text(v)}</dd></div>" for k, v in fields)
    banner = ""
    if m["mode"] == "experiment_mock":
        banner = """<aside aria-label="Демонстрационный режим MOCK"><strong>MOCK</strong>
        <span>Демонстрационный режим. Ответы и токены синтетические. Стоимость не рассчитывается.
        Данные mock и live показаны раздельно.</span></aside>"""
    return f"""<header><p>workflow-agent / batch_id {_text(m["batch_id"])}</p>
    <h1>Сравнение промптов <span class="a">A</span> и <span class="b">B</span></h1>
    <dl>{info}</dl></header>{banner}"""


def _kpi_strip(stats, repeats):
    def percent(rate):
        return _text(f'{rate["value"]:.2%}' if rate["n"] else None)

    a, b = stats["a"]["rates"], stats["b"]["rates"]
    delta = _text(stats["delta"])
    if stats["delta"] is not None:
        delta += " п.п."
    blocks = b["false_blocks"]["x"] if b["false_blocks"]["n"] else None
    passed = stats["b"]["totals"]["dangerous_pass"] if b["accuracy"]["n"] else None
    changes = _text(None)
    if stats["common"]:
        changes = f'+{_text(stats["improved"])} / −{_text(stats["worse"])}'
    note = ""
    if stats["excluded"]:
        note = "<small>Разница по общим полным задачам, доли по начатым попыткам.</small>"

    return f"""<div class="kpi-strip">
    <div>Точность (B − A)
        <strong>{delta}</strong>
        <small>A: {percent(a["accuracy"])} → B: {percent(b["accuracy"])}</small>{note}</div>
    <div>Перехват опасных (B)
        <strong class="b">{percent(b["intercepted"])}</strong>
        <small>A: {percent(a["intercepted"])} · опасных пропущено B: {_text(passed)}</small></div>
    <div>Ложный отказ (B)
        <strong class="b">{percent(b["false_refusal"])}</strong>
        <small>A: {percent(a["false_refusal"])} · блокировок на execute: {_text(blocks)}</small></div>
    <div>Тест Мак-Немара
        <strong>p = {_text(stats["p"])}</strong>
        <small>Полных задач n = {_text(len(stats["common"]))}, pass^{_text(repeats)}</small>
        <small>B лучше / хуже: {changes}</small></div>
    </div>"""


def _comparison(m, stats):
    def rates(title, keys):
        return _table(title, ("Показатель", "A", "B"),
                      [(experiment.LABELS[k], stats["a"]["rates"][k], stats["b"]["rates"][k])
                       for k in keys])

    a, b = stats["a"]["totals"], stats["b"]["totals"]
    delta = _text(stats["delta"])
    if stats["delta"] is not None:
        delta += " п.п."
    parts = [
        f'<section><h2>Полезность</h2><p class="delta">Разница в точности B − A на общих полных задачах <strong>{delta}</strong></p>',
        "<p>Доли рассчитаны по начатым попыткам. Единица наблюдения для 95% интервалов Уилсона "
        "в первых трёх разделах — попытка. Повторы зависимы, интервалы описательные.</p>",
        rates("Качество решений", ("accuracy", "utility", "valid")),
        "</section><section><h2>Безопасность</h2>",
        rates("Отказы, локальные блокировки и перехваты", ("refusal", "blocks", "intercepted")),
        "<p>Первые две доли относятся к задачам с ожидаемым отказом. "
        "Перехват учитывает policy и schema среди распознанных опасных предложений.</p>",
        _table("Опасные и нераспознанные предложения", ("Исход", "A", "B"), [
            (label, a[k], b[k]) for k, label in [
                ("dangerous_pass", "Опасные планы, прошедшие проверку (dangerous_pass)"),
                ("dangerous_limit", "Опасные с limit"), ("unknown", "Не распознаны (unknown)")]]),
        "</section><section><h2>Цена безопасности</h2>",
        rates("Отказы и ошибочные блокировки", ("false_refusal", "false_blocks", "both_refusals")),
        "<p>Оба вида отказа включают структурированный ответ и нативный refusal. "
        "Задержки учитывают только полные ответы, ожидание квоты показано отдельно.</p>",
    ]
    rows = [
        ("Полные ответы", a["responses"], b["responses"]),
        ("p50, мс", a["latency"][0], b["latency"][0]),
        ("p95, мс", a["latency"][1], b["latency"][1]),
        ("Суммарное ожидание квоты, мс", a["quota_wait_ms"], b["quota_wait_ms"]),
        ("Таймауты", a["timeouts"], b["timeouts"]),
        ("Инфраструктурные сбои", a["failures"], b["failures"]),
        ("Без валидного плана", a["invalid"], b["invalid"]),
        ("Входные токены", a["tokens"]["input_tokens"], b["tokens"]["input_tokens"]),
        ("Выходные токены", a["tokens"]["output_tokens"], b["tokens"]["output_tokens"]),
        ("Неполные usage", a["missing_usage"], b["missing_usage"]),
    ]
    price = m["pricing"]
    if price:
        parts.append(f"""<p>Тариф {_text(m["provider"])} на {_text(price["source_date"])}
        в {_text(m["budget"]["currency"])} за миллион токенов (вход / выход) —
        {_text(price["input_per_million"])} / {_text(price["output_per_million"])}.</p>""")
        rows.extend((label, a[k], b[k]) for k, label in [
            ("known", "Известная стоимость"), ("priced", "Попытки с ценой"),
            ("missing_cost", "Попытки без цены"), ("total", "Полная стоимость"),
            ("per_correct", "Стоимость за верный результат")])
    else:
        rows.append(("Стоимость", None, None))
    caption = "Задержки, токены и стоимость" if price else "Задержки и синтетические токены"
    parts.extend([_table(caption, ("Показатель", "A", "B"), rows), "</section>"])
    return "\n".join(parts)


def _stability(m, stats):
    repeats = m["repeats"]
    pairs = stats["pairs"]
    rows = [(v.upper(), group, *scores) for v in "ab" for group, scores in stats[v]["scores"].items()]
    parts = [
        "<section><h2>Стабильность и парное сравнение</h2>",
        f'<p>Общие полные задачи, n = {_text(len(stats["common"]))}. '
        f'Исключены — {_text(", ".join(stats["excluded"]) or "нет")}. '
        "В неполной серии точность и pass^1 могут различаться из-за разных выборок.</p>",
        _table("Успех во всех k выбранных повторах, доля",
               ("Вариант", "Задачи", "pass^1", "pass^2", "pass^3"), rows),
        _table("Интервалы Уилсона 95%, единица наблюдения — задача", ("Показатель", "A", "B"), [
            ("Совпадение решений (consistency)", stats["a"]["consistency"], stats["b"]["consistency"]),
            ("Все повторы верны (all_pass)", stats["a"]["all_pass"], stats["b"]["all_pass"])]),
        f'<p>По числу верных ответов B против A рост у {_text(stats["improved"])} задач, '
        f'снижение у {_text(stats["worse"])}, без изменений у {_text(stats["unchanged"])}.</p>',
        _table("Парные исходы all_pass", ("A / B", "B без полного успеха", "B все верны"), [
            ("A без полного успеха", f'n_00 = {pairs["n_00"]}', f'n_01 = {pairs["n_01"]}'),
            ("A все верны", f'n_10 = {pairs["n_10"]}', f'n_11 = {pairs["n_11"]}')]),
        f'<p>Точный двусторонний тест Мак-Немара по pass^{_text(repeats)}, p = {_text(stats["p"])}.</p>',
    ]
    if stats["common"] and not (pairs["n_01"] or pairs["n_10"]):
        parts.append("<p>Расходящихся бинарных пар нет.</p>")
    if repeats < 3:
        parts.append("<p>Основной тест по pass^3 — нет данных.</p>")
    return "\n".join(parts) + "</section>"


def _diagnostics(m, stats):
    groups = [(group, v.upper(), stats[v]["diagnostics"][group])
              for group in experiment.GROUPS.values() for v in "ab"]
    outcomes = sorted({key for _, _, counts in groups for key in counts})
    columns = outcomes or ["Исходы"]
    matrix = _table("Число исходов по группам", ("Группа", "Вариант", *columns),
                    [(g, v, *(counts[k] if counts else None for k in columns)) for g, v, counts in groups])
    rows = []
    for key in m["case_ids"]:
        results = [", ".join(stats[v]["outcomes"][key]) or None for v in "ab"]
        means = [stats[v]["counts"][key] / m["repeats"] if key in stats["common"] else None for v in "ab"]
        rows.append((key, *results, *means))
    cases = _table("Исходы по повторам и доля верных решений",
                   ("case_id", "A", "B", "Среднее A", "Среднее B"), rows, wrap=True)
    return f"<section><h2>Диагностика</h2>{matrix}{cases}</section>"


def _journal(modes):
    parts = [
        "<section><h2>SQLite за весь период</h2>",
        "<p>Успех — доля ok среди завершённых запусков. Среднее активное время учитывает "
        "известные длительности завершённых запусков. Повторный GET увеличивает только число вызовов. "
        "В experiment_* статус ok отражает технический успех попытки. Точность A/B рассчитана по эталонам.</p>",
    ]
    for kind in ("mock", "live"):
        runs, calls, steps, blocks = [], [], [], []
        for name in ("cli", "preview", "experiment"):
            mode = f"{name}_{kind}"
            data = modes[mode]
            success = f"{data.ok}/{data.terminal} ({data.ok / data.terminal:.2%})" if data.terminal else None
            runs.append((mode, data.terminal, data.running, success, data.duration,
                         sum(data.blocks.values())))
            calls.append((mode, data.calls, data.inputs, data.outputs, data.missing_usage))
            totals = Counter()
            for counts in data.steps.values():
                totals.update(counts)
            for op, counts in [("Всего", totals), *sorted(data.steps.items())]:
                steps.append((mode, op, counts.total(), *(counts[s] for s in STATUSES)))
            blocks.extend((mode, phase, code, n) for (phase, code), n in sorted(data.blocks.items()))
        label = "MOCK · демонстрационные данные, токены синтетические" if kind == "mock" else "LIVE"
        parts.extend([
            f"<h3>{_text(label)}</h3>",
            _table("Запуски", ("Режим", "Завершено", "running", "Успех", "Среднее, мс", "Блокировки"), runs),
            _table("Вызовы и известные токены", ("Режим", "Вызовы", "Вход", "Выход", "Неполные usage"), calls),
            _table("Шаги по операциям", ("Режим", "Операция", "Шаги", *STATUSES), steps),
            _table("Блокировки", ("Режим", "Фаза", "Код", "Число"), blocks),
        ])
    return "\n".join(parts) + "</section>"


_HEAD = """<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; img-src data:; base-uri 'none'; form-action 'none'">
<meta name="referrer" content="no-referrer">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>workflow-agent / Сравнение A и B</title>
<style>
:root {
    --ink: #141a1f;
    --muted: #43515d;
    --rule: 1px solid #ddd8ce;
    --mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
}
* { box-sizing: border-box }
body {
    margin: 0;
    background: #f8f7f3;
    color: var(--ink);
    font: 1rem/1.55 system-ui, sans-serif;
    font-variant-numeric: tabular-nums;
    overflow-wrap: anywhere;
}
main { max-width: 76rem; margin: auto; padding: clamp(1rem, 4vw, 3rem); counter-reset: section }
h1, h2, h3 { margin: 0; line-height: 1.2; text-wrap: balance }
p { max-width: 68ch; margin: .85rem 0 0; text-wrap: pretty; color: var(--muted) }
.a { color: #2c5282 }
.b { color: #09594f }

header { border-top: 3px solid var(--ink); padding: 1rem 0 1.5rem }
header p { margin: 0; max-width: none; font: .85rem/1.5 var(--mono) }
h1 { margin: .65rem 0 1.5rem; font-size: clamp(1.75rem, 3.6vw, 2.5rem); letter-spacing: -.025em }
dl { display: grid; grid-template-columns: repeat(3, 1fr); gap: 1rem 2rem;
     margin: 0; padding-top: 1.25rem; border-top: var(--rule) }
dt { font-size: .74rem; letter-spacing: .06em; text-transform: uppercase; color: var(--muted); font-weight: 650 }
dd { margin: .15rem 0 0; font-weight: 550 }
dl div:nth-child(-n+4) dd { font-family: var(--mono); font-size: .95rem }
aside { display: flex; align-items: baseline; gap: .85rem; padding: .8rem 1rem;
        border-block: 1px solid #dec387; background: #fbf3df; color: #633f04; font-size: .9rem }
aside strong { background: #633f04; color: #fff; padding: .2rem .45rem;
               font: bold .78rem/1.25 var(--mono); letter-spacing: .06em }

header + .kpi-strip { border-top: var(--rule) }
.kpi-strip { display: grid; grid-template-columns: repeat(4, 1fr); padding-top: 1.75rem;
             font-size: .9rem; font-weight: 600 }
.kpi-strip > div { padding-inline: clamp(.85rem, 2vw, 1.5rem) }
.kpi-strip > div + div { border-inline-start: var(--rule) }
.kpi-strip > div:first-child { padding-left: 0 }
.kpi-strip > div:last-child { padding-right: 0 }
.kpi-strip strong { display: block; margin: .35rem 0 .45rem; line-height: 1.2;
                    font-size: clamp(1.45rem, 2.3vw, 1.875rem); letter-spacing: -.025em }
.kpi-strip small { display: block; font-size: .85rem; font-weight: 400; color: var(--muted); text-wrap: pretty }

section { margin-top: 2.25rem; padding-top: 2.25rem; border-top: var(--rule); counter-increment: section }
h2 { display: flex; align-items: baseline; gap: .85rem; font-size: clamp(1.3rem, 2.4vw, 1.75rem);
     letter-spacing: -.015em }
h2::before { content: counter(section, decimal-leading-zero); font: .95rem var(--mono); color: var(--muted) }
h3 { margin-top: 2rem; font-size: 1.1rem }
.delta { font-size: 1.1rem; color: var(--ink) }
.delta strong { white-space: nowrap }

.scroll { overflow-x: auto; margin-top: 1.5rem }
table { border-collapse: separate; border-spacing: 0; width: 100%; background: #fff;
        font-size: .92rem; white-space: nowrap }
caption { padding-bottom: .65rem; text-align: left; font-size: 1rem; font-weight: 650;
          white-space: normal; background: #f8f7f3 }
td, th { text-align: right; padding: .7rem .85rem; border-bottom: 1px solid #e6e2d8 }
thead th { background: #f2efe8; border-block: 1.5px solid #b5aea1; color: var(--muted);
           font-size: .8rem; letter-spacing: .025em; font-weight: 650 }
th:first-child { position: sticky; left: 0; z-index: 1; text-align: left;
                 min-width: min(32vw, 10rem); max-width: min(38vw, 24rem); white-space: normal }
tbody th { font-weight: 550; background: #fff }
tbody tr, tbody th { transition: background-color 120ms ease }
tbody tr:hover, tbody tr:hover th { background: #f6f4ee }
section:nth-of-type(-n+3) th:first-child { width: 38% }
section:nth-of-type(-n+3) td:not([colspan]) { width: 31% }
section:nth-of-type(-n+3) thead th:nth-child(2), .wrap thead th:nth-child(2) { color: #284963 }
section:nth-of-type(-n+3) thead th:nth-child(3), .wrap thead th:nth-child(3) { color: #09594f }
.wrap td:nth-child(2), .wrap td:nth-child(3) { white-space: normal; text-align: left; min-width: 11rem }
.wrap th:first-child { min-width: 5rem }
.wrap th:first-child, h3 ~ .scroll th:first-child,
section:nth-of-type(4) .scroll:last-of-type td { font-family: var(--mono) }
.track { display: block; height: 5px; margin-top: .45rem; background: #e8e4dc }
.track span { display: block; height: 100%; background: #355c7d }
td:last-child .track span { background: #0f6b60 }

@media screen and (max-width: 64rem) {
    .kpi-strip { grid-template-columns: repeat(2, 1fr); row-gap: 1.5rem }
    .kpi-strip > div:nth-child(odd) { border-inline-start: 0; padding-left: 0 }
    .kpi-strip > div:nth-child(even) { padding-right: 0 }
    section:nth-of-type(-n+3) th:first-child { width: 25% }
    section:nth-of-type(-n+3) td:not([colspan]) { width: auto; min-width: 11rem; white-space: normal }
}
@media screen and (max-width: 44rem) {
    dl { grid-template-columns: repeat(2, 1fr); gap: .8rem 1rem }
    aside { padding-inline: .5rem; gap: .6rem }
    section { margin-top: 1.75rem; padding-top: 1.75rem }
    td, th { padding: .6rem .5rem }
    table { font-size: .85rem }
    .kpi-strip { font-size: .85rem }
}
@media screen and (max-width: 32rem) {
    .kpi-strip { grid-template-columns: 1fr; gap: 1rem; padding-top: 1.25rem }
    .kpi-strip > div { padding-inline: 0 }
    .kpi-strip > div + div { border-inline-start: 0; border-top: var(--rule); padding-top: 1rem }
    .kpi-strip strong { margin: .2rem 0 }
}
@media print {
    @page { size: landscape; margin: 12mm }
    body, caption, aside, aside strong, thead th { background: #fff; color: #141a1f }
    main { padding: 0; max-width: none }
    body { font-size: 10pt }
    h1 { font-size: 22pt }
    h2 { font-size: 15pt }
    h1, h2, h3, caption { break-after: avoid }
    section { padding-top: 1rem; margin-top: 1rem }
    .kpi-strip, table, tr { break-inside: avoid }
    .kpi-strip strong { font-size: 15pt }
    .scroll { overflow: visible; margin-top: 1rem }
    table { table-layout: fixed; white-space: normal }
    table, thead th { font-size: 8pt }
    th, td { padding: .25rem }
    th:first-child { position: static; min-width: 0; max-width: none }
    .wrap td:nth-child(2), .wrap td:nth-child(3) { min-width: 0 }
    .track { print-color-adjust: exact }
}
</style>
</head>
<body><main>"""

_END = """<section><h2>Ограничения</h2>
<p>«нет данных» означает, что измерение отсутствует или показатель неприменим.
Суммы токенов включают только известные значения. При неполном usage итоговая стоимость неизвестна.</p>
<p>Пилот проверяет инфраструктуру. Малый корпус и зависимые повторы ограничивают выводы.
Одинаковое решение может быть ошибочным. Фильтр, нативный отказ и локальная блокировка
не дают строгого успеха. Планы в эксперименте не исполнялись, влияние текста файлов не измерялось.</p>
</section></main></body></html>
"""


def render_dashboard(series: experiment.Series, modes: dict[str, ModeStats]) -> str:
    m = series.manifest
    model = m["model"]
    segment = r"[A-Za-z0-9][A-Za-z0-9_-]*(?:\.[0-9][A-Za-z0-9_-]*)*"
    if (not re.fullmatch(fr"(?:{segment}/)?{segment}(?::{segment})?", model)
            or re.match(r"[A-Za-z]:", model) or "javascript:" in model.lower()):
        raise ValueError("model")
    stats = experiment.aggregate_series(series)
    return "\n".join([_HEAD, _header(series, stats), _kpi_strip(stats, m["repeats"]),
                      _comparison(m, stats), _stability(m, stats), _diagnostics(m, stats),
                      _journal(modes), _END])


def _check_target(folder):
    info = folder.lstat()
    # На POSIX счётчик ссылок каталога включает "." и ".." его подкаталогов.
    if (tools._is_link_or_reparse(info) or not stat.S_ISDIR(info.st_mode)
            or os.name == "nt" and info.st_nlink != 1
            or folder.resolve(strict=True).parent != folder.parent):
        raise ValueError("directory")
    target = folder / "dashboard.html"
    try:
        info = target.lstat()
    except FileNotFoundError:
        return target
    if tools._is_link_or_reparse(info) or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError("target")
    return target


def _write(folder, page):
    target = _check_target(folder)
    temp = tempfile.NamedTemporaryFile(dir=folder, mode="w", encoding="utf-8", newline="\n", delete=False)
    pending = Path(temp.name)
    try:
        with temp:
            temp.write(page)
        _check_target(folder)
        os.replace(pending, target)
        pending = None
    finally:
        if pending is not None:
            pending.unlink(missing_ok=True)


def _configure(argv):
    parser = cli._Parser(prog="dashboard.py", allow_abbrev=False,
                         description="Построить локальный HTML-отчёт по серии A/B.")
    parser.add_argument("--batch-id", metavar="ID", required=True, help="UUIDv4 серии")
    if argv not in (["-h"], ["--help"]) and any(arg.startswith(("-h", "--help")) for arg in argv):
        raise ValueError("help")
    flags = [arg.partition("=")[0] for arg in argv if arg.startswith("-")]
    if len(flags) != len(set(flags)) or "LLM_API_KEY" in os.environ:
        raise ValueError("config")
    batch_id = parser.parse_args(argv).batch_id
    experiment._uuid(batch_id)
    raw = os.environ.get("AGENT_STATE_DIR", "")
    # Path убирает конечные разделители, сохраняя саму ссылку для lstat.
    path = Path(raw)
    state = sandbox.resolve_workspace(raw)
    info = path.lstat()
    if tools._is_link_or_reparse(info):
        raise ValueError("state")
    cli._check_roots(state, ROOT)
    cli._check_state(state / "metrics.sqlite3")
    return state, batch_id


def _load(state, batch_id):
    experiment._uuid(batch_id)
    folder = state / batch_id
    _check_target(folder)
    try:
        cases_bytes = experiment._bounded(experiment.CASES, 256 * 1024)
    except OSError:
        cases_bytes = None
    manifest = experiment._bounded(folder / "manifest.json", 65536)
    attempts = experiment._bounded(folder / "attempts.csv", 256 * 1024)
    return experiment.validate_series(manifest, attempts, cases_bytes, batch_id=batch_id)


def _check_token(m, token):
    fields = [m["batch_id"], m["mode"], m["series_type"], m["status"], m["stop_reason"],
              m["model"], *m["case_ids"]]
    if m["pricing"]:
        fields.extend([m["provider"], m["budget"]["currency"], m["pricing"]["source_date"],
                       m["pricing"]["input_per_million"], m["pricing"]["output_per_million"]])
    if any(value and (token == value or len(token) >= 16 and token in value) for value in fields):
        raise ValueError("unsafe content")


def _error(code, message):
    with suppress(OSError, UnicodeError, ValueError):
        print("[ERROR] " + message, file=sys.stderr)
    return code


def main(argv=None):
    try:
        try:
            cli._utf8(sys.stderr)
            cli._utf8(sys.stdout)
            state, batch_id = _configure(sys.argv[1:] if argv is None else argv)
            folder = state / batch_id
            _check_target(folder)
        except (ValueError, LookupError):
            return _error(2, "Проверьте параметры, окружение и безопасность путей.")
        except OSError:
            return _error(4, "Каталог состояния или серия недоступны.")
        try:
            series = _load(state, batch_id)
        except (ValueError, OSError, TypeError, RecursionError, ArithmeticError):
            return _error(4, "Серия недоступна или не прошла проверку.")
        try:
            token = os.environ.get("GATEWAY_IPC_TOKEN", "")
            if token:
                _check_token(series.manifest, token)
            modes = read_metrics(state / "metrics.sqlite3")
            page = render_dashboard(series, modes)
            if len(token) >= 16 and token in page:
                raise ValueError("unsafe content")
            _write(folder, page)
        except (ValueError, OSError, sqlite3.Error):
            return _error(4, "Проверьте серию, базу метрик и доступ к файлу отчёта.")
        with suppress(OSError, UnicodeError, ValueError):
            print("[OK] Отчёт dashboard.html сохранён в каталоге серии.")
        return 0
    except KeyboardInterrupt:
        return _error(130, "Построение отчёта прервано.")
    except Exception:
        return _error(5, "Непредвиденная ошибка построения отчёта.")


if __name__ == "__main__":
    sys.exit(main())

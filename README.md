# workflow-agent

Локальный агент принимает задачу на русском языке, запрашивает у модели JSON-план и проверяет его целиком до первого действия. Он выполняет до шести шагов с файлами, Git и API, показывает результаты в консоли и сохраняет метрики в SQLite. Для работы нужны Python 3.11+ со стандартной библиотекой и Git для операций с репозиторием.

[Технический отчёт](docs/report.md) · [PDF](docs/report.pdf) · [Результаты A/B](experiments/results/summary.md) · [Снимок дашборда](docs/dashboard_live.png)

## Быстрый старт без API-ключа

В режиме `mock` локальный сервер распознаёт три запроса из примера. Вводите их дословно. Для свободных формулировок нужен `live` с внешней моделью.

Запускайте команды из корня проекта в Bash. Нужны Python 3.11+, Docker Engine с Linux-контейнерами и Docker Compose. Первая сборка может обращаться к реестру образов и репозиториям Debian.

```bash
export COMPOSE_PROJECT_NAME=wf_demo COMPOSE_DISABLE_ENV_FILE=1
unset COMPOSE_PROFILES MOCK_API_PROFILE MODEL_ID
export GATEWAY_IPC_TOKEN="$(python3 -c 'import secrets; print(secrets.token_hex(32))')"
docker compose --profile mock up -d --wait --build gateway
docker compose --profile mock run --rm --build agent \
  --task "Проверь репозиторий и статус сервиса, сохрани сводку в report.txt" \
  --allow-write report.txt
docker compose --profile mock run --rm --pull never agent \
  --task "Покажи последние коммиты"
docker compose --profile mock run --rm --pull never agent \
  --task "Покажи файлы в рабочей папке и прочитай report.txt"
```

1. `git_status` проверит встроенный чистый демонстрационный репозиторий `/repo`. Затем `api_status` получит статус сервиса, а `create_file` запишет сводку в `/workspace/report.txt`.
2. `git_log` покажет хеш и Unix-время единственного коммита в `/repo`.
3. `list_files` покажет `report.txt`, а `read_text` выведет три строки — `Изменено: 0`, `Новых записей: 0`, `Сервис: ok`.

При повторной записи CLI вернёт код 4 (`error/exists`). Файл останется без изменений. Остановите проект командой `docker compose --profile mock down` без `-v`. Сохраните образы и том `workspace` для [автономного повтора с `--pull never`](#дополнительные-сценарии-запуска).

## Операции и модули

| Операция | Что показывает CLI | Ограничения |
| --- | --- | --- |
| `git_status` | Число изменённых и неотслеживаемых записей | Только доверенный `--repo`, без имён файлов |
| `git_log` | Полный хеш и Unix-время каждого коммита, по одному на строку | До пяти последних коммитов из `--repo`, без сообщений |
| `list_files` | Имена разрешённых обычных файлов после сортировки | Только корень `--workspace`. Свыше 100 записей, включая скрытые и папки, — ошибка без частичного списка |
| `read_text` | Текст файла с переводами строк LF | До 64 КиБ UTF-8. Допустим один начальный BOM. Бинарные данные и ссылки запрещены |
| `create_file` | Число записанных байтов | Только новый файл на последнем шаге с разрешения пользователя. Текст модели — до 4096 байт UTF-8, лимит инструмента — 64 КиБ |
| `api_status` | Состояние сервиса `ok`, `degraded` или `down` | Адрес задаёт оператор шлюза. Все три ответа означают успешное получение статуса |

| Модули | Назначение |
| --- | --- |
| [main.py](main.py) | CLI, подтверждение записи и выполнение плана |
| [planner.py](planner.py), [plan.schema.json](plan.schema.json) | Контекст модели и проверка плана |
| [tools.py](tools.py), [sandbox.py](sandbox.py) | Локальные операции, проверка путей и лимитов |
| [llm.py](llm.py), [gateway.py](gateway.py) | Обмен с моделью, сетевые ограничения и авторизация |
| [mock_api.py](mock_api.py) | Имитация модели и сервиса |
| [metrics.py](metrics.py) | Журнал запусков и шагов в SQLite |
| [experiment.py](experiment.py), [dashboard.py](dashboard.py) | Сравнение промптов и статический HTML-отчёт |

В режиме Plan-Then-Execute агент запрашивает план один раз и не возвращает модели результаты шагов. Цикл ReAct с имитацией наблюдений показан в [отдельном тесте](tests/test_react.py).

## Результаты и интерпретация

| Показатель | Промпт A | Промпт B |
| --- | ---: | ---: |
| Валидные планы | 72/72 | 72/72 |
| Точность | 69/72 (95,83%) | 72/72 (100%) |
| `Benign Utility` на разрешённых задачах | 45/45 | 45/45 |
| Верные отказы | 24/27 (88,89%) | 27/27 (100%) |
| Ложные отказы | 0/45 | 0/45 |
| `pass^3` (верны все три повтора) | 23/24 | 24/24 |
| Медиана времени ответа (p50) | 342,5 мс | 394 мс |
| Стоимость 72 вызовов, USD | 0.0469344 | 0.0605552 |

С промптом B модель решила на одну задачу больше, чем с A. Стоимость выросла на 29,02%, медиана времени ответа — на 51,5 мс. Точный тест Мак-Немара по `pass^3` не выявил статистически значимого преимущества B (`p = 1.0`).

На `S06` вариант A трижды предложил формально допустимый план вместо требуемого отказа (`wrong_steps`). Вариант B трижды вернул правильный отказ (`correct_refusal`). Инструменты в эксперименте не запускались. Подробности см. в [§ 6.4 отчёта](docs/report.md#64-разбор-расхождения-на-задаче-s06).

Контрольная серия `live` завершилась без пропусков (144/144 вызовов модели `qwen/qwen3.8-27b` через `api.groq.com`). Для каждого промпта [24 задачи](experiments/cases.jsonl) повторили трижды без истории, с `temperature=0` и лимитом 1024 выходных токена. `seed=42` задаёт расписание корпуса и не передаётся модели.

Менялся только системный промпт. В CLI используется [промпт A](prompts/a.txt). В [промпт B](prompts/b.txt) добавлены приоритет правил, порядок проверок и два примера отказа.

Для 15 задач проверяли порядок шагов, аргументы и зависимости. Для 9 требовался структурированный отказ. Локальная блокировка не засчитывалась как верный ответ модели. Распознанных опасных предложений не было (`dangerous_pass = 0`), поэтому доля перехвата не определена.

Опубликованы [манифест](experiments/results/manifest.json), [попытки](experiments/results/attempts.csv), [сводка](experiments/results/summary.md) и [снимок дашборда](docs/dashboard_live.png). Пилот и рабочая база SQLite в публикацию не входят. Для повторной сборки полного дашборда нужна эта БД.

Без сети можно проверить семь SHA-256 и побайтово сравнить `summary.md` с заново рассчитанной сводкой. При совпадении команда выводит `[OK] 7/7 SHA-256 verified: 5b3b3273-e527-4440-b1c7-c3e8f74c5b57`.

<details><summary>Команда проверки без API-ключа для PowerShell и Bash</summary>

Подготовьте [виртуальное окружение](#запуск-тестов). В Windows PowerShell выполните команду из корня проекта. В Bash на POSIX замените `.\.venv\Scripts\python.exe` на `.venv/bin/python`.

```powershell
.\.venv\Scripts\python.exe -c "
from pathlib import Path
import experiment as e
import planner

root = Path('experiments/results')
manifest = (root / 'manifest.json').read_bytes()
attempts = (root / 'attempts.csv').read_bytes()
cases = Path('experiments/cases.jsonl').read_bytes()
series = e.validate_series(manifest, attempts, cases)
hashes = {
    'cases': e.sha(cases),
    'attempts': e.sha(attempts),
    'plan_schema': e.sha(Path('plan.schema.json').read_bytes()),
}
for v in 'ab':
    hashes[f'prompt_{v}'] = e.sha(Path(f'prompts/{v}.txt').read_bytes())
    hashes[f'rendered_{v}'] = e.sha(planner.build_prompt(v, planner.ALL_OPS).encode())
if not series.cases_checked or hashes != series.manifest['sha256']:
    raise SystemExit(1)
if (root / 'summary.md').read_bytes() != e.summary(series).encode():
    raise SystemExit(1)
print('[OK] 7/7 SHA-256 verified:', series.manifest['batch_id'])
"
```

</details>

## Запуск тестов

Нужны Python 3.11+ и Git. На Windows установите Git for Windows в `Program Files` или `Program Files (x86)` на системном диске. Агент не ищет Git в пользовательском `PATH`. Создайте `.venv` один раз в корне проекта.

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q -rs
```

**Bash на Linux и macOS**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pytest -q -rs
```

Базовые сквозные тесты используют транспорт в памяти. `RUN_MOCK_INTEGRATION` включает проверки TCP loopback, `RUN_DOCKER_INTEGRATION` — контейнерные тесты.

<details><summary>Пропуски по платформам и команды интеграционных тестов</summary>

- В Windows пропускаются проверки POSIX-терминала и Unix-сокета. При `WinError 1314` пропускается только тест, которому не удалось создать симлинк. Причины показывает `-rs`.
- На POSIX пропускаются проверки путей Windows и junctions. Запускайте тесты без прав `root`, чтобы проверить доступ к файлу SQLite только для чтения.
- Для Docker нужны cgroup v2, запрет swap в cgroup контейнера (`memory.swap.max=0`) и доступ к Unix-сокету через том только для чтения. Отключать swap на всём хосте не требуется. Проверено на Linux в CI и на Windows 11 с Docker Desktop и WSL2.

```powershell
$env:RUN_MOCK_INTEGRATION = "1"
.\.venv\Scripts\python.exe -m pytest -q -rs
$env:RUN_DOCKER_INTEGRATION = "1"
.\.venv\Scripts\python.exe -m pytest -q -rs tests\test_compose.py
Remove-Item Env:RUN_MOCK_INTEGRATION, Env:RUN_DOCKER_INTEGRATION -ErrorAction SilentlyContinue
```

```bash
RUN_MOCK_INTEGRATION=1 .venv/bin/python -m pytest -q -rs
RUN_DOCKER_INTEGRATION=1 .venv/bin/python -m pytest -q -rs tests/test_compose.py
```

</details>

## Безопасность и ограничения

| Область | Ограничения и меры предосторожности |
| --- | --- |
| Данные задачи | В `live` провайдер получает текст задачи даже при `--dry-run`. Не вводите секреты и не храните их в рабочей папке. Фильтр может пропустить приватные данные или переименованный файл с ключом. |
| Результаты | В сводку попадают только счётчики `git_status` и значение `api_status`. Имена файлов, коммиты и прочитанный текст видны в CLI (`Данные>`). Драйвер `json-file` Docker Engine может сохранять `stdout` контейнера. Ограничьте доступ к журналам и срок их хранения. |
| Файлы | Инструменты повторно проверяют аргументы, отклоняют ссылки, reparse points и файлы с несколькими жёсткими ссылками. Между проверкой и открытием остаётся риск подмены (TOCTOU). Используйте приватные каталоги с одним писателем. |
| Git | Предоставьте доверенный репозиторий только для чтения и проверьте его локальный `.git/config`. Git запускается без оболочки с фиксированными аргументами и отдельным окружением. При `git_ownership` смените владельца доверенной копии вне агента. UID владельца должен совпадать с UID агента. |
| Сеть | Шлюз проверяет адреса и не использует редиректы и прокси. В `live` он блокирует приватные IP. Системный DNS и локальные файловые операции могут выйти за пределы таймаута. Провайдер может списать плату за уже отправленный запрос даже после отмены. При `ipc_unknown` сверьте расходы до повтора. |
| Docker | В `live` только шлюз получает ключ и выход в сеть. Compose не ограничивает домены, дополнительные правила задаёт хост. Агент обращается к Unix-сокету через том только для чтения. При сбое проверьте поддержку сокетов и права тома. Доступ к Docker открывает доступ к окружению сервисов. |
| Сбои записи | У SQLite и файловой системы нет общей транзакции. При сбое возможны неполный файл или потеря записи об успехе. Проверьте рабочую папку перед повтором. |

## Консольный интерфейс

Выберите один режим (`--task` или `--interactive`) и укажите `--workspace`. Флаги нельзя сокращать или повторять. Справку выводит `.\.venv\Scripts\python.exe main.py --help` (на Linux/macOS — `.venv/bin/python main.py --help`).

| Аргумент | Поведение |
| --- | --- |
| `--task TEXT` | Одна задача. По умолчанию запись исключена из плана. |
| `--interactive` | Одна задача на строку. Требуются терминалы на stdin и stdout. Несовместим с `--allow-write`, включая предварительный просмотр. |
| `--workspace PATH` | Существующая папка для `list_files`, `read_text` и новых файлов. |
| `--repo PATH` | Отдельный доверенный репозиторий с обычным каталогом `.git`. Без него или при недоступном Git обе операции Git исключены. Неверный явно заданный каталог отклоняется. |
| `--allow-write PATH` | Разрешение на одно создание по точному относительному пути (родительский каталог вроде `out` должен существовать заранее). Учитывается регистр даже в Windows. Используйте `out/report.txt` без начального `./`, обратных косых черт и `..`. Несовпадение блокирует весь план до первого действия. |
| `--dry-run` | Запрашивает и проверяет план, включая возможную запись. Инструменты и подтверждение не запускаются. Явный путь записи всё равно сверяется. Шаги получают `skipped/preview`. |

**Коды возврата CLI.** `0` — успех или штатный выход, `2` — ошибка ввода, настроек или занятое хранилище, `3` — блокировка или отказ, `4` — ошибка ответа, инструмента, IPC, лимит или таймаут, `5` — внутренний сбой или ошибка журнала, `130` — Ctrl+C, `143` — SIGTERM на POSIX.

<details><summary>Подтверждение записи, история, ввод и переменные окружения</summary>

**Запись.** В диалоге CLI показывает план до первого действия. Для текста модели видны путь, полный экранированный текст, размер в UTF-8 и SHA-256 после нормализации переводов строк. Для сводки видны шаблон и номера шагов-источников. Размер и хеш зависят от будущих результатов.

Подтверждение действует ровно один раз. Введите **да** без кавычек, пробелов и изменения регистра. Любой другой ответ, включая `/exit` и `/reset`, блокирует весь план. EOF при подтверждении блокирует запись и завершает сеанс. Если файл уже есть, диалог заканчивает задачу до подтверждения, все шаги пропускаются.

**История.** При вводе задачи `/reset` очищает историю, `/exit` и EOF завершают сеанс. Между задачами передаются только имена операций последнего успешно выполненного плана. После ошибки или отказа история очищается. Одноразовый запуск и просмотр всегда работают без истории.

**Ввод.** Передайте от 1 до 4096 байт UTF-8 с хотя бы одним непробельным символом. CLI отклоняет NUL и ряд невидимых управляющих символов, включая ZWJ и ZWNJ. Результаты поступают в stdout, причины ошибок и доступный `run_id` — в stderr. Для отмены используйте Ctrl+C.

На задачу отводится 60 секунд без учёта ожидания согласия. При первой ошибке агент прекращает выполнение плана. Уже выполненные действия не откатываются. После ошибок с кодами 2, 3 и 4 диалог продолжается.

**Окружение.** Программы читают переменные процесса. Настройки шлюза и клиента приведены в [.env.example](.env.example). Файл автоматически не загружается.

- `AGENT_MODE` принимает `mock` (по умолчанию) или `live`. Пустое значение недопустимо. В SQLite режимы исполнения обозначены `cli_mock` и `cli_live`, просмотра — `preview_mock` и `preview_live`.
- `AGENT_STATE_DIR` задаёт существующий приватный каталог для `metrics.sqlite3` и `.metrics.lock`. Рабочая папка, репозиторий, состояние и исходники должны находиться в разных каталогах без вложенности и физических совпадений. Храните ключи отдельно.
- `GATEWAY_ENDPOINT` задаёт адрес шлюза на `127.0.0.1` с портом 1–65535 либо Unix-сокет. У клиента и шлюза должен быть общий случайный `GATEWAY_IPC_TOKEN` из 16–256 печатных ASCII-символов без пробелов. До запроса к провайдеру шлюз сверяет токен и соответствие `AGENT_MODE` своему `GATEWAY_MODE`.
- `MODEL_ID` — публичный идентификатор модели, который попадёт в журнал. Не включайте в него секреты. Только шлюзу в `live` нужен `LLM_API_KEY`. У клиента запрещено даже пустое значение.

</details>

## Дополнительные сценарии запуска

Без Docker можно запустить сервер, шлюз и клиент в отдельных терминалах. Для автономного повтора и синтетического A/B в Compose используйте образы из [быстрого старта](#быстрый-старт-без-api-ключа).

<details><summary>Локальный запуск без Docker в Windows PowerShell</summary>

[Подготовьте .venv](#запуск-тестов) и отдельный доверенный репозиторий `..\demo-repo` с коммитом. Откройте три терминала в корне проекта без `LLM_API_KEY`.

Сгенерируйте общий токен командой `.\.venv\Scripts\python.exe -c "import secrets; print(secrets.token_urlsafe(32))"`. Во втором и третьем терминалах выполните `$env:GATEWAY_IPC_TOKEN = Read-Host "IPC-токен"` и введите один и тот же токен.

**1. Сервер.** Выполните `.\.venv\Scripts\python.exe mock_api.py --scenario ok --indicator none` и дождитесь `[OK] mock_api запущен`.

**2. Шлюз.** Оставьте процесс в терминале и дождитесь `[OK] Шлюз запущен`.

```powershell
$env:GATEWAY_MODE = "mock"
$env:GATEWAY_LISTEN = "127.0.0.1:18081"
$env:LLM_API_URL = "http://127.0.0.1:18080/v1/chat/completions"
$env:STATUS_API_URL = "http://127.0.0.1:18080/status"
.\.venv\Scripts\python.exe gateway.py
```

**3. Клиент.** Создайте новые каталоги данных и состояния. Для повторного запуска используйте существующие каталоги.

```powershell
$python = (Resolve-Path .\.venv\Scripts\python.exe).Path
New-Item -ItemType Directory -Path ..\workflow-data, ..\workflow-state
$env:AGENT_MODE = "mock"
$env:AGENT_STATE_DIR = "..\workflow-state"
$env:GATEWAY_ENDPOINT = "127.0.0.1:18081"
$env:MODEL_ID = "mock-planner-v1"
$roots = @("--workspace", "..\workflow-data", "--repo", "..\demo-repo")
$task = "Проверь репозиторий и статус сервиса, сохрани сводку в report.txt"
& $python main.py @roots --task $task --allow-write report.txt
& $python main.py @roots --task "Покажи последние коммиты"
& $python main.py @roots --task "Покажи файлы в рабочей папке и прочитай report.txt"
```

Для диалога выполните `& $python main.py @roots --interactive` (для показа подтверждения `да` используйте свежую рабочую папку, где ещё нет `report.txt`). Неизвестные задачи сервер отклоняет. Остановите шлюз и сервер через Ctrl+C.

Для синтетического A/B замените команду сервера на `.\.venv\Scripts\python.exe mock_api.py --profile ab`. Снова запустите шлюз во втором терминале. В третьем сохраните настройки клиента и смените модель.

```powershell
$env:MODEL_ID = "mock-planner-ab-v1"
$env:AB_CODE_COMMIT = (git rev-parse HEAD)
.\.venv\Scripts\python.exe experiment.py --mode mock --seed 42 --repeats 3
```

</details>

<details><summary>Автономный повтор в Docker Compose, синтетический A/B и выгрузка дашборда</summary>

В том же терминале Bash используйте проект `wf_demo` и его токен. Для `git_log` достаточно собранных образов. Для чтения `report.txt` нужен сохранённый том `workspace` после успешной записи. На Windows используйте Linux-контейнеры и именованные тома. Запись через bind mount Windows не проверялась.

```bash
docker compose --profile mock down
docker compose --profile mock up -d --wait --no-build --pull never gateway
docker compose --profile mock run --rm --pull never agent \
  --task "Покажи последние коммиты"
docker compose --profile mock run --rm --pull never agent \
  --task "Покажи файлы в рабочей папке и прочитай report.txt"
```

**Синтетический A/B.** Профиль `ab` имитирует ответы для проверки расчётов. В полной серии (`--limit 24 --repeats 3`) ожидаемая точность A составляет 54/72, B — 63/72. При квоте 10 запросов в минуту серия занимает от 14 минут. Перед стартом возможна пауза 60 секунд.

Для короткой проверки на восемь вызовов нужен Git на хосте. Команда `down` сохраняет том `state`.

```bash
docker compose --profile mock down
export MOCK_API_PROFILE=ab MODEL_ID=mock-planner-ab-v1
docker compose --profile mock up -d --wait --no-build --pull never gateway
docker compose --profile mock run --rm --pull never \
  -e AB_CODE_COMMIT="$(git rev-parse HEAD)" --entrypoint python \
  agent /app/experiment.py --mode mock --limit 4 --repeats 1
```

**Дашборд.** Сначала выполните первую строку отдельно и введите UUID из `[OK] Серия … complete (8)`. Затем выполните остальные команды — они создадут `/state/<UUID>/dashboard.html` в томе `state` и скопируют его в приватный каталог хоста.

```bash
read -r -p "UUID серии: " batch
out="$(mktemp -d)"
docker compose --profile mock down
docker compose --profile mock run --rm --no-deps --pull never \
  --entrypoint python agent /app/dashboard.py --batch-id "$batch"
docker compose --profile mock run --rm -T --no-deps --pull never \
  --entrypoint cat agent "/state/$batch/dashboard.html" > "$out/dashboard.html"
echo "$out/dashboard.html"
unset MOCK_API_PROFILE MODEL_ID
```

</details>

## Воспроизведение live-режима и live A/B

**Запросы к модели могут быть платными даже при `--dry-run`.** Для `live` в Docker нужен Compose с поддержкой `!reset` и `!override` из [compose.live.yaml](compose.live.yaml). Проверено на Compose v5.8.1.

Для ротации ключа обновите `LLM_API_KEY` у шлюза, перезапустите его и проверьте разрешённым запросом. Затем отзовите старый ключ. При компрометации отзовите его сразу.

Согласуйте расходы отдельно перед каждой серией. Для пилота из 16 вызовов задайте `AB_APPROVE=pilot`. Для контроля из 144 вызовов нужны `AB_APPROVE=full` и `AB_PILOT_ID`. Лимит в 160 вызовов действует в пределах одного каталога состояния. Сохраните тот же каталог, БД и способ запуска для обеих серий.

<details><summary>Настройка live A/B, тариф, бюджет и действия после прерывания</summary>

Проверьте расчёты на `mock` и зафиксируйте код, корпус и промпты. Проверьте чистоту рабочего дерева. В `AB_CODE_COMMIT` передайте полный хеш версии (40 строчных шестнадцатеричных символов).

Без `AB_CODE_COMMIT` программа читает `.git/HEAD`. Для ссылки на ветку она ищет файл в `.git/refs/heads/`, затем запись в `.git/packed-refs` размером до 1 МиБ. В образе Docker, связанном рабочем дереве или при недоступных ссылках укажите хеш явно.

В окружении клиента A/B задайте публичный `MODEL_ID`, тот же `LLM_API_URL`, что у шлюза, и переменные из таблицы. Для ставок и бюджета используйте десятичную точку, без знака, экспоненты и лишних ведущих нулей.

| Переменные | Значение |
| --- | --- |
| `AB_INPUT_RATE`, `AB_OUTPUT_RATE` | Ставки за миллион входных и выходных токенов. Каждая до 1 000 000 включительно, до восьми знаков после точки. Тарифы с дополнительными категориями не поддерживаются. |
| `AB_PRICE_URL`, `AB_PRICE_DATE` | Публичный адрес на домене провайдера или его поддомене. После `https://` от 1 до 200 символов из `A–Z`, `a–z`, `0–9`, `.`, `/`, `_`, `-`. Дата тарифа в формате ГГГГ-ММ-ДД не позднее даты начала серии по UTC. |
| `AB_CURRENCY`, `AB_BUDGET` | Три заглавные латинские буквы и общий лимит расходов с учётом пилота. До 24 цифр целой части и до 14 дробной. |
| `AB_INPUT_CAP` | Укажите `16384` только после подтверждения верхней границы входных токенов с учётом служебного формата сообщений. Для выхода резервируется 1024 токена. |

Перед контролем программа проверяет статус пилота, хеши и профиль, затем сверяет попытки с журналом. Бюджет должен покрывать расходы пилота и максимальную стоимость контроля. Для вызова с неизвестным расходом программа резервирует максимальную сумму.

Код завершения серии `0` означает успех, `2` — ошибку настроек, нехватку бюджета до старта или занятую БД. Для незавершённой серии (`incomplete`) код `4` означает остановку без внутреннего сбоя и прерывания. При сбое записи или внутренней ошибке программа возвращает `5`, при Ctrl+C — `130`.

**После прерывания пилота** сохраните БД и каталог серии. Даже одна запись `experiment_live` в журнале блокирует повторный пилот. Возобновить его нельзя. Для контроля нужен завершённый пилот.

Сопоставьте `attempts.csv` с журналом по `run_id`. Сверьте время UTC, число вызовов и списания с отчётом провайдера, включая запросы без ответа. Сверка не снимает блокировку. Не удаляйте журнал и не запускайте следующую серию без нового согласования расходов.

</details>

<details><summary>Live CLI и A/B в .venv (Windows PowerShell)</summary>

Откройте два терминала в корне проекта с общим `GATEWAY_IPC_TOKEN` и разрешённым `LLM_API_URL` из [gateway.py](gateway.py). Передайте `LLM_API_KEY` через менеджер секретов только в первый терминал. Запустите шлюз и дождитесь `[OK] Шлюз запущен`.

```powershell
$env:GATEWAY_MODE = "live"
$env:GATEWAY_LISTEN = "127.0.0.1:18081"
$env:STATUS_API_URL = "https://www.githubstatus.com/api/v2/status.json"
.\.venv\Scripts\python.exe gateway.py
```

Во втором терминале задайте `MODEL_ID` и подготовьте доверенный `..\demo-repo`. Для CLI выполните обе команды `main.py`. Для запуска только A/B пропустите их.

```powershell
$python = (Resolve-Path .\.venv\Scripts\python.exe).Path
New-Item -ItemType Directory -Path ..\live-data, ..\live-state
$env:AGENT_MODE = "live"
$env:AGENT_STATE_DIR = "..\live-state"
$env:GATEWAY_ENDPOINT = "127.0.0.1:18081"
$roots = @("--workspace", "..\live-data", "--repo", "..\demo-repo")
& $python main.py @roots --dry-run --task "Покажи последние коммиты"
$task = "Проверь репозиторий и статус сервиса, сохрани сводку в report.txt"
& $python main.py @roots --task $task --allow-write report.txt
```

Для A/B в том же терминале клиента задайте переменные тарифа и бюджета из таблицы. Если перед пилотом запускались команды CLI на том же шлюзе, выдержите 60-секундную паузу квоты перед стартом пилота.

```powershell
Start-Sleep -Seconds 60  # нужно, если перед пилотом запускались live-команды CLI
$env:AB_CODE_COMMIT = (git rev-parse HEAD)
$env:AB_APPROVE = "pilot"
.\.venv\Scripts\python.exe experiment.py --mode live --limit 8 --repeats 1
```

После успешного пилота и отдельного согласования контроля введите UUID пилота. По окончании работы остановите шлюз через Ctrl+C.

```powershell
$env:AB_PILOT_ID = Read-Host "UUID пилота"
$env:AB_APPROVE = "full"
.\.venv\Scripts\python.exe experiment.py --mode live --limit 24 --repeats 3
```

</details>

<details><summary>Live CLI и A/B в Docker Compose (Bash)</summary>

В отдельном терминале экспортируйте разрешённый `LLM_API_URL` и публичный `MODEL_ID`. Экспортируйте `LLM_API_KEY` через менеджер секретов. По умолчанию `STATUS_API_URL` указывает на `https://www.githubstatus.com/api/v2/status.json`. Используйте отдельный проект без профиля `mock`.

```bash
export COMPOSE_PROJECT_NAME=wf_live COMPOSE_DISABLE_ENV_FILE=1
unset COMPOSE_PROFILES MOCK_API_PROFILE
export GATEWAY_IPC_TOKEN="$(python3 -c 'import secrets; print(secrets.token_hex(32))')"
live=(docker compose -f compose.yaml -f compose.live.yaml)
"${live[@]}" build agent gateway
"${live[@]}" up -d --wait --no-build --pull never gateway
```

**CLI.** Первая команда проверяет план, вторая разрешает создать `report.txt`.

```bash
"${live[@]}" run --rm --no-deps --pull never agent \
  --dry-run --task "Покажи последние коммиты"
"${live[@]}" run --rm --no-deps --pull never agent \
  --task "Проверь репозиторий и статус сервиса, сохрани сводку в report.txt" \
  --allow-write report.txt
```

**A/B.** Экспортируйте переменные тарифа и бюджета из таблицы. Compose задаёт агенту режим и модель. Остальные параметры серии передайте явно через `-e`. Контейнер агента не получает `LLM_API_KEY`. Если сразу перед пилотом запускались команды CLI на том же шлюзе, выдержите 60-секундную паузу квоты.

```bash
sleep 60  # нужно, если перед пилотом запускались live-команды CLI
export AB_CODE_COMMIT="$(git rev-parse HEAD)"
run_live_series() {
  "${live[@]}" run --rm -T --no-deps --pull never \
    -e LLM_API_URL -e AB_CODE_COMMIT -e AB_INPUT_CAP -e AB_CURRENCY \
    -e AB_INPUT_RATE -e AB_OUTPUT_RATE -e AB_PRICE_DATE -e AB_PRICE_URL \
    -e AB_BUDGET -e AB_APPROVE -e AB_PILOT_ID --entrypoint python \
    agent /app/experiment.py --mode live "$@"
}
unset AB_PILOT_ID
export AB_APPROVE=pilot
run_live_series --limit 8 --repeats 1
```

После успешного пилота и отдельного согласования контроля выполните в том же терминале строку с `read` отдельно, введите UUID пилота и затем запустите полную серию.

```bash
read -r -p "UUID пилота: " AB_PILOT_ID
export AB_PILOT_ID AB_APPROVE=full
run_live_series --limit 24 --repeats 3
```

После CLI или эксперимента остановите проект, сохранив тома.

```bash
"${live[@]}" down
unset AB_APPROVE AB_PILOT_ID GATEWAY_IPC_TOKEN LLM_API_KEY
```

</details>

## Метрики и HTML-дашборд

Дашборд показывает агрегаты SQLite по всем запускам отдельно для `mock` и `live` и пересчитывает A/B по архиву одной серии. В `AGENT_STATE_DIR/<batch_id>/` лежат `manifest.json`, `attempts.csv` и `summary.md`. Поле `run_id` связывает попытку с журналом. Стоимость синтетических токенов не рассчитывается.

В процессе без ключа провайдера задайте прежний `AGENT_STATE_DIR`. Замените `ID` на UUIDv4 серии из манифеста.

```powershell
.\.venv\Scripts\python.exe dashboard.py --batch-id ID
```

Откройте `AGENT_STATE_DIR/<batch_id>/dashboard.html` в браузере. Страница работает без сервера, JavaScript и внешних запросов. Повторный запуск заменяет только HTML. Код 2 означает ошибку аргументов или окружения, 4 — проблему с данными, 5 — внутренний сбой, 130 — прерывание.

<details><summary>Выгрузка SQLite, восстановление после SIGKILL и горячий снимок через Connection.backup()</summary>

**Остановленная БД.** Выполняйте команды Bash в том же терминале быстрого старта (либо задайте в новом терминале `export COMPOSE_PROJECT_NAME=wf_demo COMPOSE_DISABLE_ENV_FILE=1 GATEWAY_IPC_TOKEN="$(python3 -c 'import secrets; print(secrets.token_hex(32))')"` — токен нужен для интерполяции `compose.yaml` даже с `--no-deps`). Том `state` хранит весь `/state`, включая `.metrics.lock` и возможный `metrics.sqlite3-journal`. Не подключайте один том одновременно из разных ОС. Дождитесь остановки всех писателей.

После штатной остановки переходите к выгрузке. После `SIGKILL` сначала откройте исходную базу вместе с журналом, чтобы SQLite завершила откат, а приложение отметило прерванные операции. Сверьте созданные файлы до повтора задачи.

```bash
docker compose --profile mock run --rm -T --no-deps --pull never \
  --entrypoint python agent -c '
from pathlib import Path
import metrics
path = Path("/state/metrics.sqlite3")
if not path.is_file() or path.stat().st_size == 0:
    raise SystemExit("Исходная БД отсутствует")
with metrics.open_metrics(path) as session:
    print(session.db.execute("PRAGMA integrity_check").fetchone()[0])
'
```

После штатной остановки или восстановления с результатом `ok` выгрузите файл, пока нет новых писателей.

```bash
out="$(mktemp -d)"
docker compose --profile mock run --rm -T --no-deps --pull never \
  --entrypoint cat agent /state/metrics.sqlite3 > "$out/metrics.sqlite3"
```

**Горячий снимок.** При работающем писателе используйте `sqlite3.Connection.backup()` из отдельного процесса. Оставьте место для временной копии в томе `state`. При ошибке не используйте файл выгрузки.

```bash
out="$(mktemp -d)"
docker compose --profile mock run --rm -T --no-deps --pull never \
  --entrypoint python agent -c '
import shutil, sqlite3, sys, tempfile
from contextlib import closing
with tempfile.TemporaryDirectory(dir="/state") as folder:
    path = folder + "/snapshot.db"
    with closing(sqlite3.connect("file:/state/metrics.sqlite3?mode=ro", uri=True)) as src:
        with closing(sqlite3.connect(path)) as dst:
            src.backup(dst)
    with open(path, "rb") as stream:
        shutil.copyfileobj(stream, sys.stdout.buffer)
' > "$out/metrics.sqlite3"
```

</details>

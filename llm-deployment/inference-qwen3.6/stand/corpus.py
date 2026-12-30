"""Генерация воспроизводимых запросов и расписаний нагрузки."""

import json
import math
import random
from datetime import date, timedelta
from pathlib import Path

EXTRA = {
    "chat_template_kwargs": {"enable_thinking": False}, "temperature": 0.7, "top_p": 0.8, "top_k": 20,
    "min_p": 0.0, "presence_penalty": 1.5, "repetition_penalty": 1.0, "ignore_eos": False,
}
OUTPUT = {"N": 128, "D": 128, "Chat": 384, "text": 1536, "code": 1536}
# Начальные оценки. Сверить распределение prompt_tokens на выбранной ревизии.
CLAUSES = {4096: 70, 6144: 107}
NEGATIVES = {2, 8, 11, 17, 19}
DELAYS_MS = (2000, 8000, 20000, 8000, 2000)
G_ORDER = ("text", "code", "code", "text", "code", "text", "text", "code")
X_RATES = {"Chat": (0.5, 0.1), "D": (0.5, 0.4), "G": (1 / 6, 0.6)}
SCENES = ("возвратов", "поставок", "ремонтов", "заявок", "перевозок", "заказов", "проверок", "инцидентов")
OFFICES = ("Псков", "Иркутск", "Ярославль", "Вологда", "Тюмень", "Омск", "Тула", "Воронеж")
ROLES = ("руководителя смены", "менеджера по качеству", "нового диспетчера", "директора филиала")
STAGES = ("приём", "проверка", "обработка", "передача", "сверка", "закрытие")
ITEMS = ("pumps", "sensor kits", "cable reels", "pressure gauges", "steel valves", "filters", "spare motors")
RECORDS = ("packing list", "handover form", "inspection report", "batch register", "site log")
ISSUES = ("damaged seals", "missing labels", "moisture", "loose parts", "unreadable codes", "missing parts")
PARTIES = ("Alder", "Pine", "Maple", "Birch", "Redwood", "Willow", "Spruce", "Laurel")
QUESTIONS = ("effective date of this agreement", "signature date", "first report deadline", "first payment deadline")


def _row(kind: str, key: str, prompt: str) -> dict:
    """Сформировать изолированное сообщение без служебной разметки в тексте."""
    return {
        "session_id": key, "messages": [{"role": "user", "content": prompt}],
        "output_length": OUTPUT[kind], "_class": kind, "extra": {**EXTRA, "stream_options": {"include_usage": True}},
    }


def reasoning(effort: str) -> list[dict]:
    """Повторить десять вопросов при неизменных параметрах, кроме уровня рассуждений."""
    prompts = (
        "Как перенести встречу на завтра и вежливо предупредить коллег?",
        "Почему среднее время ответа иногда вводит в заблуждение?",
        "Из 240 заявок 18 просрочены. Какой процент закрыт вовремя?",
        "У клиента дважды списалась оплата за один заказ. Что уточнить в первую очередь?",
        "На складе 12 комплектов, 4 забронированы. Завтра привезут 9. Хватит ли на заказ из 18?",
        "Утром вовремя закрыли 90 из 100 заявок, вечером 30 из 50. Сколько процентов закрыли вовремя за день?",
        "Вчера было 42 возврата из 700, сегодня 55 из 1100. Улучшился ли показатель и на сколько процентных пунктов?",
        "Три задачи занимают 20, 35 и 40 минут. Первая должна закончиться перед третьей. "
        "Как быстрее закончить все задачи вдвоём, если каждую выполняет один человек?",
        "Спрос вырос на треть, время обработки одной заявки уменьшилось на четверть. "
        "Как изменилась суммарная трудоёмкость за день?",
        "Нужно отвезти 74 коробки. Малый рейс берёт до 10 за 600 рублей, большой до 24 за 1100. "
        "Больших рейсов доступно не более трёх. Какова минимальная полная стоимость?",
    )
    rows = []
    for i, question in enumerate(prompts, 1):
        row = _row("N", f"reason-{i:02}", question + " Ответь кратко, до двух предложений.")
        row.update(output_length=2048, _class="Reasoning", _reason_case=True)
        row["extra"]["chat_template_kwargs"] = {"enable_thinking": effort == "on"}
        rows.append(row)
    return rows


def mtp_mix(per_class: int) -> list[dict]:
    """Чередовать три типа короткой выдачи с одним независимым ответом на задание."""
    jobs = (
        "Верни список значений выше порога, сохрани порядок",
        "Посчитай долю значений выше порога, для пустого списка верни 0",
        "Найди индекс первого превышения порога или None",
        "Замени значения выше порога самим порогом, не меняя исходный список",
        "Верни сумму всех превышений порога",
        "Найди длину самой длинной серии значений выше порога",
    )
    questions = (
        "Как начать разговор с командой, чтобы никто не замкнулся?",
        "Что бы ты спросил у коллеги, который только что сдал смену?",
        "Как объяснить ситуацию человеку, который у нас первый день?",
        "Что я мог упустить, когда смотрел только на итог за смену?",
        "Как спокойно ответить недовольному клиенту, если причина задержки пока неизвестна?",
        "С чего бы ты начал завтра, будь ты на моём месте?",
    )
    rows = []
    for i in range(per_class):
        rng = random.Random(f"mtp-{i}")
        total, late = rng.randint(150, 880), rng.randint(3, 57)
        facts = f"{rng.choice(OFFICES)}, участок {101 + i}. Из {total} {rng.choice(SCENES)} задержано {late}."
        prompts = [
            ("code", f"Напиши функцию Python для списка целых чисел. Порог по умолчанию {late + i * 100}. "
                     f"{jobs[i % len(jobs)]}. Только код функции и два assert, до 12 строк."),
            ("text", f"{facts} Заполни служебную записку для {rng.choice(ROLES)} по шаблону из четырёх строк "
                     "«Участок», «Объём», «Отклонение», «Следующее действие». До 60 слов. Не выдумывай причины."),
            ("Chat", f"Я сегодня первый раз отвечаю за смену. {facts} {questions[i % len(questions)]} "
                     "Ответь по-человечески, в пределах 60 слов."),
        ]
        offset = i % len(prompts)
        for kind, prompt in prompts[offset:] + prompts[:offset]:
            row = _row(kind, f"mtp-{kind}-{i}", prompt)
            row.update(output_length=256, _mtp_mix=True)
            row["extra"]["return_spec_tokens_details"] = True
            rows.append(row)
    return rows


def _document(key: str, index: int, target: int, *, field: int = 0, negative: bool = False) -> dict:
    """Собрать договор с однозначным эталоном и независимой от вопроса основной частью."""
    rng = random.Random(key)
    signed = date(2024, 1, 1) + timedelta(days=rng.randrange(730))
    dates = [(signed + timedelta(days=d)).isoformat() for d in (rng.randint(2, 12), 0, 25, 45)]
    facts = [
        f"This agreement takes effect on {dates[0]}.", f"The parties signed this agreement on {dates[1]}.",
        f"The first report is due on {dates[2]}.", f"The first payment is due on {dates[3]}.",
    ]
    if negative:
        facts[0] = "The parties will agree on the effective date in a separate notice."
    paragraphs = [f"{rng.choice(PARTIES)} Works, procurement contract {rng.randrange(10000, 99999)}-{index}. "
                  "These terms govern inspections of separate lots delivered to the buyer."]
    for number in range(1, CLAUSES[target] + 1):
        site = rng.randrange(10, 99)
        count = rng.randint(8, 160)
        record = rng.choice(RECORDS)
        issue = rng.choice(ISSUES)
        action = rng.choice((
            f"If inspectors find {issue}, they must quarantine the affected units and notify the buyer in writing.",
            f"The seller shall replace units with {issue} at its own expense before any further shipment.",
            f"The receiving team must record any evidence of {issue} and attach photographs to the report.",
        ))
        paragraphs.append(
            f"Lot {number}. At depot {site} the supplier shall deliver {count} {rng.choice(ITEMS)}. "
            f"The {record} must identify the carrier and the serial numbers of all units in this lot. {action}"
        )
    for fact, pos in zip(facts, rng.sample(range(1, len(paragraphs)), len(facts))):
        paragraphs[pos] += " " + fact
    paragraphs.append(
        f"Extract the {QUESTIONS[field]} from this contract. Return only a JSON object with date (YYYY-MM-DD) "
        "and evidence (the exact complete sentence, including punctuation). If no explicit date is given "
        "for this field, return null for both values. Do not infer a date from another event."
    )
    row = _row("D", key, "\n\n".join(paragraphs))
    missing = negative and field == 0
    row["_expected"] = {"date": None, "evidence": None} if missing else {"date": dates[field], "evidence": facts[field]}
    row.update(_document_id=key, _target_input=target, _field=field)
    return row


def _task(kind: str, key: str, index: int) -> dict:
    """Сформировать запрос по профилю и идентификатору."""
    if kind == "D":
        return _document(key, index, 6144 if index % 5 == 4 else 4096, negative=index % 20 in NEGATIVES)
    rng = random.Random(key)
    city, scene, role = rng.choice(OFFICES), rng.choice(SCENES), rng.choice(ROLES)
    size, late = rng.randint(200, 980), rng.randint(12, 88)
    minutes = rng.randint(10, 95)
    header = f"{city}, участок {rng.randrange(100, 999)}. За смену из {size} {scene} вне срока обработано {late}."
    if kind == "N":
        prompts = (
            "Сколько уложилось в срок? Приведи расчёт.",
            "Найди долю опозданий в процентах с одним знаком после запятой.",
            "Какой показатель стоит проверить следующим и почему?",
            "Составь короткую сводку без предположений о причинах.",
            "Придумай заголовок с числом просрочек и названием города.",
        )
        instruction = f"{prompts[index % len(prompts)]} Ответ для {role}, до 30 слов."
    elif kind == "Chat":
        details = []
        for i in range((0, 6, 15)[index % 3]):
            details.append(f"Пост {i + 1}, этап «{rng.choice(STAGES)}». Медиана ожидания {rng.randint(1, 70)} мин, "
                           f"максимум {rng.randint(74, 160)} мин, число наблюдений {rng.randint(12, 350)}.")
        focus = rng.choice(("проверки причин задержек", "обучения команды", "контроля качества", "передачи смены"))
        instruction = " ".join(details + [
            f"Предложи для {role} план {focus} из трёх действий. На совещание есть {minutes} минут. "
            "Укажи цель и проверяемый результат каждого шага. До 110 слов."
        ])
    elif kind == "text":
        genre = rng.choice(("служебную записку", "инструкцию для разбора смены", "план внутренней проверки"))
        instruction = (
            f"В предыдущую смену было {size + 32} {scene}, из них {late + 5} вне срока. "
            f"Сейчас медиана ожидания {minutes} мин, раньше {minutes + 9} мин. "
            f"Подготовь {genre} для {role} объёмом 400–500 слов. Включи разделы «Факты», «Сравнение», "
            "«Гипотезы», «Проверка», «Риски», «Решение». Сохрани исходные числа, сравни доли с расчётом, "
            "отдели факты от догадок. Для каждой из трёх возможных причин задай способ проверки, нужные "
            "данные и условие отказа от гипотезы. Заверши планом следующей смены. Не выдумывай наблюдения."
        )
    else:
        metric = rng.choice(("максимум", "медиану", "сумму", "минимум"))
        instruction = (
            f"Для {role} нужен модуль контроля {scene}. Числа смены выше служат только контекстом. "
            f"Реализуй на Python 3.11 функцию summarize(rows, limit={minutes}), где rows — одноразовый поток "
            "словарей с ключами id (строка), team (строка), minutes (целое >=0). Игнорируй записи с пустыми "
            "или неверными полями, включая bool и пробельные строки. Удали пробелы по краям строк. Для каждого "
            "id учитывай только первую правильную запись во всём потоке. Сгруппируй по team и верни список "
            f"кортежей (team, count, overdue, value) по алфавиту команд. В overdue посчитай minutes > limit, "
            f"в value верни {metric} всех minutes группы. Для пустого ввода верни []. При неверном limit "
            "выброси ValueError по тем же правилам, что для minutes. Добавь аннотации типов, однострочные "
            "docstring, минимум восемь тестов unittest с краевыми случаями, включая генератор и дубликаты "
            "из разных команд. Ответом должен быть один законченный файл без Markdown. Только стандартная библиотека."
        )
    return _row(kind, key, f"{header} {instruction}")


def _schedule(profile: str, rate: float, seconds: float, prefix: str, offset: float = 0.5,
              start: float = 0, *, single: bool = False, burst: bool = False) -> list[dict]:
    """Распределить независимые старты, задать вторым ходам задержку после ответа."""
    n = round(rate * seconds)
    if n < 1 or not math.isclose(n, rate * seconds, abs_tol=1e-8, rel_tol=0):
        raise ValueError(f"{profile}: выберите окно с целым положительным числом стартов")
    rows = []
    for i in range(n):
        kind = G_ORDER[i % len(G_ORDER)] if profile == "G" else profile
        key = f"{prefix}-{profile}-{i}"
        row = _task(kind, key, i)
        row["timestamp"] = round(1000 * (start + (i + offset) * seconds / n))
        if burst:
            row["_burst"] = True
        rows.append(row)
        if profile == "Chat" and not single:
            row["assistant_responses"] = "live"
            question = f"Уточни шаг {i % 3 + 1} из твоего плана. Кто отвечает за результат и как проверить его до конца смены?"
            follow = _row("Chat", key, question)
            follow.update(delay=DELAYS_MS[i % len(DELAYS_MS)], assistant_responses="live")
            rows.append(follow)
    return rows


def _router(prefix: str) -> list[dict]:
    """Чередовать шесть популярных договоров и восемь новых на четырёх кругах."""
    rows = []
    for lap in range(4):
        for slot in range(8):
            doc = (slot + lap) % 6 if slot < 6 else 2 * lap + slot
            row = _document(f"{prefix}-{doc}", doc, 4096, field=lap)
            row.update(session_id=f"{prefix}-{doc}-{lap}", timestamp=500 * len(rows))
            rows.append(row)
    return rows


def _mixed(prefix: str, level: float, seconds: float, *, lite: bool, burst: bool) -> list[dict]:
    """Объединить по времени независимые старты, сохранив рядом зависимые ходы."""
    rows = []
    for kind, (rate, offset) in X_RATES.items():
        if not (lite and kind == "G"):
            tasks = _schedule(kind, rate * level, seconds, prefix, offset, single=lite)
            if lite:
                # В соседних парах менять порядок Chat и D, сохраняя временные слоты.
                for i, task in enumerate(tasks):
                    first = (i % 2 == 0) == (kind == "Chat")
                    task["timestamp"] = 2000 * i + (200 if first else 1200)
            rows.extend(tasks)
    if burst:
        rows.extend(_schedule("D", 2, 20, f"burst-{prefix}", 0.9, 20, burst=True))
    times = {row["session_id"]: row["timestamp"] for row in rows if "timestamp" in row}
    return sorted(rows, key=lambda row: times[row["session_id"]])


def peak(profile: str, level: float, *, burst: bool, repeat: int = 0, phase: int = 20) -> list[dict]:
    """Построить обычный поток и при необходимости добавить столько же стартов в средней трети."""
    if profile not in {"D", "G", "Chat"} or phase <= 0 or level <= 0:
        raise ValueError("Для пика нужны D, G или Chat, положительные темп и длительность фазы")
    prefix = f"peak-{profile}-{repeat}"
    rows = _schedule(profile, level, 3 * phase, prefix, 0.25)
    if burst:
        rows.extend(_schedule(profile, level, phase, f"extra-{prefix}", 0.75, phase, burst=True))
    times = {row["session_id"]: row["timestamp"] for row in rows if "timestamp" in row}
    return sorted(rows, key=lambda row: times[row["session_id"]])


def trace(profile: str, level: float, *, count: int | None = None, repeat: int = 0,
          seconds: float | None = None) -> list[dict]:
    """Вернуть готовую точку в памяти, repeat меняет задания одинаково для всех схем."""
    if not math.isfinite(level) or level <= 0 or repeat < 0:
        raise ValueError("Нужны положительный уровень и неотрицательный номер набора")
    if profile != "N" and count is not None:
        raise ValueError("count задаётся только для N")
    if seconds is not None and (profile not in {"D", "G", "Chat", "X"} or seconds <= 0 or not math.isfinite(seconds)):
        raise ValueError("Длина окна задаётся для D, G, Chat и X в секундах")
    prefix = f"{profile}-{repeat}"
    if profile == "N":
        n = 5 * int(level) if count is None else count
        if not float(level).is_integer() or n < level:
            raise ValueError("N должно быть целым, число заданий не меньше N")
        return [_task("N", f"{prefix}-{i}", i) for i in range(n)]
    if profile in {"D", "G", "Chat"}:
        return _schedule(profile, level, seconds or 40, prefix)
    if profile == "X":
        return _mixed(prefix, level, seconds or 60, lite=False, burst=False)
    if level != 1:
        raise ValueError(f"Профиль {profile} требует level=1")
    if profile in {"X0", "X1", "Lite0", "Lite1"}:
        return _mixed(f"X-{repeat}", 1, 60, lite=profile.startswith("Lite"), burst=profile.endswith("1"))
    if profile in {"Chunk0", "Chunk1"}:
        rows = _schedule("Chat", 5, 0.6, f"chunk-{repeat}", 0, single=True)
        if profile == "Chunk1":
            rows.append({**_document(f"chunk-D-{repeat}", 0, 6144), "timestamp": 1000})
        return rows
    if profile == "Router":
        return _router(prefix)
    if profile in {"Text", "Code"}:
        return [{**_task(profile.lower(), prefix, 0), "timestamp": 0}]
    if profile == "Warm":
        tasks = [("N", 0), ("D", 1), ("text", 2), ("D", 4)]
        return [{**_task(kind, f"{prefix}-{index}", index), "timestamp": 500 * i}
                for i, (kind, index) in enumerate(tasks)]
    raise ValueError(f"Неизвестный профиль {profile}")


def read_trace(path: str | Path) -> list[dict]:
    """Загрузить сохранённую трассу запросов из JSONL."""
    with Path(path).open(encoding="utf-8") as source:
        rows = [json.loads(line) for line in source if line.strip()]
    required = {"session_id", "messages", "_class", "output_length", "extra"}
    if not rows or any(not isinstance(row, dict) or not required.issubset(row) for row in rows):
        raise ValueError("Нужен непустой JSONL в формате строк trace()")
    return rows

"""Короткие серии по числу одновременных запросов и по независимой частоте старта."""

from math import isclose, isfinite
from statistics import median
from typing import Any

import corpus

RATES = {"D": (1, 8), "G": (0.2, 1.6), "Chat": (0.5, 1), "X": (1, 2)}
TIMEOUTS = {"D": 15, "G": 95, "Chat": 35, "X": 95}
MIDDLE = {"D": 3, "G": 0.6, "Chat": 0.75, "X": 1.5}
TAILS = {"D": 15, "G": 95, "Chat": 90, "X": 210}
CLASSES = {"D": ("D",), "G": ("text", "code"), "Chat": ("Chat",), "X": ("D", "Chat", "text", "code")}
GENERATION_LIMITS = {"ttft": 3, "tpot_ms": 50, "e2e": 90}
LIMITS = {"D": {"e2e": 10}, "Chat": {"ttft": 2, "gap": 1, "e2e": 30},
          "text": GENERATION_LIMITS, "code": GENERATION_LIMITS}
MARGIN = 0.8


def _reliable(r: Any, label: str, result: dict) -> bool:
    """Отделить неполный запуск и отставание клиента от нарушения по задержке."""
    lag = result.get("lag")
    if result.get("expected") != result.get("count") or lag is None or not isfinite(lag) or lag > 0.1:
        r.note(f"{label}. Не все старты подтверждены или опаздывает клиент. Серию остановили.")
        return False
    if result.get("errors"):
        r.note(f"{label}. Есть ошибки вызовов. Прежде чем продолжить, проверить журнал.")
        return False
    return True


def concurrency(r: Any, levels: list[int]) -> None:
    """Измерить каждый заданный уровень до первого технического срыва."""
    for n in levels:
        label = f"{r.mode}-N{n}"
        result = r.point(label, corpus.trace("N", n), 15, 45, concurrency=n)
        if not _reliable(r, label, result):
            break
        if not result["ok"]:
            r.note(f"{label}. Не пройдена техническая проверка, дальнейший рост N пропускаем.")
            break
        if n > 1 and not result.get("saturation", {}).get("held", False):
            r.note(f"{label}. Удержание N не подтверждено. Проверить интервалы открытых вызовов.")


def _window(profile: str, rate: float) -> int:
    """Выбрать короткое окно, сохраняя целые старты и доли классов."""
    if profile == "X":
        for seconds in (60, 120):
            blocks = seconds * rate / 12
            if round(blocks) > 0 and isclose(blocks, round(blocks), abs_tol=1e-8, rel_tol=0):
                return seconds
        raise ValueError("Для X нужна частота с целыми парами генераций за 60 или 120 с")
    count = rate * 40
    if not isclose(count, round(count), abs_tol=1e-8, rel_tol=0) or round(count) < 1:
        raise ValueError(f"{profile}: за 40 с нужно целое число независимых стартов")
    if profile == "G" and round(count) % 2:
        raise ValueError("Для G нужно поровну текстов и программ")
    return 40


def _pair(r: Any, profile: str) -> tuple[float, float]:
    """Проверить оба темпа до первой отправки."""
    pair = r.options.get("rates", {}).get(profile, RATES[profile])
    if len(pair) != 2 or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not isfinite(v) for v in pair):
        raise ValueError(f"{profile}: задайте два числовых уровня")
    low, high = pair
    if not 0 < low < high:
        raise ValueError(f"{profile}: нужны две возрастающие положительные частоты")
    _window(profile, low)
    _window(profile, high)
    return low, high


def _thirds(series: list, seconds: int) -> list[float]:
    """Рассчитать медианы при наличии отсчётов хотя бы в 80% секунд каждой трети."""
    values = []
    for i in range(3):
        part = [(t, y) for t, y in series if i * seconds / 3 <= t < (i + 1) * seconds / 3]
        if len({int(t) for t, _ in part}) < 0.8 * seconds / 3 or any(not isfinite(y) or y < 0 for _, y in part):
            return []
        values.append(median(y for _, y in part))
    return values


def _workers(mode: str, metrics: dict, seconds: int) -> dict[str, list[float]]:
    """Проверить оба ряда каждого исполнителя без сложения показателей рангов."""
    medians = {}
    for worker in ("w0", "w1") if mode == "C" else ("w0",):
        for kind in ("queue", "active"):
            selected = [k for k in metrics if k.startswith(f"{kind}/{worker}/")]
            if not selected:
                return {}
            for key in selected:
                medians[key] = _thirds(metrics[key]["data"], seconds)
                if not medians[key]:
                    return {}
    return medians


def _quality(profile: str, groups: dict) -> str:
    """Выявить неполные данные или содержательную проблему, которую не объяснить частотой."""
    for name in CLASSES[profile]:
        group = groups.get(name, {})
        tasks = group.get("tasks", 0)
        if not tasks or any(group.get(k) is None or not isfinite(group[k]) for k in LIMITS[name]):
            return f"{name}. Неполные данные о заданиях или времени ответа."
        if name == "D":
            if group.get("judged") != tasks or group.get("verified") is None:
                return "D. Нет полной проверки по эталону."
            verified = group["verified"]
            if verified < 0.95 * tasks and (group["ok"] or verified < group.get("timely", tasks)):
                return f"D. Верны и своевременны {verified} из {tasks}. Проверить даты и цитаты."
    return ""


def _headroom(result: dict, medians: dict[str, list[float]], seconds: int) -> str:
    """Вернуть причину, по которой удвоение верхней частоты пока не обосновано."""
    for name, group in result["groups"].items():
        if name == "D" and group["verified"] != group["tasks"]:
            return "не все D верны и своевременны"
        for key, limit in LIMITS[name].items():
            if group[key] > MARGIN * limit:
                return f"{name}, p95 {key} выше {MARGIN:.0%} порога"
    for key, (first, middle, last) in medians.items():
        if key.startswith("queue/") and max(first, middle, last) > 0:
            return f"{key}, ненулевая медиана очереди"
        if key.startswith("active/"):
            values = result["metrics"][key]["data"]
            if not any(y > 0 for t, y in values if seconds / 3 <= t < seconds):
                return f"{key}, нет наблюдаемой работы"
            if last > middle + max(1, 0.2 * middle):
                return f"{key}, число активных запросов ещё растёт"
    pending = _thirds([(row[0], row[3]) for row in result.get("timeline", [])], seconds)
    if not pending or pending[2] > pending[1] + max(1, 0.2 * pending[1]):
        return "число незавершённых HTTP-вызовов неизвестно или ещё растёт"
    return ""


def _attempt(r: Any, profile: str, rate: float, *, check_margin: bool = False) -> bool | None:
    """Различить срыв по нагрузке, пригодную точку и остановку без следующего шага."""
    label = f"{r.mode}-{profile}-{rate:g}"
    seconds = _window(profile, rate)
    rows = corpus.trace(profile, rate, seconds=seconds)
    result = r.point(label, rows, TIMEOUTS[profile], seconds)
    if not _reliable(r, label, result):
        return None
    issue = _quality(profile, result.get("groups", {}))
    if issue:
        r.note(f"{label}. {issue} Поиск остановлен.")
        return None
    for kind in ("text", "code"):
        group = result["groups"].get(kind)
        if group and (not isfinite(group.get("median_tokens") or 0) or (group.get("median_tokens") or 0) < 768):
            r.note(f"{label}. {kind}, медиана выдачи ниже 768 токенов или неизвестна. Сравнение только для фактических длин.")
            if check_margin and result["ok"] and not result.get("rising"):
                r.note(f"{label}. Удвоение пропущено, длинная выдача G не подтверждена.")
                return None
    medians = _workers(r.mode, result.get("metrics", {}), seconds)
    if not medians:
        r.note(f"{label}. Недостаточно отсчётов очереди или активности исполнителей. Поиск остановлен.")
        return None
    if result.get("rising"):
        r.note(f"{label}. Очередь растёт. Сверить заполнение с исходами и проверить более лёгкий уровень.")
        return False
    if not result["ok"]:
        return False
    if check_margin:
        issue = _headroom(result, medians, seconds)
        if issue:
            r.note(f"{label}. Технические сроки выдержаны. Удвоение пропущено, {issue}.")
            return None
    return True


def rates(r: Any, profile: str, *, refine: bool = False) -> None:
    """Измерить два базовых уровня и при необходимости уточнить границу нагрузки."""
    low, high = _pair(r, profile)
    first = _attempt(r, profile, low)
    if first is None:
        return
    if not first:
        r.note(f"{r.mode} {profile}. Нижний уровень не прошёл проверку. Верхний пропущен.")
        candidate = low / 2
    else:
        second = _attempt(r, profile, high, check_margin=refine)
        if second is None:
            return
        if second:
            candidate = high * 2
        else:
            candidate = MIDDLE[profile] if (low, high) == RATES[profile] else (low + high) / 2
    if not refine:
        return
    try:
        seconds = _window(profile, candidate)
    except ValueError as exc:
        r.note(f"{r.mode} {profile}. Уточнение {candidate:g} пропущено. {exc}")
        return
    cost = seconds + TAILS[profile] + 15
    if not r.can_spend(cost):
        r.note(f"{r.mode} {profile}. Уточнение {candidate:g} требует {cost} с. Сохраняем резерв на основные точки.")
        return
    r.note(f"{r.mode} {profile}. Дополнительный замер при {candidate:g}, окно подачи {seconds} с.")
    _attempt(r, profile, candidate)

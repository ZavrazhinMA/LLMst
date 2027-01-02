"""Явные точки C/B, P и E/F для повторной аренды двух H100."""

import hashlib
import math
import time
from datetime import datetime

if __package__:
    from . import corpus, traffic
else:
    import corpus
    import traffic

CLOSE = 720
SWITCH = {"C": 240, "B": 180, "P": 270, "E": 300, "F": 300}
# Подача, таймаут HTTP-вызова, полный резерв с зависимым ходом и очисткой кэша.
WINDOWS = {"D8": (40, 15, 70), "X2": (60, 95, 285), "D8-r2": (40, 15, 70),
           "D8-120": (120, 15, 150), "D6": (40, 15, 70)}
PROFILES = {"C": tuple(WINDOWS), "B": tuple(WINDOWS), "P": ("X2", "D8"), "E": ("X2",), "F": ("X2",)}
POINTS = tuple(f"{mode}-{key}" for mode, keys in PROFILES.items() for key in keys)
ORIGINAL = {"D8": "ccba250921f7d04f77562959b2f4a29a1d37c6c5f034e3a42e4f7f498bbaed23",
            "X2": "5ebfcbb35719a31c58fa115516754bf2b2ed8eda559cd94459e801618340b739"}


def remaining(settings: dict) -> float:
    """Считать все паузы и подготовку от Rent с отдельным резервом на закрытие."""
    minutes = settings.get("minutes", 90)
    if type(minutes) is not int or minutes not in (45, 65, 90):
        raise ValueError("Окно аренды в минутах должно быть 45, 65 или 90.")
    if settings.get("live") is False:
        return minutes * 60 - CLOSE
    if settings.get("live") is not True:
        raise ValueError("Задайте live явно как true или false.")
    start = datetime.fromisoformat(settings["started_at"])
    price, extra = settings["pair_usd_hour"], settings["other_usd"]
    if start.tzinfo is None or start.timestamp() > time.time() + 2:
        raise ValueError("Нужно фактическое started_at с часовым поясом.")
    if (any(type(n) not in (int, float) or not math.isfinite(n) for n in (price, extra))
            or price <= 0 or not 0 <= extra < 10):
        raise ValueError("Уточните ставку за пару и резерв расходов в пределах $10.")
    if not settings.get("model_dir", "").startswith("/") or not settings.get("target"):
        raise ValueError("Укажите target и абсолютный путь model_dir на VM.")
    span = min(minutes * 60, math.floor(3600 * (10 - extra) / price))
    return span - CLOSE - (time.time() - start.timestamp())


def trace(key: str) -> list[dict]:
    """Сохранить оригинальные D8/X2 и сбалансировать чётные и нечётные слоты новых наборов."""
    if key == "X2":
        rows = corpus.trace("X", 2)
    elif key in ("D8", "D8-r2"):
        rows = corpus.trace("D", 8)
    elif key in ("D8-120", "D6"):
        long = key == "D8-120"
        rows = corpus.trace("D", 8 if long else 6, repeat=1 if long else 2, seconds=WINDOWS[key][0])
        # Каждые 20 документов структура длин и null одинакова. В соседнем блоке меняем чётность.
        for i in range(20, len(rows), 40):
            for j in range(i, i + 20, 2):
                left, right = rows[j], rows[j + 1]
                left["timestamp"], right["timestamp"] = right["timestamp"], left["timestamp"]
                rows[j], rows[j + 1] = right, left
    else:
        raise ValueError(key)
    digest = hashlib.sha256("".join(map(traffic.line, rows)).encode()).hexdigest()
    original = ORIGINAL.get(key.removesuffix("-r2"))
    if original and digest != original:
        raise RuntimeError(f"Изменилась исходная трасса {key}. Сверьте корпус с архивом 26 декабря.")
    return rows


def choices(mode: str, done: list[str]) -> dict[str, int]:
    """Дать разрешённые действия и необходимое время с учётом уже начатых пар."""
    if not mode:
        return {"C": 15 + SWITCH["C"] + 2 * WINDOWS["D8"][2] + SWITCH["B"]}
    if mode == "C":
        completed = [point[2:] for point in done]
        reserve = SWITCH["B"] + sum(WINDOWS[key][2] for key in completed)
        if not completed:
            return {"C-D8": reserve + 2 * WINDOWS["D8"][2]}
        return {"B": reserve, **{f"C-{key}": reserve + 2 * WINDOWS[key][2]
                                  for key in WINDOWS if key not in completed}}
    if mode == "B":
        pending = [point[2:] for point in done if point.startswith("C-") and f"B-{point[2:]}" not in done]
        if pending:
            reserve = sum(WINDOWS[key][2] for key in pending)
            return {f"B-{key}": reserve for key in pending}
    if mode == "P":
        pending = [key for key in PROFILES["P"] if f"P-{key}" not in done]
        if pending:
            return {f"P-{key}": sum(WINDOWS[k][2] for k in pending) for key in pending}
    pair = SWITCH["F"] + WINDOWS["X2"][2]
    if mode == "E":
        return {"F": pair} if "E-X2" in done else {"E-X2": pair + WINDOWS["X2"][2]}
    if mode == "F":
        return {} if "F-X2" in done else {"F-X2": WINDOWS["X2"][2]}
    options = {"E": SWITCH["E"] + WINDOWS["X2"][2] + pair}
    if mode == "B":
        options["P"] = SWITCH["P"] + sum(WINDOWS[k][2] for k in PROFILES["P"])
    return options

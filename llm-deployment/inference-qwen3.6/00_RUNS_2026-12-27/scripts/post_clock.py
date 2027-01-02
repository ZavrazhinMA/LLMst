"""Окно дополнительных замеров на текущей аренде."""

import math
import time
from datetime import datetime

CLOSE = 720


def timestamp(value: str) -> float:
    """Разобрать отметку времени с обязательным часовым поясом."""
    stamp = datetime.fromisoformat(value)
    if stamp.utcoffset() is None:
        raise ValueError("Для времени аренды нужен часовой пояс.")
    return stamp.timestamp()


def remaining(settings: dict) -> float:
    """Вернуть время до остановки с учётом средств на закрытие."""
    limit = settings.get("post_run_limit")
    if not isinstance(limit, dict) or not all(limit.get(key) for key in ("active_utc", "observed_utc", "remaining_usd")):
        raise ValueError("Заполни post_run_limit в рабочем файле RERUN_SETTINGS.")
    started = timestamp(settings["started_at"])
    active = timestamp(limit["active_utc"])
    observed = timestamp(limit["observed_utc"])
    balance = limit["remaining_usd"]
    price = settings["pair_usd_hour"]
    now = time.time()
    if settings.get("live") is not True or type(price) not in (int, float) or not math.isfinite(price) or price <= 0:
        raise ValueError("Нужна реальная аренда с указанной ставкой.")
    if not started <= observed <= now + 2 or active <= observed:
        raise ValueError("Неверное окно наблюдения и остановки.")
    if type(balance) not in (int, float) or not math.isfinite(balance) or (active + CLOSE - observed) * price / 3600 > balance:
        raise ValueError("Недостаточно остатка на замеры и закрытие.")
    return active - now

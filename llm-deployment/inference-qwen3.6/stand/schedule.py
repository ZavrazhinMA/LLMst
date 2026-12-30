"""Единая смета и порядок действий. Эти данные используют и Mac, и VM."""

import math
import time
from datetime import datetime

ROUTES = {"all", "core", "base", "short", "chat", "mixed", "attention", "pd", "pd-full",
          "cap", "mem", "chunk", "routing", "mtp"}
SETUP = 2400
CLOSE = 720

EFFORTS = ("off", "on")
REASON_WINDOW, REASON_TIMEOUT = 120, 60
REASON_POINT = REASON_WINDOW + REASON_TIMEOUT + 15
REASON_BUDGET = len(EFFORTS) * REASON_POINT

# Ручная серия после E. Пары (параллельность, запросов каждого типа).
MTP_LEVELS = ((1, 5), (16, 16), (64, 64))
MTP_SWITCH = 300
MTP_WINDOW, MTP_TIMEOUT = 45, 35
MTP_POINT = MTP_WINDOW + MTP_TIMEOUT + 15
MTP_BUDGET = 2 * (MTP_SWITCH + len(MTP_LEVELS) * MTP_POINT)


def measurement_time(route: str) -> int:
    """У расширенной программы три часа на аренду, у прежних программ два."""
    return (3 if route == "all" else 2) * 3600 - SETUP - CLOSE


def refine_rate(route: str, profile: str) -> bool:
    """Уточнять только частоту договоров и длинных ответов после двух общих уровней."""
    return route in {"all", "core"} and profile in {"D", "G"}


def basic_cost(step: tuple, route: str) -> int:
    """Сохранить бюджет общих точек до необязательных уточнений."""
    _, cost, action, profile = step
    if action == "rates" and refine_rate(route, profile):
        return cost * 2 // 3
    return cost


def remaining(settings: dict, route: str = "core") -> float:
    """Учитывать уже оплаченное время от Rent, деньги на пару и прочие расходы."""
    usable = SETUP + measurement_time(route)
    if settings.get("live") is not True:
        return usable
    try:
        start = datetime.fromisoformat(settings["started_at"])
    except (TypeError, ValueError) as exc:
        raise ValueError("Укажите фактическое started_at в ISO 8601 с часовым поясом") from exc
    price, extra = settings["pair_usd_hour"], settings["other_usd"]
    if start.tzinfo is None or start.timestamp() > time.time() + 2:
        raise ValueError("Нужна фактическая отметка начала аренды с часовым поясом")
    if any(type(x) not in (int, float) for x in (price, extra)):
        raise ValueError("Укажите числа pair_usd_hour и other_usd")
    if not (math.isfinite(price) and price > 0 and math.isfinite(extra) and 0 <= extra < 20):
        raise ValueError("Нужны цена пары в час и резерв на прочие расходы в долларах")
    if not settings.get("model_dir", "").startswith("/") or not settings.get("target"):
        raise ValueError("Укажите target и абсолютный model_dir на VM")
    span = min(usable + CLOSE, 3600 * (20 - extra) / price)
    return span - CLOSE - (time.time() - start.timestamp())


def allocation(settings: dict, route: str = "core") -> float:
    """Ограничить время измерений, оставляя резерв до первого старта сервера."""
    available = remaining(settings, route)
    if settings.get("live") is True:
        elapsed = time.time() - datetime.fromisoformat(settings["started_at"]).timestamp()
        available -= max(0, SETUP - elapsed)
    return min(measurement_time(route), available)


def itinerary(route: str, options: dict) -> list[tuple]:
    """Дать порядок, длительность и аргументы каждого действия до запуска программ."""
    if route not in ROUTES:
        raise ValueError(f"Известные маршруты: {sorted(ROUTES)}")
    if route in {"cap", "mem"} and (options.get("tune_profile") not in {"D", "G"} or "tune_rate" not in options):
        raise ValueError("Задайте tune_profile и tune_rate для воспроизведения симптома")
    if route == "mtp" and len(options.get("mtp_rates", [])) != 2:
        raise ValueError("Укажите две частоты G в mtp_rates")
    steps = []
    levels = [1] if route in {"pd-full", "mtp", "short"} else [1, 8, 16]
    for mode, seconds, title in (("A", 120, "одна карта"), ("C", 240, "две реплики"),
                                 ("B", 300, "TP=2"), ("E", 300, "TP=2, EP=2")):
        if route == "pd-full" and mode in {"B", "E"}:
            break
        steps.append((f"{mode} · {title}, запуск и прогрев", seconds, "switch", mode))
        tests = levels
        if mode != "A" and route == "chat":
            tests = [1, 16]
        if mode != "A" and route == "mixed":
            tests = [1]
        if route != "pd-full" or mode == "A":
            steps.append((f"{mode} · параллельность {tests}", 75 * len(tests), "concurrency", tests))
        if mode == "A":
            if route in {"cap", "mem", "chunk"}:
                g = options.get("tune_profile") == "G"
                costs = {"cap": 330 if g else 170, "mem": 780 if g else 620, "chunk": 684}
                steps.append((f"A · проверка {route} и возврат", costs[route], "tune", route))
            elif route == "mtp":
                steps.append(("A · контроль без MTP", 520, "mtp_base", None))
            continue
        if route != "pd-full":
            for profile, cost in (("D", 70), ("G", 150), ("Chat", 145), ("X", 285)):
                if profile == "G" and route == "mixed":
                    continue
                if profile == "Chat" and route not in {"all", "chat"}:
                    continue
                if profile == "X" and route not in {"all", "mixed"}:
                    continue
                count = 3 if refine_rate(route, profile) else 2
                steps.append((f"{mode} · {profile}, до {count} точек", cost * count, "rates", profile))
        if mode == "C" and route in {"pd", "pd-full"}:
            steps.append(("C · контроль разделения фаз", 250 if route == "pd" else 600, "burst", "C"))
        if mode == "C" and route == "routing":
            steps.append(("C · проверка двух политик", 182, "routing", None))
    if route == "attention":
        steps.extend([("F · DP Attention и EP", 300, "switch", "F"),
                      ("F · документы", 140, "rates", "D"), ("F · генерация", 300, "rates", "G")])
    if route in {"pd", "pd-full"}:
        steps.extend([("P · разделение фаз", 360, "switch", "P"),
                      ("P · влияние добавки документов", 250 if route == "pd" else 600, "burst", "P")])
    if route == "mtp":
        steps.append(("A · проверка MTP", 820, "mtp_end", None))
    return steps

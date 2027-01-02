"""Явный бюджет и проверки исходных параметров независимой серии на VM и Mac."""

import hashlib
import json
from pathlib import Path

from client_checks import read, require, verify
from post_clock import remaining as remaining_time

def remaining(plan: dict) -> float:
    """Вернуть оставшееся время текущей аренды."""
    return remaining_time(plan["settings"])


def rows_for(target: str, step: dict) -> list:
    """Сверить точные байты, служебный флаг и исходный SHA перед запросами."""
    raw = Path(target + ".jsonl").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == step["digest"], "Неверная контрольная сумма трассы.")
    rows = list(map(json.loads, raw.splitlines()))
    require(len(rows) == step["requests"], "Неверное количество вызовов.")
    if step["original"] != step["digest"]:
        import traffic
        stripped = list(map(json.loads, raw.splitlines()))
        require(all(r["extra"].pop("return_spec_tokens_details") is True for r in stripped), "Иные поля MTP.")
        raw_original = "".join(map(traffic.line, stripped)).encode()
        require(hashlib.sha256(raw_original).hexdigest() == step["original"], "Параметры исходной нагрузки различаются.")
    return rows


def check_point(folder: Path, step: dict) -> dict:
    """Подтвердить результаты, длительность, режим и классы входящих запросов."""
    summary = read(folder / "summary.json")
    require(summary["duration"] == step["duration"] and summary["concurrency"] == step["concurrency"]
            and summary["count"] == step["requests"], "Изменились условия опыта.")
    result = verify(folder, step["digest"], step["mode"])
    if summary["demo"]:
        return result
    calls = read(folder / "calls.json")
    full_timeout = bool(calls) and all(c["error"] == "timeout" for c in calls)
    config = read(folder / "runtime.json")
    require(config["tp_size"] == 2 and config["ep_size"] == 1 and config["random_seed"] == 312817968
            and config["enable_forward_pass_metrics"] and config["effective_max_running_requests_per_dp"] > 0,
            "Не подтверждены условия TP2.")
    require(summary["mtp"]["arm"] == step["arm"], "Не та ветвь MTP.")
    frames = read(folder / "forward-passes.json")
    require(frames and any(f["prefill"] > 0 for f in frames), "FPM не показывает подачу.")
    require(all(b["counter"] == a["counter"] + 1 and b["sequence"] == a["sequence"] + 1
                and b["seen"] >= a["seen"] for a,b in zip(frames,frames[1:])), "Потеря шагов FPM.")
    require(full_timeout or any(f["decode"] > 0 for f in frames), "Нет шагов decode.")
    require((folder / "decode.log").exists(), "Нет фрагмента журнала.")
    require(summary["delivery"]["matched"] == len(calls), "Не совпала подача.")
    if full_timeout:
        require(read(folder / "overload.json")["server_idle"] and not summary["ok"] and summary["errors"] == len(calls),
                "Все таймауты без подтверждённого освобождения сервера.")
        readings = [r for r in map(json.loads,(folder/"metrics.jsonl").read_text().splitlines()) if r.get("source")=="w0"]
        require(len(readings) >= 2 and all(r.get("values") for r in readings)
                and all(0 < b["at"] - a["at"] <= 2.5 for a,b in zip(readings,readings[1:])),
                "Неполные метрики при перегрузке.")
        result["status"] = "overload_all_timeout"
    return result

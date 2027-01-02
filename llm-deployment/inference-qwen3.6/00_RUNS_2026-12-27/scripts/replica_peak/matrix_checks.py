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
    if step["mode"] == "F":
        for kind in ("queue", "active"):
            keys = [v["key"] for k, v in summary["metrics"].items() if k.startswith(f"{kind}/w0/")]
            require(all(any(f'dp_rank="{rank}"' in k for k in keys) for rank in (0, 1)), "Нет двух рангов F.")
    if step["mode"] == "C":
        require(bool(summary["delivery"].get("replicas")), "Нет назначения запросов.")
    if step["phase"].startswith("MTP") or step["phase"] == "MIX-8192":
        frames = read(folder / "forward-passes.json")
        require(frames and any(row["decode"] > 0 for row in frames), "Не подтверждены шаги decode.")
        require(all(a["counter"] + 1 == b["counter"] and a["sequence"] + 1 == b["sequence"] for a, b in zip(frames, frames[1:])), "Потеря шагов FPM.")
        require((folder / "decode.log").exists(), "Нет фрагмента журнала.")
        meta = read(folder / "runtime.json")
        if step["phase"] == "MTP-19":
            require(meta["effective_max_running_requests_per_dp"] == 19, "Не подтверждён предел 19.")
    return result

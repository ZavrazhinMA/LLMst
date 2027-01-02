"""Проверки отдельного замера E-D8 на VM и на Mac."""

import hashlib
import json
from collections import Counter
from pathlib import Path

TRACE = "ccba250921f7d04f77562959b2f4a29a1d37c6c5f034e3a42e4f7f498bbaed23"
LABEL = "E-D8"
EF = 585
CUSHION = 90
RESERVE = EF + CUSHION + 70


def require(good: bool, why: str) -> None:
    """Отклонить несовместимый шаг."""
    if not good:
        raise RuntimeError(why)


def verify(folder: Path) -> dict:
    """Сверить потоки и расписание, включая штатные таймауты."""
    if __import__("sys").modules.get("stand.rerun_archive"):
        from stand.rerun_archive import verify_point
    else:
        from rerun_archive import verify_point
    result = verify_point(folder)
    summary = json.loads((folder / "summary.json").read_text())
    require(summary["mode"] == LABEL[0] and summary["trace_id"] == TRACE and summary["duration"] == 40, "Иная точка.")
    require(result["starts"] == result["requests"] == 320 and result["max_lag"] <= .1, "Ошибка расписания.")
    calls = json.loads((folder / "calls.json").read_text())
    require(all(c["error"] in (None, "timeout") for c in calls), "Сбой транспорта.")
    if not summary["demo"]:
        require(summary["delivery"]["received"] == 320 and summary["worker_coverage"], "Вход или покрытие воркеров.")
        if LABEL[0] == "F":
            for kind in ("queue", "active"):
                keys = [v["key"] for k, v in summary["metrics"].items() if k.startswith(f"{kind}/w0/")]
                require(all(any(f'dp_rank="{rank}"' in k for k in keys) for rank in (0, 1)), "Нет двух рангов F.")
    return result

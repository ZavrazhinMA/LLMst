"""Проверки отдельного замера F-G1.6 на VM и на Mac."""

import hashlib
import json
from collections import Counter
from pathlib import Path

TRACE = "1d45a5fda85c6ff6c50df06ef148ff35cee2aaa984d4aa6417a953cca07f7d06"
LABEL = "F-G1.6"
EF = 30
CUSHION = 90
RESERVE = EF + CUSHION + 150


def require(good: bool, why: str) -> None:
    """Отклонить несовместимый шаг."""
    if not good:
        raise RuntimeError(why)


def verify(folder: Path) -> dict:
    """Сверить замер, в том числе незавершённые потоки, с исходным расписанием."""
    raw = (folder / "trace.jsonl").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == TRACE, "Изменена трасса F-G1.6.")
    plan = {row["session_id"]: row for row in map(json.loads, raw.splitlines())}
    summary = json.loads((folder / "summary.json").read_text())
    require(summary["mode"] == "F" and summary["trace_id"] == TRACE and summary["duration"] == 40, "Иная точка.")
    require(len(plan) == summary["expected"] == summary["count"] == summary["delivery"]["matched"] == 64,
            "Не все 64 старта присутствуют.")
    require(Counter(r["_class"] for r in plan.values()) == {"text": 32, "code": 32}, "Доли групп различаются.")
    for name in ("clock.json", "gpu.csv", "metrics.jsonl"):
        require((folder / name).stat().st_size > 0, f"Пустой {name}.")
    calls = json.loads((folder / "calls.json").read_text())
    index = {call["request_id"]: call for call in calls}
    require(len(index) == len(calls) == 64 and {c["id"] for c in calls} == set(plan), "Повтор или пропуск запроса.")
    with (folder / "events.jsonl").open() as source:
        for line in source:
            event = json.loads(line)
            call = index.pop(event["request_id"])
            row = plan[event["id"]]
            require(all(call[k] == event[k] for k in ("id", "turn", "group", "planned", "start", "end", "finish", "error")),
                    "Времена или результат не совпадают.")
            require(call["turn"] == 1 and call["group"] == row["_class"]
                    and row["timestamp"] / 1000 == call["planned"] <= call["start"] <= call["end"]
                    and call["lag"] == call["start"] - call["planned"], "Ошибка расписания.")
            require(call["error"] in (None, "timeout"), "Сбой транспорта.")
            if not call["error"]:
                require(call["prompt"] == event["usage"]["prompt_tokens"] > 0
                        and call["tokens"] == event["usage"]["completion_tokens"] > 0
                        and (summary["demo"] or event.get("done")), "Неполный поток.")
    require(not index and summary["lag"] <= .1, "Ошибка подачи.")
    if not summary["demo"]:
        require(summary["delivery"]["received"] == 64 and summary["worker_coverage"], "Метрики или вход не подтверждены.")
        for kind in ("queue", "active"):
            keys = [v["key"] for k, v in summary["metrics"].items() if k.startswith(f"{kind}/w0/")]
            require(all(any(f'dp_rank="{rank}"' in k for k in keys) for rank in (0, 1)), "Нет двух рангов F.")
        if not summary["delivery"]["missing_usage"]:
            require(sum(c["prompt"] for c in calls) == 15993, "Число входных токенов отличается.")
    return dict(calls=len(calls), outcomes=dict(Counter(c["error"] or c["finish"] for c in calls)),
                max_lag=max(c["lag"] for c in calls), trace_id=TRACE)

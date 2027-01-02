"""Идентичность старых трасс и согласованность архивов на обеих сторонах."""

import hashlib
import json
from collections import Counter
from pathlib import Path

SOURCE = "cb1b55aef2c56107e4bacdfb672553a3620b8c4f05552e387be94c869cddfd8f"
WARM = "25278252209b363528a47498d711018155f897ff5bf3e4b77c6af70f8553262d"
TRACES = {
    "B-N1": "0fe80eb01915bbc306582916e5eff7a6e7c687389e532e66babd9ee08cb4c911",
    "B-N8": "0c9e07da2f82f78438b708bfaf9a77da21bcce6148cf225451440c938608efb8",
    "B-N16": "2c138020cbb6395516f2bc1b39287ba330ffec7a77ca48bcfc2d2045c0120ecf",
    "B-D-1": "36c63347141e5336a04b8ac238013a2bcf764f9e9f16bcb54763342e853886c2",
    "B-D-8": "ccba250921f7d04f77562959b2f4a29a1d37c6c5f034e3a42e4f7f498bbaed23",
    "B-G-1.6": "1d45a5fda85c6ff6c50df06ef148ff35cee2aaa984d4aa6417a953cca07f7d06",
    "B-D6": "77d8a98a1b0c97dff18f9990334e25f39c97197f02e1d03c8a5cf30532965178",
}
MIXED = 889
CLOSE = 30
CHAIN = 112 + 3 * 75 + 2 * 70
STEPS = {"B": 195 + 30 + CHAIN + 210, "history": CHAIN + 210, "G": 150 + 30, "D6": 70 + 30}
LABELS = list(TRACES)


def read(path: Path):
    """Получить один полный файл JSON."""
    return json.loads(path.read_text())


def require(good: bool, why: str) -> None:
    """Прервать неподтверждённое действие."""
    if not good:
        raise RuntimeError(why)


def verify(folder: Path) -> dict:
    """Проверить все обращения, включая таймауты, исходные времена и недостающие usage."""
    label = folder.name
    raw = (folder / "trace.jsonl").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == TRACES[label], f"{label} · иная трасса.")
    summary = read(folder / "summary.json")
    require(summary["trace_id"] == TRACES[label] and summary["mode"] == "B", "Иной запуск.")
    rows = {r["session_id"]: r for r in map(json.loads, raw.splitlines())}
    calls = read(folder / "calls.json")
    index = {call["request_id"]: call for call in calls}
    require(len(index) == len(calls) == len(rows) == summary["expected"] == summary["count"], "Число вызовов.")
    require({c["id"] for c in calls} == set(rows), "Не все вызовы получены.")
    for name in ("clock.json", "gpu.csv", "metrics.jsonl"):
        require((folder / name).stat().st_size > 0, f"Пустой {name}.")
    with (folder / "events.jsonl").open() as source:
        for line in source:
            event = json.loads(line)
            call = index.pop(event["request_id"])
            row = rows[call["id"]]
            require(all(call[k] == event[k] for k in ("id", "turn", "group", "planned", "start", "end", "finish", "error")),
                    "Времена или результат не совпадают.")
            require(call["turn"] == 1 and call["group"] == row["_class"]
                    and ("-N" in label or call["planned"] == row["timestamp"] / 1000)
                    and 0 <= call["planned"] <= call["start"] <= call["end"]
                    and call["lag"] == call["start"] - call["planned"] <= .1, "Ошибка расписания.")
            require(call["error"] in (None, "timeout"), "Сбой транспорта.")
            if not call["error"]:
                require(call["prompt"] == event["usage"]["prompt_tokens"] > 0
                        and call["tokens"] == event["usage"]["completion_tokens"] > 0
                        and (summary["demo"] or event.get("done")), "Неполный поток.")
    require(not index, "Потерянные события.")
    missing = sum(not c["prompt"] or not c["tokens"] for c in calls)
    require(missing == summary["delivery"]["missing_usage"], "Не сходится число usage.")
    if not summary["demo"]:
        require(summary["delivery"]["received"] == len(rows), "Роутер не подтвердил запросы.")
        if "-N" not in label:
            require(summary["worker_coverage"], "Не полные метрики.")
        expected = {"B-D-8": 1466697, "B-G-1.6": 15993}.get(label)
        if expected and not missing:
            require(sum(c["prompt"] for c in calls) == expected, "Иная длина входа.")
    return dict(calls=len(calls), outcomes=dict(Counter(c["error"] or c["finish"] for c in calls)),
                missing_usage=missing, max_lag=max(c["lag"] for c in calls), trace_id=TRACES[label])

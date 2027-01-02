"""Полные клиентские трассы с исходными параметрами 26 декабря."""

import hashlib
import json
from collections import Counter
from pathlib import Path

SOURCE = "cb1b55aef2c56107e4bacdfb672553a3620b8c4f05552e387be94c869cddfd8f"
DELAY = 889 + 30
B = {"B-N32": 75, "B-G-0.2": 150, "B-G-0.6": 150, "B-Chat-0.5": 145, "B-Chat-1": 145, "B-X-1": 285}
DIGESTS = {
    "B-N32": "40a3fa1581174870557cc936ea8fc8b404aa0b3eca6c4b40b2a9de0e52277c59",
    "B-G-0.2": "54aae9a2ff4d5ff6f390a17e6d10ebc8081aa3eaa4ea1381aa53e8894e12576e",
    "B-G-0.6": "affa70a2f3ed02cbf0751121dadef4b2583e5c1814103142b4539860e2d96cde",
    "B-Chat-0.5": "b97681fd8065819373044c5f30301a60c5f985de77d2b65924538a46236de555",
    "B-Chat-1": "8cf75b47d08b272aacb045893bc590f555691729b6a2cd9701cf0aad342a6fcd",
    "B-X-1": "f939d1f11b560a4cfd74c4f8383ab19d7336808e662c7d1bf5c89ca069ed06bf",
}


def read(path: Path):
    """Получить один полный файл JSON."""
    return json.loads(path.read_text())


def require(good: bool, why: str) -> None:
    """Прервать неподтверждённое действие."""
    if not good:
        raise RuntimeError(why)


def verify(folder: Path, digest: str = "", mode: str = "") -> dict:
    """Сверить план, вызовы, ответы, счетчики и время старта каждого зависимого хода."""
    label = folder.name
    raw = (folder / "trace.jsonl").read_bytes()
    expected = digest or DIGESTS[label]
    require(hashlib.sha256(raw).hexdigest() == expected, f"{label} · иная трасса.")
    summary = read(folder / "summary.json")
    require(summary["trace_id"] == expected and summary["mode"] == (mode or "B"), "Иной запуск.")
    rows = {(r["session_id"], 2 if "delay" in r else 1): r for r in map(json.loads, raw.splitlines())}
    calls = read(folder / "calls.json")
    index = {call["request_id"]: call for call in calls}
    require(len(index) == len(calls) == len(rows) == summary["expected"] == summary["count"], "Число вызовов.")
    require({(c["id"], c["turn"]) for c in calls} == set(rows), "Не все вызовы получены.")
    initial = {c["id"]: c["end"] for c in calls if c["turn"] == 1}
    for name in ("clock.json", "gpu.csv", "metrics.jsonl"):
        require((folder / name).stat().st_size > 0, f"Пустой {name}.")
    with (folder / "events.jsonl").open() as source:
        for line in source:
            event = json.loads(line)
            call = index.pop(event["request_id"])
            row = rows[call["id"], call["turn"]]
            require(all(call[k] == event[k] for k in ("id", "turn", "group", "planned", "start", "end", "finish", "error")),
                    "Времена или результат не совпадают.")
            if not summary["concurrency"]:
                start = initial[call["id"]] + row["delay"] / 1000 if "delay" in row else row["timestamp"] / 1000
                require(call["planned"] == start, "Изменился план старта запроса.")
            require(call["group"] == row["_class"] and 0 <= call["planned"] <= call["start"] <= call["end"]
                    and call["lag"] == call["start"] - call["planned"], "Ошибка расписания.")
            require(call["error"] in (None, "timeout"), "Сбой транспорта.")
            if not call["error"]:
                require(call["prompt"] == event["usage"]["prompt_tokens"] > 0
                        and call["tokens"] == event["usage"]["completion_tokens"] > 0
                        and (summary["demo"] or event.get("done")), "Неполный поток.")
    require(not index and summary["lag"] is not None and summary["lag"] <= .1, "Потерянные события или отставание.")
    missing = sum(not c["prompt"] or not c["tokens"] for c in calls)
    require(missing == summary["delivery"]["missing_usage"], "Не сходится число usage.")
    if not summary["demo"]:
        require(summary["delivery"]["received"] == len(rows), "Роутер не подтвердил запросы.")
        if not summary["concurrency"] and summary["duration"] >= 15:
            require(summary["worker_coverage"], "Не полные метрики.")
    return dict(calls=len(calls), outcomes=dict(Counter(c["error"] or c["finish"] for c in calls)),
                missing_usage=missing, max_lag=max(c["lag"] for c in calls), trace_id=expected)

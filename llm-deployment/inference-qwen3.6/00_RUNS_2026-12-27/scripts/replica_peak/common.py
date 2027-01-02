"""Полные клиентские трассы с исходными параметрами 26 декабря."""

import hashlib
import json
from collections import Counter
from pathlib import Path

SOURCE = "cb1b55aef2c56107e4bacdfb672553a3620b8c4f05552e387be94c869cddfd8f"
DELAY = 90
DIGESTS = {'C-D12': '40ed6f21a12ca3460e84117f39c585ace5094b412c005447800c90b19fd04aaa', 'C-D12-120': 'e80d04739a20228eaef59414ec669eccd3eb2af3d336f7638f9ce2cca26702f9', 'C-D10': 'ff17a33ee9f08bb944f11596c815034ae2f3fa11d6fb1ae18e63215369202732', 'C-D10-120': '10be5a8f6caca6d7ff18b0116063dfddeff4946d8f8697bbd15316f5ff4e9821', 'C-D16': '23875d1bfb3370b92de6ca29d179051edd548f5a93e31c6ddea3a469cc3bd374', 'C-D16-120': 'd5601df151681750fe921870b2399dff305596972c6906006dbe014df2ee6a19'}
B = {key:150 if key.endswith("-120") else 70 for key in DIGESTS}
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
    require(summary["trace_id"] == expected and summary["mode"] == (mode or "C"), "Иной запуск.")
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
        if not summary["concurrency"]:
            require(summary["worker_coverage"], "Не полные метрики.")
    return dict(calls=len(calls), outcomes=dict(Counter(c["error"] or c["finish"] for c in calls)),
                missing_usage=missing, max_lag=max(c["lag"] for c in calls), trace_id=expected)

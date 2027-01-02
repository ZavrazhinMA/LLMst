"""Одна шкала монотонного времени для клиентских фрагментов и приёма FPM на той же VM."""

import hashlib
import json
from pathlib import Path
from statistics import median

WITH_D = "a76aff376290b4d8b1bf2f90598de40a369a592295402e6862e17a858917b440"
WITHOUT_D = "14f263373bbcd47a45a07af895fb69b41561286c8a450dc1088de1726cd6cf33"
SEED = 312817968
FRACTION = 0.7675554687499999
STEPS = {"OFF": 255, "OFF-D": 51, "OFF-bg": 51, "OFF-D-r2": 51}
CLOSE = 30
PAUSE = 30


def require(good: bool, why: str) -> None:
    """Прервать невалидное измерение."""
    if not good:
        raise RuntimeError(why)


def budget(index: int) -> int:
    """Оставить время на каждую предстоящую ручную паузу и собственное завершение."""
    costs = list(STEPS.values())[index:]
    return sum(costs) + PAUSE * max(0, len(costs) - 1) + CLOSE


def check_trace(data: bytes, added: bool) -> list[dict]:
    """Проверить побайтное соответствие исходному окну 08b."""
    require(hashlib.sha256(data).hexdigest() == (WITH_D if added else WITHOUT_D), "Иные входы.")
    return [json.loads(line) for line in data.splitlines()]


def read(path: Path):
    """Получить один полный файл JSON."""
    return json.loads(path.read_text())


def gaps(times: list[float], start: float, end: float) -> dict:
    """Включить полные промежутки, касающиеся одинакового окна обеих сторон."""
    values = [1000 * (b - a) for a, b in zip(times, times[1:]) if b >= start and a < end]
    return dict(max_ms=round(max(values), 3) if values else None,
                above={str(n): sum(v > n for v in values) for n in (50, 100, 200)})


def verify(folder: Path) -> dict:
    """Проверить задания и проходы, сохранить паузы на полном окне и задержки по фазам."""
    mode, kind = folder.name.removesuffix("-r2").split("-")
    added = kind == "D"
    rows = check_trace((folder / "trace.jsonl").read_bytes(), added)
    n = len(rows)
    summary = read(folder / "summary.json")
    clock = read(folder / "clock.json")
    require(summary["trace_id"] == (WITH_D if added else WITHOUT_D) and summary["mode"] == "A", "Схема или трасса.")
    require(summary["delivery"]["matched"] == summary["count"] == summary["expected"] == n
            and not summary["errors"] and summary["lag"] <= .1, "Неполная подача.")
    if not summary["demo"]:
        require(summary["delivery"]["received"] == n, "Роутер не подтвердил все вызовы.")
    for name in ("gpu.csv", "metrics.jsonl"):
        require((folder / name).stat().st_size > 0, f"Пустой {name}.")
    events = [json.loads(line) for line in (folder / "events.jsonl").read_text().splitlines()]
    calls = read(folder / "calls.json")
    by_id = {e["id"]: e for e in events}
    requests = {c["request_id"]: c for c in calls}
    require(len(by_id) == len(events) == len(calls) == len(requests) == n, "Ошибка идентификаторов.")
    for row in rows:
        event = by_id[row["session_id"]]
        call = requests.pop(event["request_id"])
        require(event["done"] and not event["error"] and call["cached"] == 0
                and event["finish"] in ("stop", "length") and call["tokens"] > 0
                and call["prompt"] == event["usage"]["prompt_tokens"]
                and call["tokens"] == event["usage"]["completion_tokens"]
                and call["group"] == row["_class"] and call["turn"] == 1
                and call["planned"] == row["timestamp"] / 1000 <= call["start"] <= call["end"]
                and all(event[k] == call[k] for k in ("id", "turn", "start", "end", "finish", "planned", "group")),
                "Изменились старты, usage, кэш или результаты.")
    texts = [e for e in events if e["group"] == "text"]
    require(len(texts) == 16 and sum(e["usage"]["prompt_tokens"] for e in texts) == 3242, "Иной фон.")
    doc = next((e for e in events if e["group"] == "D"), None)
    if added:
        require(doc and doc["times"] and doc["usage"]["prompt_tokens"] == 8000, "Договор не подтверждён.")
    t0 = doc["start"] if added else .550
    t1 = doc["times"][0] if added else None
    require(all(e["times"] and e["times"][0] < t0 and e["times"][-1] > max(t0 + 1, t1 or 0) for e in texts),
            "Нет 16 потоков на всём окне от якоря.")
    intervals = {e["id"]: gaps(e["times"], t0, t0 + 1) for e in texts}
    frames = read(folder / "forward-passes.json")
    require(frames and all(b["counter"] == a["counter"] + 1 and b["sequence"] == a["sequence"] + 1
                           and b["seen"] >= a["seen"] for a, b in zip(frames, frames[1:])), "Пропуск в FPM.")
    prefill = [p for p in frames if p["prefill"] > 0]
    require(sum(p["prefill"] for p in prefill) == 3242 + 8000 * added, "Иная сумма prefill.")
    observed = {}
    if added:
        batches = read(folder / "prefill-log.json")
        require(batches and sum(b["prefill"] for b in batches) == 8000, "В журнале нет всех частей D.")
        steps = prefill[-len(batches):]
        chunks = [p["prefill"] for p in steps]
        require(chunks == [b["prefill"] for b in batches] and all(0 < n <= 2048 for n in chunks)
                and all(p["requests"] == 1 and p["dp"] == 0 for p in steps)
                and all(not b["cached"] and b["running"] == 16 and b["requests"] == 1
                        and b["pending"] == 8000 - sum(chunks[:i+1]) for i,b in enumerate(batches)),
                "Состав шагов D не подтверждён серверными журналами.")
        interleaved = [f for f in frames if steps[0]["counter"] < f["counter"] < steps[-1]["counter"]
                       and not f["prefill"] and f["decode"] > 0]
        base = clock["monotonic"]
        observed = dict(first_text_s=t1, ttft_ms=round((t1 - t0) * 1000, 3),
                        correct=next(c["correct"] for c in calls if c["group"] == "D"),
                        fpm_seen_after_D_ms=[round((p["seen"] - base - t0) * 1000, 3) for p in steps],
                        fpm_forward_ms=[round(1000 * p["wall_time"], 3) for p in steps],
                        decode_counts=[p["decode"] for p in steps], prefill_counts=chunks,
                        decode_matches_mode=all(p["decode"] == (16 if mode == "ON" else 0) for p in steps),
                        interleaved_decode_steps=len(interleaved),
                        gaps_until_first_text={e["id"]: gaps(e["times"], t0, t1) for e in texts})
    return dict(active=len(texts), anchor_s=t0, duration_s=1, document=observed, visible_gaps=intervals,
                median_max_ms=median(v["max_ms"] for v in intervals.values()),
                above={str(n): sum(v["above"][str(n)] for v in intervals.values()) for n in (50, 100, 200)})

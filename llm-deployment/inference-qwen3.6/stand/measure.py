"""Короткие наблюдения в процессе аренды. Итоги по заданиям отделены от сетевых ошибок."""

import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from traffic import dump


def percentile(values: list[float], q: float = .95) -> float | None:
    """Выбрать наблюдаемое значение по ближайшему рангу."""
    return round(sorted(values)[math.ceil(len(values) * q) - 1], 4) if values else None


def assess(event: dict, effort: str | None = None) -> dict:
    """Измерить видимый текст и сроки одного вызова, не приравнивая HTTP 200 к успеху."""
    group = event["group"]
    start, end = event["start"], event["end"]
    base = event["planned"] if event.get("scheduled", True) else start
    visible = event["times"]
    ttft = visible[0] - base if visible else None
    gap = max(b - a for a, b in zip(visible, visible[1:] + [end])) if visible else None
    tokens = event["usage"].get("completion_tokens") or 0
    tpot = (visible[-1] - visible[0]) * 1000 / (tokens - 1) if not effort and tokens > 1 and len(visible) > 1 else None
    through_end = (end - visible[0]) * 1000 / (tokens - 1) if tpot is not None else None
    allowed = effort == "on" or not event.get("reasoning")
    complete = not event["error"] and event["finish"] == "stop" and bool(visible) and allowed
    timely = bool(complete)
    correct = None
    if group == "D":
        timely &= end - base <= 10
        if event.get("expected") is not None:
            try:
                correct = json.loads(event["text"]) == event["expected"]
            except ValueError:
                correct = False
    elif group in {"Chat", "N"}:
        timely = timely and ttft <= 2 and gap <= 1 and end - base <= 30
    elif group in ("text", "code"):
        timely = timely and ttft <= 3 and tpot is not None and tpot <= 50 and end - base <= 90
    return dict(id=event["id"], request_id=event.get("request_id"), turn=event["turn"], group=group, start=start, end=end, ttft=ttft, gap=gap,
                planned=event["planned"], e2e=end - base, wire_e2e=end - start,
                wire_first=visible[0] - start if visible else None, lag=start - event["planned"], tpot_ms=tpot, tokens=tokens,
                prompt=event["usage"].get("prompt_tokens"), error=event["error"], correct=correct,
                through_end_ms=through_end, finish=event["finish"], reasoning=bool(event.get("reasoning")),
                complete=bool(complete), timely=bool(timely), burst=event.get("burst", False),
                cached=(event["usage"].get("prompt_tokens_details") or {}).get("cached_tokens"))


def readings(folder: Path) -> dict:
    """Разделить процессы и ранги. Не складывать два представления одной очереди."""
    series = defaultdict(list)
    clock = folder / "clock.json"
    info = json.loads(clock.read_text()) if clock.exists() else {}
    shift = info.get("monotonic", 0) - info.get("baseline", 0)
    file = folder / "metrics.jsonl"
    first_keys, final_keys = {}, {}
    if file.exists():
        for raw in file.open():
            sample = json.loads(raw)
            seen_keys = set(sample.get("values", {}))
            first_keys.setdefault(sample["source"], seen_keys)
            if sample.get("final"):
                final_keys[sample["source"]] = seen_keys
            for key, value in sample.get("values", {}).items():
                name = key.split("{")[0]
                if name in {"sgl_router_requests_total", "sgl_router_responses_total",
                            "sgl_router_worker_requests_total", "sgl_router_stream_outcome_total",
                            "sglang:num_requests_total"}:
                    metric = name.replace("sglang:", "sglang_")
                    series[(metric, sample["source"], key)].append([round(max(0, sample["at"] - shift), 3), value])
                    continue
                metric = {"sglang:num_queue_reqs": "queue", "sglang:num_running_reqs": "active",
                          "sglang:token_usage": "kv", "sglang:cache_hit_rate": "hits", "sglang:mamba_usage": "mamba",
                          "sglang:num_retracted_requests_total": "retract", "sglang:num_retracted_reqs": "retract_now",
                          "sglang:num_prefill_bootstrap_queue_reqs": "bootstrap",
                          "sglang:num_prefill_inflight_queue_reqs": "inflight",
                          "sglang:num_decode_prealloc_queue_reqs": "prealloc",
                          "sglang:num_decode_transfer_queue_reqs": "transfer",
                          "sglang:num_decode_host_receive_queue_reqs": "receive",
                          "sglang:kv_available_tokens": "kv_free", "sglang:mamba_available_tokens": "gdn_free"}.get(name)
                if name.startswith("sglang:") and ("transfer" in name or "dp_attention_" in name) and name.endswith(("_total", "_sum", "_count")):
                    metric = name.split(":")[1]
                if metric:
                    series[(metric, sample["source"], key)].append([round(max(0, sample["at"] - shift), 3), value])
    gpu = folder / "gpu.csv"
    if gpu.exists():
        ticks = Counter()
        for row in csv.reader(gpu.read_text().splitlines(), skipinitialspace=True):
            if len(row) != 7 or not row[1].startswith("GPU-"):
                continue
            uid = row[1]
            for metric, raw in zip(("gpu", "vram_used", "vram_free", "temp", "power"), row[2:]):
                try:
                    value = float(raw)
                except ValueError:
                    continue
                series[metric, uid[-6:], uid].append([ticks[uid], value])
            ticks[uid] += 1
    result = {}
    seen = Counter()
    for (metric, source, key), data in sorted(series.items()):
        index = seen[metric, source]
        seen[metric, source] += 1
        result[f"{metric}/{source}/{index}"] = {"key": key, "data": data}
    # Счётчики остаются раздельными по процессам и меткам.
    for key, row in result.items():
        name = key.split("/")[0]
        if name == "retract" or name.endswith(("_total", "_sum", "_count")):
            values = [value for _, value in row["data"]]
            source = key.split("/")[1]
            endpoints = first_keys.get(source, set()) & final_keys.get(source, set())
            valid = row["key"] in endpoints and len(values) >= 2 and values == sorted(values)
            row["delta"] = values[-1] - values[0] if valid else None
    return result


def delivery(rows: list[dict], events: list[dict], metrics: dict) -> dict:
    """Сверить каждый ход с планом и число HTTP-запросов с независимым счётчиком роутера."""
    plan = Counter((row["session_id"], row["_class"], 2 if "delay" in row else 1) for row in rows)
    actual = Counter((e["id"], e["group"], e["turn"]) for e in events)
    matched = sum((plan & actual).values())
    counters = [item["delta"] for name, item in metrics.items()
                if name.startswith("sgl_router_requests_total/router/") and 'route="/v1/chat/completions"' in item["key"]
                and 'method="POST"' in item["key"]]
    received = counters[0] if len(counters) == 1 else None
    targets = {row["session_id"]: row["_target_input"] for row in rows if "_target_input" in row}
    outside = sum(1 for e in events if e["id"] in targets and e["prompt"]
                  and abs(e["prompt"] - targets[e["id"]]) > .1 * targets[e["id"]])
    return dict(matched=matched, received=received, outside=outside,
                max_lag=max((e["lag"] for e in events), default=None),
                missing_usage=sum(not e["prompt"] or not e["tokens"] for e in events),
                length=sum(e["finish"] == "length" for e in events), reasoning=sum(e["reasoning"] for e in events))


def occupancy(flow: list[tuple], concurrency: int) -> dict:
    """Измерить удержание уровня между первым достижением N и последним стартом."""
    active, full_time, exits = 0, 0., 0
    first = previous = None
    last = max((t for t, delta in flow if delta > 0), default=0.)
    for t, change in sorted(flow):
        if t > last:
            break
        if first is not None:
            if active >= math.ceil(.8 * concurrency):
                full_time += t - previous
            exits += int(change < 0)
        active += change
        if active == concurrency and first is None:
            first = t
        previous = t
    span = last - first if first is not None else 0
    fraction = round(full_time / span, 4) if span else 0.
    return dict(span=span, fraction=fraction, exits=exits, held=fraction >= .8 and exits >= 2 * concurrency)


def reasoning_details(rows: list[dict], events: list[dict], effort: str) -> dict:
    """Сопоставить время по ID, проверяя идентичность входов за исключением уровня рассуждений."""
    calls = {e["id"]: e for e in events}
    normalized, cases = [], []
    for row in rows:
        extra = dict(row["extra"])
        if extra.pop("chat_template_kwargs") != {"enable_thinking": effort == "on"}:
            raise ValueError("Разные уровни рассуждений внутри одного замера")
        normalized.append(dict(row, extra=extra))
        call = calls.get(row["session_id"], {})
        cases.append(dict(id=row["session_id"], question=row["messages"][0]["content"],
                          complete=call.get("complete", False), reasoning=call.get("reasoning", False),
                          ttft=call.get("wire_first"), e2e=call.get("wire_e2e"), finish=call.get("finish"),
                          error=call.get("error")))
    digest = hashlib.sha256(json.dumps(normalized, sort_keys=True).encode()).hexdigest()
    return dict(effort=effort, input_id=digest, cases=cases)


def summarize(folder: Path, rows: list[dict], duration: float, concurrency: int) -> dict:
    """Сверить весь план, реальные старты, нагрузки и классы, сохранить временные ряды."""
    records = folder / "events.jsonl"
    effort = None
    if rows and rows[0].get("_reason_case"):
        effort = "on" if rows[0]["extra"]["chat_template_kwargs"]["enable_thinking"] else "off"
    events, tracks, peak_gaps, crossing = [], {}, [], []
    if records.exists():
        with records.open() as stream:
            for raw in stream:
                item = json.loads(raw)
                e = assess(item, effort)
                events.append(e)
                if e["group"] != "Chat" or not item["times"] or e["error"]:
                    continue
                times = item["times"]
                key = f'{e["id"]} / {e["turn"]}'
                if "-chunk-" in folder.name:
                    tracks[key] = times
                if times[0] < 20 < times[-1]:
                    crossing.append(key)
                if times[0] < 40 and times[-1] > 20:
                    intervals = [(b - a, a, b) for a, b in zip(times, times[1:] + [e["end"]]) if b > 20 and a < 40]
                    if intervals:
                        gap, a, b = max(intervals)
                        peak_gaps.append([key, a, b, gap])
    events.sort(key=lambda e: e["start"])
    dump(folder / "calls.json", events)
    calls = defaultdict(list)
    planned = Counter(row["session_id"] for row in rows)
    first = {row["session_id"]: row for row in rows if "delay" not in row}
    for e in events:
        calls[e["id"]].append(e)
    end = max([duration if not concurrency else 0., .001] + [e["end"] for e in events])
    groups = {}
    for group in sorted({row["_class"] for row in rows}):
        ids = [sid for sid, row in first.items() if row["_class"] == group]
        batch = [e for e in events if e["group"] == group]
        good = [sid for sid in ids if len(calls[sid]) == planned[sid] and all(e["timely"] for e in calls[sid])]
        errors = sum(bool(e["error"]) for e in batch)
        verified = [sid for sid in good if all(e["correct"] is True for e in calls[sid])]
        judged = sum(e["correct"] is not None for e in batch)
        sensitive = sum(e["timely"] and e["through_end_ms"] is not None and e["through_end_ms"] > 50
                        for e in batch if group in {"code", "text"})
        groups[group] = dict(median_tokens=median([e["tokens"] for e in batch]) if batch else 0,
                             sensitive=sensitive,
                             tasks=len(ids), sent=len(batch), errors=errors, timely=len(good), judged=judged, verified_per_min=round(60 * len(verified) / end, 2) if judged else None,
                             verified=len(verified), per_min=round(60 * len(good) / end, 2),
                             ok=len(good) >= .95 * len(ids) and errors <= .01 * len(batch),
                             **{key: percentile([e[key] for e in batch if e[key] is not None])
                                for key in ("ttft", "wire_first", "gap", "tpot_ms", "through_end_ms", "e2e", "wire_e2e", "lag", "tokens", "prompt", "cached")})
    metrics = readings(folder)
    audit = delivery(rows, events, metrics)
    arrivals, departures = Counter(), Counter()
    plan_counts = Counter(int(row["timestamp"] / 1000) for row in rows if "timestamp" in row)
    plan_counts.update(int(e["planned"]) for e in events if e["turn"] == 2)
    flow = []
    for e in events:
        arrivals[int(e["start"])] += 1
        departures[int(e["end"])] += 1
        flow.extend([(e["start"], 1), (e["end"], -1)])
    inflight, peak = 0, 0
    for _, change in sorted(flow):
        inflight += change
        peak = max(peak, inflight)
    pending = 0
    timeline = []
    for sec in range(int(end) + 1):
        pending += arrivals[sec] - departures[sec]
        timeline.append([sec, arrivals[sec], departures[sec], pending, plan_counts[sec]])
    pending_keys = [v["data"] for k, v in metrics.items() if k.startswith("queue/")]
    running = [y for k, v in metrics.items() if k.startswith("active/") for _, y in v["data"]]
    notes = []
    if audit["matched"] != len(events):
        notes.append("Идентификаторы, классы или номера ходов расходятся с планом")
    if audit["received"] is not None and audit["received"] != len(events):
        notes.append("Число запросов на входе роутера отличается от числа попыток клиента")
    if audit["outside"]:
        notes.append("Длина входа D вышла за допуск 10%. Сравнить фактические длины")
    if audit["missing_usage"]:
        notes.append("Есть вызовы без подтверждённых длин входа или выхода")
    if effort == "on":
        if audit["length"]:
            notes.append(f'Достигнут лимит токенов в {audit["length"]} ответах')
    elif audit["reasoning"] or audit["length"]:
        notes.append(f'Скрытые рассуждения в {audit["reasoning"]} вызовах, лимит длины в {audit["length"]}')
    if any(g["sensitive"] for g in groups.values()):
        notes.append("Есть ответы G, у которых учёт времени закрытия меняет прохождение порога 50 мс")
    if not pending_keys or not running:
        notes.append("Нет полного набора метрик очереди и активных запросов")
    if len(events) < len(rows):
        notes.append(f"Не отправлено {len(rows) - len(events)} из {len(rows)} вызовов")
    lag = percentile([e["lag"] for e in events])
    late = lag is None or lag > .1
    if late:
        notes.append("Клиент опаздывает, предел сервера не установлен")
    saturation = occupancy(flow, concurrency) if concurrency else {}
    if concurrency > 1 and not saturation["held"]:
        notes.append("Уровень N не удержан достаточно долго для сравнения")
    if concurrency and peak < concurrency:
        notes.append(f"Нужная параллельность {concurrency} не достигнута")
    if any(e["correct"] is False for e in events):
        notes.append("Есть ответы D с расхождением по эталону. Проверить цитату и дату")
    if not any(row.get("_mtp_mix") for row in rows) and any(
        e["group"] in {"code", "text"} and e["tokens"] < 768 for e in events
    ):
        notes.append("Есть ответы G короче 768 токенов, проверьте распределение длин")
    rising = False
    for series in pending_keys:
        chunks = [[y for x, y in series if i * duration / 3 <= x < (i + 1) * duration / 3] for i in range(3)]
        if not concurrency and all(len(part) >= 3 for part in chunks):
            a, b, c = map(median, chunks)
            rising |= a < b < c
    if rising:
        notes.append("Медианы очереди растут в трёх частях подачи. Проверить заполнение и хвост")
    ok = len(events) == len(rows) and not late and peak >= concurrency and all(g["ok"] for g in groups.values())
    panels = {}
    for e in events:
        name = "Chat-" + str(e["turn"]) if e["group"] == "Chat" else e["group"]
        if e["burst"]:
            name = "D+"
        for key in ("ttft", "wire_first", "e2e", "wire_e2e", "gap", "tpot_ms", "prompt", "tokens", "cached", "lag"):
            if e[key] is not None:
                panels.setdefault(key, {}).setdefault(name, []).append([round(e["start"], 3), round(e[key], 4)])
    burst_stats = {}
    if any(row.get("_burst") for row in rows):
        for burst in (False, True):
            recs = [e for e in events if e["group"] == "D" and bool(e["burst"]) == burst]
            burst_stats["D+" if burst else "D"] = {
                "plan": sum(row["_class"] == "D" and row.get("_burst", False) == burst for row in rows),
                "accepted": sum(e["timely"] and e["correct"] is True for e in recs),
                "e2e_p95": percentile([e["e2e"] for e in recs]),
            }
    overlap = {e["group"] for e in events if e["ttft"] is not None and
               e["planned"] + e["ttft"] < 40 and e["end"] > 20}
    details = {"reasoning": reasoning_details(rows, events, effort)} if effort else {}
    return dict(label=folder.name, overlap=sorted(overlap), panels=panels, tracks=tracks, peak_gaps=peak_gaps, crossing=crossing,
                burst_stats=burst_stats, peak_gap=percentile([entry[3] for entry in peak_gaps]), count=len(events), expected=len(rows), errors=sum(bool(e["error"]) for e in events),
                ok=ok, rising=rising, peak_running=int(max(running)) if running else None,
                peak_client=peak, saturation=saturation, lag=lag, seconds=round(end, 3), duration=duration, concurrency=concurrency,
                output_tps=round(sum(e["tokens"] for e in events) / end, 2), groups=groups,
                metrics=metrics, timeline=timeline, notes=notes, delivery=audit, **details)

"""Дополнительные парные проверки на A и C."""

import json
import re
from collections import Counter, defaultdict
from copy import deepcopy
from math import isclose, isfinite
from pathlib import Path
from statistics import median
from typing import Any

import corpus
import load
from measure import percentile
from traffic import dump

MTP_FLAGS = (
    "--speculative-algorithm", "NEXTN", "--speculative-num-steps", "3",
    "--speculative-eagle-topk", "1", "--speculative-num-draft-tokens", "4",
    "--linear-attn-verify-backend", "triton",
)


def mtp_flags(r: Any) -> tuple[str, ...]:
    """Использовать встроенный MTP из того же снимка Qwen3.6."""
    if r.demo:
        return MTP_FLAGS
    return (*MTP_FLAGS, "--speculative-draft-model-path", r.settings["model_dir"])


def _note(r: Any, event: str, **fields: Any) -> None:
    """Сохраняет решения и проверенные параметры без секретов из server_info."""
    with (r.root / "options.jsonl").open("a", encoding="utf-8") as file:
        print(json.dumps({"event": event, **fields}, ensure_ascii=False), file=file)


def _state(r: Any) -> dict:
    """Читает параметры единственного планировщика на A."""
    info = r.info()
    states = info.get("internal_states", [])
    if len(states) != 1 or not isinstance(states[0], dict):
        raise RuntimeError("Нужен /server_info с одним internal_states на A")
    return {**info, **states[0]}


def _rate(value: float) -> float:
    """Проверяет частоту до построения расписания."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or value <= 0:
        raise ValueError("Нужна положительная конечная частота")
    return float(value)


def _usable(result: dict) -> bool:
    """Сохраняет медленные ответы как наблюдение, прерывает пару при срыве подачи."""
    lag = result.get("lag", 0)
    return (
        not result.get("errors") and result.get("count") == result.get("expected", result.get("count"))
        and lag is not None and lag <= 0.1
    )


def _workers(folder: Path) -> dict[str, set[str]]:
    """Читает только подтверждённые связки ID и адреса из событий http_request."""
    routes = defaultdict(set)
    for path in folder.glob("*-C/router.log"):
        with path.open(encoding="utf-8", errors="replace") as log:
            for line in log:
                if "http_request" not in line:
                    continue
                clean = re.sub(r"\x1b\[[\d;]*m", "", line)
                pairs = re.findall(r'(?<!\w)"?(request_id|worker)"?\s*[:=]\s*"?([^"\s,}]+)', clean)
                fields = dict(pairs)
                if fields.get("request_id") and fields.get("worker") not in {None, "-", "null", "None"}:
                    routes[fields["request_id"]].add(fields["worker"])
    return routes


def replica_counts(folder: Path, urls: dict[str, str]) -> dict[str, dict[str, int]]:
    """Сопоставить вызовы C с журналом роутера, не угадывая адрес по чётности номера."""
    routes = _workers(folder.parent / "servers")
    slots = {urls[key]: key for key in ("w0", "w1")}
    counts = defaultdict(Counter)
    for event in json.loads((folder / "calls.json").read_text()):
        targets = routes.get(event.get("request_id"), set())
        slot = slots.get(next(iter(targets))) if len(targets) == 1 else None
        counts[event["group"]][slot or "unknown"] += 1
    return dict(counts)


def _routing_details(folder: Path, events: list[dict], rows: list[dict]) -> dict:
    """Разделяет локальные повторы и фактические попадания в кэш."""
    routes = _workers(folder.parent / "servers")
    docs = {row["session_id"]: row["session_id"].rsplit("-", 1)[0] for row in rows}
    sizes = Counter(docs.values())
    counts = Counter()
    labels = {}
    for sid, doc in docs.items():
        labels[sid] = "new" if sizes[doc] == 1 else "initial" if sid.endswith("-0") else "repeat"
    groups = {g: dict(planned=n, n=0, measured=0, cached=0, prompt=0) for g, n in Counter(labels.values()).items()}
    matches = []
    for event in events:
        sid = event["id"]
        doc, group = docs[sid], labels[sid]
        stats = groups[group]
        stats["n"] += 1
        ids = [event.get("request_id"), *(v for k, v in event.get("headers", {}).items() if k.lower() == "x-request-id")]
        workers = set().union(*(routes.get(key, set()) for key in ids if key))
        worker = next(iter(workers)) if len(workers) == 1 else None
        if worker:
            counts[doc, worker] += 1
        usage = event.get("usage") or {}
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        prompt = usage.get("prompt_tokens")
        if isinstance(cached, int) and isinstance(prompt, int) and 0 <= cached <= prompt and prompt > 0:
            stats["measured"] += 1
            stats["cached"] += cached
            stats["prompt"] += prompt
        matches.append(dict(id=sid, document=doc, group=group, worker=worker, cached=cached, prompt=prompt))
    dump(folder / "routes.json", matches)
    calls = json.loads((folder / "calls.json").read_text(encoding="utf-8"))
    for group, stats in groups.items():
        batch = [call for call in calls if labels[call["id"]] == group]
        stats["verified_in_time"] = sum(call["timely"] and call["correct"] is True for call in batch)
        for key in ("ttft", "e2e"):
            stats[f"{key}_p95_s"] = percentile([call[key] for call in batch if call[key] is not None])
        stats["hit_fraction"] = round(stats["cached"] / stats["prompt"], 4) if stats["prompt"] else None
    known = sum(counts.values())
    full = known == len(rows) and Counter(e["id"] for e in events) == Counter(docs.keys())
    return dict(mapped=known, total=len(rows), pairs=len(counts) if full else None,
                local_repeats=known - len(counts) if full else None, groups=groups)


def _acceptance(events: list[dict], rows: list[dict]) -> dict:
    """Суммирует последнюю статистику каждого потока с раздельными знаменателями."""
    planned = Counter(row["_class"] for row in rows)
    groups = {g: dict(planned=n, n=0, measured=0, accepted=0, proposed=0, checks=0) for g, n in planned.items()}
    keys = ("spec_num_correct_drafts", "spec_num_proposed_drafts", "spec_verify_ct")
    for event in events:
        stats = groups[event["group"]]
        stats["n"] += 1
        for _, payload in reversed(event.get("sse", [])):
            details = (payload.get("sglext") or {}).get("spec_tokens_details")
            if isinstance(details, list) and len(details) == 1:
                details = details[0]
            if not isinstance(details, dict):
                continue
            if not all(isinstance(details.get(k), int) and details[k] >= 0 for k in keys):
                break
            accepted, proposed, checks = (details[k] for k in keys)
            if accepted <= proposed and checks:
                stats["measured"] += 1
                stats["accepted"] += accepted
                stats["proposed"] += proposed
                stats["checks"] += checks
            break
    for stats in groups.values():
        stats["coverage"] = round(stats["measured"] / stats["planned"], 4)
        stats["status"] = "нет подтверждения в SSE"
        if stats["measured"]:
            stats["status"] = "полное покрытие" if stats["measured"] == stats["planned"] else "частичное покрытие"
        stats["per_check"] = round(stats["accepted"] / stats["checks"], 4) if stats["checks"] else None
        stats["fraction"] = round(stats["accepted"] / stats["proposed"], 4) if stats["proposed"] else None
    return groups


def _save(r: Any, label: str, details: dict) -> None:
    """Дополняет сводку парных проверок."""
    path = r.root / "diagnostics.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    data[label] = details
    dump(path, data)


def _events(folder: Path) -> list[dict]:
    """Читает все поступившие события одной точки, включая неудачные вызовы."""
    source = folder / "events.jsonl"
    if not source.exists():
        return []
    with source.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def _chunk_effect(r: Any) -> None:
    """Измеряет прибавку максимальной паузы только на общих выдачах, пересекающих событие."""
    gaps = {}
    for arm in ("before", "after"):
        for case in (0, 1):
            events = _events(r.root / f"A-chunk-{arm}-{case}")
            anchor = next((e["start"] for e in events if e["group"] == "D"), None) if case else 1.0
            point = {}
            for event in events:
                times = event["times"]
                if event["group"] != "Chat" or event["error"] or anchor is None or not times:
                    continue
                if times[0] < anchor < times[-1]:
                    intervals = [b - a for a, b in zip(times, times[1:]) if b >= anchor and a < anchor + 2]
                    point[event["id"]] = max(intervals) * 1000
            gaps[arm, case] = point
    ids = sorted(set.intersection(*(set(point) for point in gaps.values())))
    result = {"common_chats": len(ids)}
    for arm in ("before", "after"):
        result[f"{arm}_extra_gap_ms"] = {
            sid: round(gaps[arm, 1][sid] - gaps[arm, 0][sid], 2) for sid in ids
        }
    _save(r, "A-chunk", result)


def _cap(r: Any, control: dict, rows: list[dict], timeout: int) -> None:
    """Ограничивает допуск на одну точку с возвратом при штатной работе сервера."""
    state = _state(r)
    ceiling = state.get("effective_max_running_requests_per_dp")
    previous = state.get("max_running_requests_cap")
    peak = control.get("peak_running") or 0
    if "max_running_requests_cap" not in state or not isinstance(ceiling, int) or not 2 <= peak <= ceiling:
        _note(r, "cap-skip", reason="Нет проверенного лимита или пика от двух запросов", peak=peak)
        return
    target = int(peak * 0.75)
    if previous is not None and peak > previous:
        _note(r, "cap-skip", reason="Пик выше прочитанного предела", cap=previous, peak=peak)
        return
    _note(r, "cap-plan", previous=previous, ceiling=ceiling, target=target, peak=peak)
    try:
        r.set_cap(target)
        if _state(r).get("max_running_requests_cap") != target:
            raise RuntimeError("Изменение max_running_requests_cap не подтверждено")
        trial = r.point("A-cap-after", deepcopy(rows), timeout, 40)
        observed = trial.get("peak_running")
        _note(r, "cap-result", target=target, peak=observed, ok=trial["ok"])
        _save(r, "A-cap", dict(previous=previous, ceiling=ceiling, before_peak=peak, target=target,
                               after_peak=observed, reached=None if observed is None else observed == target))
    finally:
        if not r.fatal:
            r.set_cap(previous)
            if _state(r)["max_running_requests_cap"] != previous:
                raise RuntimeError("Не удалось восстановить max_running_requests_cap на A")
            _note(r, "cap-restored", cap=previous)


def _memory(r: Any, rows: list[dict], timeout: int) -> None:
    """Проверяет одну ступень доли памяти при заранее подтверждённом запасе."""
    state = _state(r)
    previous = state.get("mem_fraction_static")
    if state.get("max_total_tokens", "unknown") is not None or not isinstance(previous, (int, float)):
        _note(r, "mem-skip", reason="Фиксированный либо неизвестный предел пула или доля памяти")
        return
    target = round(previous + 0.01, 8)
    if not 0 < previous < target < 1:
        _note(r, "mem-skip", reason="Нет допустимой ступени +0,01")
        return
    _note(r, "mem-plan", previous=previous, target=target, memory=state.get("memory_usage"))
    try:
        r.switch("A", worker_args=("--mem-fraction-static", str(target)))
        actual = _state(r)
        if not isclose(actual["mem_fraction_static"], target):
            raise RuntimeError("Доля памяти не соответствует плану")
        _note(r, "mem-actual", fraction=actual["mem_fraction_static"], memory=actual.get("memory_usage"))
        r.point("A-mem-after", deepcopy(rows), timeout, 40)
    finally:
        if not r.fatal:
            r.switch("A")
            if not isclose(_state(r)["mem_fraction_static"], previous):
                raise RuntimeError("Не восстановлена исходная доля статической памяти")
            _note(r, "mem-restored", fraction=previous)


def _chunk(r: Any) -> None:
    """Сравнивает выдачу с документом и без него при двух размерах порции."""
    previous = _state(r).get("chunked_prefill_size")
    target = r.options.get("chunk_size", 2048)
    if not isinstance(previous, int) or previous < 4096 or not isinstance(target, int) or not 0 < target < previous:
        _note(r, "chunk-skip", reason="Исходный размер блока должен быть не меньше 4096 токенов, новый размер меньше исходного", previous=previous, target=target)
        return
    rows = [corpus.trace(name, 1) for name in ("Chunk0", "Chunk1")]
    _note(r, "chunk-plan", previous=previous, target=target)
    for i in (0, 1):
        if not _usable(r.point(f"A-chunk-before-{i}", deepcopy(rows[i]), 35, 1)):
            _note(r, "chunk-skip", reason="Контрольный прогон не прошёл техническую проверку")
            return
    try:
        r.switch("A", worker_args=("--chunked-prefill-size", str(target)))
        if _state(r)["chunked_prefill_size"] != target:
            raise RuntimeError("Размер порции не соответствует плану")
        for i in (1, 0):
            if not _usable(r.point(f"A-chunk-after-{i}", deepcopy(rows[i]), 35, 1)):
                _note(r, "chunk-incomplete", point=i)
                break
        else:
            _chunk_effect(r)
    finally:
        if not r.fatal:
            r.switch("A")
            if _state(r)["chunked_prefill_size"] != previous:
                raise RuntimeError("Не восстановлен исходный размер порции")
            _note(r, "chunk-restored", chunk=previous)


def tune(r: Any, kind: str) -> None:
    """Запускает на A только явно выбранную проверку."""
    if kind == "chunk":
        _chunk(r)
        return
    if kind not in {"cap", "mem"}:
        raise ValueError(f"Неизвестная проверка {kind}")
    if kind == "mem" and r.options.get("mem_verified") is not True:
        _note(r, "mem-skip", reason="Не подтверждены нехватка KV и запас памяти")
        return
    profile = r.options["tune_profile"]
    if profile not in {"D", "G"}:
        raise ValueError("Для cap и mem нужен профиль D или G")
    timeout = 15 if profile == "D" else 95
    rate = _rate(r.options["tune_rate"])
    load._window(profile, rate)
    rows = corpus.trace(profile, rate)
    control = r.point(f"A-{kind}-before", deepcopy(rows), timeout, 40)
    if not _usable(control):
        _note(r, f"{kind}-skip", reason="Контрольный прогон не прошёл техническую проверку")
        return
    if kind == "cap":
        _cap(r, control, rows, timeout)
    else:
        _memory(r, rows, timeout)


def routing(r: Any) -> None:
    """Меняет только политику роутера на двух уже запущенных репликах."""
    if not r.demo and r.options.get("routing_verified") is not True:
        _note(r, "routing-skip", reason="Не пройдена проверка маршрутизации с событиями KV")
        return
    rows = corpus.trace("Router", 1)
    try:
        for policy in ("round_robin", "cache_aware"):
            r.switch("C", policy=policy, kv_events=True)
            label = f"C-routing-{policy}"
            result = r.point(label, deepcopy(rows), 15, 16)
            folder = r.root / label
            if (folder / "calls.json").exists():
                _save(r, label, _routing_details(folder, _events(folder), rows))
            _note(r, "routing", policy=policy, ok=result["ok"])
            if not _usable(result):
                break
    finally:
        if not r.fatal:
            r.switch("C", policy="round_robin", kv_events=True)
            _note(r, "routing-restored", policy="round_robin")


def mtp_stats(folder: Path, rows: list[dict], arm: str) -> dict:
    """Разделить скорость отдельных ответов и принятие черновиков по типам заданий."""
    calls = json.loads((folder / "calls.json").read_text())
    speed = {}
    for kind in sorted({row["_class"] for row in rows}):
        rates = [1000 / c["tpot_ms"] for c in calls if c["group"] == kind and c["complete"]
                 and c["tpot_ms"] is not None and c["tpot_ms"] > 0]
        speed[kind] = dict(n=len(rates), median_tps=round(median(rates), 2) if rates else None)
    acceptance = _acceptance(_events(folder), rows) if arm == "ON" else {}
    return dict(arm=arm, speed=speed, acceptance=acceptance, complete=sum(c["complete"] for c in calls))


def _generation(r: Any, arm: str) -> bool:
    """Повторяет одиночные задания и обе частоты с одинаковой диагностикой."""
    low, high = map(_rate, r.options["mtp_rates"])
    if low >= high:
        raise ValueError("mtp_rates должны задавать две возрастающие частоты")
    for rate in (low, high):
        load._window("G", rate)
    cases = (("Text", "Text", 1, 0), ("Code", "Code", 1, 0), ("G0", "G", low, 40), ("G1", "G", high, 40))
    for label, profile, rate, duration in cases:
        rows = corpus.trace(profile, rate)
        for row in rows:
            row.setdefault("extra", {})["return_spec_tokens_details"] = True
        point = f"A-{arm}-{label}"
        result = r.point(point, rows, 95, duration)
        if arm == "mtp":
            _save(r, point, _acceptance(_events(r.root / point), rows))
        if not _usable(result):
            _note(r, "mtp-incomplete", arm=arm, point=label)
            return False
    return True


def check_mtp_off(r: Any) -> None:
    """Подтвердить обычный режим перед контрольной подачей."""
    if _state(r).get("speculative_algorithm") not in (None, "NONE"):
        raise RuntimeError("Для контроля нужна A без спекулятивного декодирования")


def start_mtp(r: Any) -> None:
    """Запустить A и подтвердить фиксированный NEXTN по фактическим параметрам."""
    r.switch("A", worker_args=mtp_flags(r))
    state = _state(r)
    keys = ("speculative_num_steps", "speculative_eagle_topk", "speculative_num_draft_tokens")
    if state.get("speculative_algorithm") not in {"NEXTN", "EAGLE"} or [state.get(k) for k in keys] != [3, 1, 4]:
        raise RuntimeError("Не подтверждён режим NEXTN 3/1/4")
    if state.get("speculative_adaptive") is not False or state.get("linear_attn_verify_backend") != "triton":
        raise RuntimeError("Не подтверждён фиксированный режим MTP с linear_attn_verify_backend=triton")


def mtp_base(r: Any) -> None:
    """Снимает контроль на обычной A до первого переключения."""
    check_mtp_off(r)
    if _generation(r, "base"):
        _note(r, "mtp-control-complete", rates=r.options["mtp_rates"])


def mtp_end(r: Any) -> None:
    """В конце сессии проверяет NEXTN при наличии полного контроля в этой сессии."""
    path = r.root / "options.jsonl"
    if not path.exists() or not any(
        item["event"] == "mtp-control-complete" and item["rates"] == list(r.options["mtp_rates"])
        for item in map(json.loads, path.read_text(encoding="utf-8").splitlines())
    ):
        _note(r, "mtp-skip", reason="Нет полного контроля на тех же частотах")
        return
    start_mtp(r)
    if _generation(r, "mtp"):
        _note(r, "mtp-complete", rates=r.options["mtp_rates"])

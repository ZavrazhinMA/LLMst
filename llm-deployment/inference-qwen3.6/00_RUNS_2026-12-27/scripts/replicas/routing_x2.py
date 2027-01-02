"""Смешанная нагрузка X2 на одном составе C при смене политики."""

import hashlib
import json
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

import corpus
import options
import original
import traffic
from measure import percentile
from original import require
from schedule import remaining
from servers import URLS
from stages import Rejected, Stages

POLICIES = ("round_robin", "cache_aware")


def assignment(folder: Path, rows: list[dict]) -> list[dict]:
    """Связать каждый плановый ход с его реальным HTTP-вызовом и адресом."""
    routes = options._workers(folder.parent / "servers")
    events = options._events(folder)
    by_turn = {(e["id"], e["turn"]): e for e in events}
    calls = json.loads((folder / "calls.json").read_text())
    observed = {(e["id"], e["turn"]): e for e in calls}
    require(len(by_turn) == len(events) == len(observed) == len(calls), "Повтор ID хода.")
    table = []
    for row in rows:
        key = (row["session_id"], 2 if "delay" in row else 1)
        event = by_turn.get(key, {})
        item = dict(observed.get(key, {}))
        ids = [event.get("request_id"), *(v for k, v in event.get("headers", {}).items() if k.lower() == "x-request-id")]
        targets = set().union(*(routes.get(uid, set()) for uid in ids if uid))
        addr = next(iter(targets)) if len(targets) == 1 else None
        worker = addr if addr in {URLS["w0"], URLS["w1"]} else None
        answer = event.get("text", "")
        digest = hashlib.sha256(answer.encode()).hexdigest() if answer else None
        usage = event.get("usage") or {}
        item.update(id=key[0], turn=key[1], group=row["_class"], missing=not event, worker=worker,
                    response_sha256=digest, response_tokens=usage.get("completion_tokens"), request_ids=ids,
                    delay_ms=row.get("delay"), scheduled_ms=row.get("timestamp"))
        table.append(item)
    first = {e["id"]: e for e in table if e["turn"] == 1}
    for e in table:
        if e["turn"] == 2:
            prev = first[e["id"]]
            e["first_worker"] = prev["worker"]
            e["same_worker"] = prev["worker"] == e["worker"] if prev["worker"] and e["worker"] else None
            if prev.get("end") is not None and e.get("start") is not None:
                e["actual_delay_ms"] = round((e["start"] - prev["end"]) * 1000, 3)
    traffic.dump(folder / "routes.json", table)
    return table


def metrics(batch: list[dict]) -> dict:
    """Учитывать все ожидаемые события и показывать покрытие каждого показателя."""
    timed = [e["ttft"] for e in batch if e.get("ttft") is not None]
    valid = [e for e in batch if type(e.get("cached")) is int and type(e.get("prompt")) is int
             and 0 <= e["cached"] <= e["prompt"] and e["prompt"] > 0]
    cached, prompt = sum(e["cached"] for e in valid), sum(e["prompt"] for e in valid)
    n = len(batch)
    mapped = sum(bool(e["worker"]) for e in batch)
    missing = sum(e["missing"] for e in batch)
    return dict(planned=n, sent=n - missing, missing=missing, missing_share=missing / n,
                errors=sum(bool(e.get("error")) for e in batch), timely=sum(bool(e.get("timely")) for e in batch),
                truncated=sum(e.get("finish") == "length" for e in batch), mapped=mapped,
                unmapped_share=1 - mapped / n, workers=Counter(e["worker"] or "unknown" for e in batch),
                measured=len(valid), no_usage_share=1 - len(valid) / n, hits=sum(e["cached"] > 0 for e in valid),
                cached=cached, prompt=prompt, token_fraction=cached / prompt if prompt else None,
                timed=len(timed), no_ttft_share=1 - len(timed) / n, median_s=statistics.median(timed) if timed else None,
                p95_s=percentile(timed) if timed else None)


class Mixed(original.Extra):
    """Проверить допуск и две политики без повторной загрузки копий."""

    def __init__(self, plan: dict, root: Path, pause_check) -> None:
        """Сохранить срок от начала аренды и исходную трассу X2."""
        Stages.__init__(self, plan, root, pause_check)
        self.deadline = time.monotonic() + remaining(self.settings, "all")
        self.steps = [("C · две копии и допуск", 420, "switch", "C")]
        self.steps.extend((f"C · X2 {p}", 315, "pair", p) for p in POLICIES)
        self.reserve = sum(step[1] for step in self.steps)
        require(self.reserve == self.options["budget"], "Изменился резерв 09.")
        trace = Path("x2.jsonl").read_bytes()
        self.rows = [json.loads(s) for s in trace.splitlines()]
        require(hashlib.sha256(trace).hexdigest() == self.options["trace_sha256"]
                and trace == "".join(map(traffic.line, corpus.trace("X", 2, seconds=60))).encode(),
                "Подтвердить исходную трассу C-X-2 не удалось.")
        if not self.demo:
            self.servers = original.Replicas(root, self.settings["model_dir"])

    def execute(self, action: str, arg: str) -> None:
        """Сверить новые роутеры, прогрев и очистку перед неизменным смешанным потоком."""
        if action == "switch":
            super().execute(action, arg)
            return
        require(arg in POLICIES, "Непредусмотренная политика.")
        if not self.demo:
            require(self.options.get("routing_verified"), "Нет допуска KV и нагрузки.")
            self.servers.reset(min(self.deadline, time.monotonic() + 15))
            old = self.servers._procs["router"].pid
        self.switch("C", policy=arg, kv_events=True)
        self.require(285)
        aware = arg == "cache_aware"
        if not self.demo:
            require(old != self.servers._procs["router"].pid, "Не подтверждён новый роутер.")
            commands = dict(self.servers._commands)
            router = list(commands["router"])
            index = router.index("--policy") + 1
            require(router[index] == arg, "Неверная политика.")
            router[index] = "policy"
            commands["router"] = router
            if aware:
                require(commands == self.reference, "Помимо политики различаются команды запуска.")
                before = self.servers.kv(self.deadline, "start", empty=True)
            else:
                self.reference = commands
        label = "C-routing-" + arg
        stats = Stages.point(self, label, self.rows, 95, 60)
        folder = self.root / label
        require(stats["trace_id"] == self.options["trace_sha256"], "Отправлена иная трасса.")
        table = assignment(folder, self.rows)
        second = [e for e in table if e["turn"] == 2]
        detail = dict(all_calls=metrics(table), groups=stats["groups"], trace_id=stats["trace_id"],
                      chat_first=metrics([e for e in table if e["turn"] == 1 and e["group"] == "Chat"]),
                      chat_second=metrics(second))
        chat = detail["chat_second"]
        chat["matched_pair"] = sum(e["same_worker"] is not None for e in second)
        chat["same_worker"] = sum(e["same_worker"] is True for e in second)
        traffic.dump(folder / "x2-result.json", detail)
        self.note(f"{arg} · вторых ходов {chat['sent']}/60, прежняя копия {chat['same_worker']}/{chat['matched_pair']}, "
                  f"хиты {chat['hits']}/{chat['measured']}, TTFT медиана {chat['median_s']} с, p95 {chat['p95_s']} с, "
                  f"ошибок всего {stats['errors']}, пропущено {detail['all_calls']['missing']}.")
        if not self.demo and aware:
            after = self.servers.kv(self.deadline, "end", filled=True)
            require(after["stores"] > before["stores"], "Нет новых KV во время измерения.")
        require(stats["lag"] is not None and stats["lag"] <= .1, "Срыв расписания подачи.")

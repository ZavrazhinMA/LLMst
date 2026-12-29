"""Управление сеансом SGLang на VM или в локальном симуляторе."""

import hashlib
import json
import os
import re
import signal
import sys
import time
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener

import corpus
import load
import options
import traffic
from measure import summarize
from simulator import Simulator
from schedule import basic_cost, itinerary, measurement_time, refine_rate, remaining
from servers import Servers, URLS
from timeline import Timeline, emit, iso


class Runner:
    """Сохранить контроль в нужной конфигурации и не расходовать резерв закрытия."""

    def __init__(self, plan: dict, root: Path) -> None:
        """Подготовить одноразовый каталог, лимиты и менеджер процессов."""
        self.settings = plan["settings"]
        self.demo = self.settings.get("live") is not True
        self.root, self.route, self.options = root, plan["route"], plan["options"]
        self.steps = itinerary(self.route, self.options)
        self.mode = ""
        self.order = 0
        self.reserve = 0
        self.fatal = False
        self.pd_control = False
        self.cap = None
        self.timer = Timeline(root, self.route, self.demo)
        self.deadline = time.monotonic() + remaining(self.settings, self.route)
        self.servers = Simulator() if self.demo else Servers(root, self.settings["model_dir"])
        self.ready = 0

    def note(self, text: str) -> None:
        """Объяснить решение в ноутбуке и на диске."""
        self.timer.note(text)

    def can_spend(self, seconds: float) -> bool:
        """Проверить бюджет с учётом обязательных оставшихся операций."""
        return time.monotonic() + seconds + self.reserve <= self.deadline

    def info(self) -> dict:
        """Прочитать фактическое состояние первого сервера."""
        if self.demo:
            return {"internal_states": [self.servers.state.copy()]}
        with build_opener(ProxyHandler({})).open(URLS["w0"] + "/server_info", timeout=5) as response:
            return json.load(response)

    def set_cap(self, value: int | None) -> None:
        """Установить дополнительный предел активных запросов на A."""
        if self.mode != "A":
            raise RuntimeError("Управление лимитом предусмотрено только на A")
        with self.timer.interval("A · изменение лимита активных запросов", str(value)):
            if self.demo:
                self.servers.state["max_running_requests_cap"] = value
            else:
                body = {"server_args": {"max_running_requests_cap": value}}
                req = Request(URLS["w0"] + "/set_internal_state", json.dumps(body).encode(),
                              {"Content-Type": "application/json"})
                if key := os.getenv("SGLANG_ADMIN_API_KEY"):
                    req.add_header("Authorization", "Bearer " + key)
                with build_opener(ProxyHandler({})).open(req, timeout=8) as response:
                    response.read()
            self.cap = value

    def switch(self, mode: str, **overrides) -> None:
        """Проверить запущенный режим, отдельно отметить прогрев и очистить префиксы."""
        if self.fatal or time.monotonic() >= self.deadline:
            raise TimeoutError("Продолжение после ошибки или исчерпания времени невозможно")
        first = not self.mode
        self.ready += 1
        if mode in {"A", "C"} and self.route == "routing" and (self.demo or self.options.get("routing_verified") is True):
            overrides.setdefault("kv_events", True)
        label = f"{self.mode or 'старт'} → {mode}"
        try:
            with self.timer.interval(f"Переключение {label}", str(overrides)):
                self.servers.switch(mode, self.deadline, **overrides)
                self.mode = mode
                self.cap = None
                if mode in {"A", "B", "E"}:
                    state = self.info().get("internal_states", [{}])[0]
                    self.cap = state.get("max_running_requests_cap") or state.get("effective_max_running_requests_per_dp")
            if first:
                self.deadline = min(self.deadline, time.monotonic() + measurement_time(self.route))
            with self.timer.interval(f"Прогрев {mode}", label):
                rows = corpus.trace("Warm", 1)
                if mode == "C":
                    # В двух соседних блоках при round_robin каждый вход увидят обе реплики.
                    rows = [dict(row, session_id=f'{row["session_id"]}-{i}', timestamp=250 * i)
                            for i, row in enumerate([item for item in rows for _ in range(2)])]
                folder = self.root / f"warm-{self.ready:02d}-{mode}"
                folder.mkdir()
                if not self.demo:
                    self.capture(folder, rows, 95, 2, 0)
                    stats = summarize(folder, rows, 2, 0)
                    traffic.dump(folder / "warm.json", stats)
                    if stats["count"] != len(rows) or stats["errors"]:
                        raise RuntimeError(f"Прогрев {mode} с потерями, проверьте {folder}")
                    calls = json.loads((folder / "calls.json").read_text())
                    if any(not c["complete"] or not c["tokens"] or not c["prompt"] for c in calls):
                        raise RuntimeError("Прогрев: проверьте usage, лимиты, EOS и reasoning")
                self.servers.reset(min(self.deadline, time.monotonic() + 15))
        except BaseException:
            self.fatal = True
            raise

    def capture(self, folder: Path, rows: list[dict], timeout: int, duration: float, concurrency: int) -> None:
        """Сохранить план и исполнить его на текущем стенде."""
        with (folder / "trace.jsonl").open("x") as out:
            for row in rows:
                out.write(traffic.line(row))
        if self.demo:
            self.servers.simulate(folder, rows, duration, concurrency)
        else:
            traffic.play(folder, rows, timeout, duration, concurrency, self.deadline, self.servers.metrics)

    def point(self, label: str, rows: list[dict], timeout: int, duration: float, *, concurrency: int = 0,
              mtp_arm: str | None = None) -> dict:
        """Выполнить один замер вместе с хвостом и немедленно вернуть проверяемый результат."""
        if self.fatal or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]+", label):
            raise RuntimeError(f"Недопустимый запуск {label}")
        folder = self.root / label
        folder.mkdir()
        self.order += 1
        extra = (timeout + max(row.get("delay", 0) for row in rows) / 1000) if any("delay" in r for r in rows) else 0
        if time.monotonic() + duration + timeout + extra + 15 > self.deadline:
            self.fatal = True
            raise TimeoutError("Не хватает времени на полную точку и последние ответы")
        details = f"{label} · {len(rows)} вызовов · N={concurrency}" if concurrency else (
            f"{label} · {len(rows)} вызовов · подача {duration:g} с")
        try:
            with self.timer.interval(f"Очистка {label}"):
                self.servers.reset(min(self.deadline, time.monotonic() + 15))
            with self.timer.interval("Замер " + title(label), details):
                start = time.time()
                self.capture(folder, rows, timeout, duration, concurrency)
                end = time.time()
            stats = summarize(folder, rows, duration, concurrency)
            if mtp_arm:
                stats["mtp"] = options.mtp_stats(folder, rows, mtp_arm)
            if self.route == "all" and self.mode == "C" and not self.demo:
                stats["delivery"]["replicas"] = options.replica_counts(folder, URLS)
            if self.route == "all" and not concurrency:
                stats["worker_coverage"] = bool(load._workers(self.mode, stats["metrics"], duration))
                if not stats["worker_coverage"]:
                    stats["notes"].append("Недостаточно наблюдений очереди или активности всех исполнителей")
            digest = hashlib.sha256((folder / "trace.jsonl").read_bytes()).hexdigest()
            stats.update(start=iso(start), end=iso(end), demo=self.demo, order=self.order, mode=self.mode,
                         trace_id=digest, cap=self.cap, route=self.route)
            traffic.dump(folder / "summary.json", stats)
            emit("point", point=stats)
            if "reasoning" in stats:
                complete = sum(c["complete"] for c in stats["reasoning"]["cases"])
                self.note(f"{label} · полных ответов {complete}/{stats['expected']}, ошибок {stats['errors']}.")
            else:
                self.note(f"{label} · получено {stats['count']}/{stats['expected']}, ошибок {stats['errors']}. "
                          + ("Сроки предварительно соблюдены" if stats["ok"] else "Нужен разбор сроков или полноты"))
            if stats["count"] and stats["errors"] == stats["count"]:
                raise RuntimeError("Не прошёл ни один запрос. Остановка серии")
            return stats
        except BaseException:
            self.fatal = True
            raise

    def burst(self) -> None:
        """Сохранить обе стороны и проверить, что пачка пересеклась с выдачей."""
        full = self.route == "pd-full"
        prefix, timeout = ("X", 95) if full else ("Lite", 35)
        with self.timer.interval(f"{self.mode} · проверка продолжения диалога"):
            try:
                self.servers.pd_probe(min(self.deadline, time.monotonic() + 30))
            except (ValueError, RuntimeError, OSError) as exc:
                if self.mode != "C" or self.fatal:
                    raise
                self.note(f"Контроль C не пройден. Пропущена ветка P. {exc}")
                return
        for burst in (0, 1):
            label = f"{self.mode}-{prefix}{burst}"
            result = self.point(label, corpus.trace(prefix + str(burst), 1), timeout, 60)
            if result["errors"] or result["count"] != result["expected"] or result["lag"] > .1:
                self.note(f"{label} · контроль полноты не пройден, сравнение отключено")
                return
            if not burst and not result["ok"]:
                self.note(f"{label} · фон не проходит по срокам, добавку не запускаем")
                return
            if burst:
                overlap = set(result["overlap"])
                if "Chat" not in overlap or full and not overlap.intersection({"text", "code"}):
                    self.note("Нет пересечения потока с выдачей в интервале пачки. Причина пауз не проверена")
                    return
            if self.mode == "P" and not self.demo:
                counters = {k: v.get("delta") for k, v in result["metrics"].items() if k.startswith("retract/")}
                if any(value for value in counters.values()):
                    self.note("На P был возврат. Исключить рекомендацию до подтверждения исправления QSA и целостности")
                    return
                decode = [value for k, value in counters.items() if k.startswith("retract/w1/")]
                if not decode or not all(v == 0 for v in decode):
                    self.note("Нет полных счётчиков возвратов decode. Не рекомендовать P")
        if self.mode == "C":
            self.pd_control = True

    def execute(self, action: str, arg: object) -> None:
        """Выполнить один шаг расписания."""
        if action == "switch":
            self.switch(arg)
        elif action == "concurrency":
            load.concurrency(self, arg)
        elif action == "rates":
            load.rates(self, arg, refine=refine_rate(self.route, arg))
        elif action == "burst":
            self.burst()
        elif action == "tune":
            options.tune(self, arg)
        elif action in {"routing", "mtp_base", "mtp_end"}:
            getattr(options, action)(self)
        else:
            raise ValueError(action)

    def run(self) -> None:
        """Последовательно пройти программу и гарантировать попытку закрытия своих процессов."""
        def interrupt(signum: int, frame: object) -> None:
            """Остановить подачу при разрыве управляющего сеанса."""
            self.fatal = True
            self.deadline = time.monotonic()
            raise InterruptedError(f"Сигнал {signum}")

        for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
            signal.signal(sig, interrupt)
        try:
            with self.timer.interval("Проверка стенда", self.route):
                self.servers.preflight()
            for i, (name, cost, action, arg) in enumerate(self.steps):
                later = self.steps[i + 1:]
                self.reserve = sum(basic_cost(step, self.route) for step in later
                                   if not optional(step, self.route))
                if action == "switch" and arg in {"F", "P"}:
                    self.reserve = sum(step[1] for step in later)
                    if not self.can_spend(cost):
                        self.note(f"Вся серия {arg} не помещается. Сохранили основные измерения")
                        break
                if self.route in {"pd", "pd-full"}:
                    if arg == "P" and not self.pd_control:
                        self.note("Нет контроля C, ветка P пропущена")
                        break
                    if action == "burst" and arg == "C" and not self.can_spend(cost + 360 + cost):
                        self.note("Недостаточно времени на обе стороны C/P, ветка пропущена")
                        continue
                required = basic_cost(self.steps[i], self.route)
                if not self.can_spend(required):
                    self.note(f"Для {name} и оставшегося плана недостаточно времени. Контроль программы прекращён")
                    break
                with self.timer.interval("Этап " + name, f"резерв этапа {cost} с"):
                    self.execute(action, arg)
        finally:
            self.servers.close()
            self.timer.note("Имитация завершена" if self.demo else
                            "Свои процессы закрыты. Проверьте выгрузку и завершите аренду отдельно")


def optional(step: tuple, route: str) -> bool:
    """Сохранить B и E при задержке, снимая ветку F или обе стороны P."""
    label, _, action, _ = step
    return route == "attention" and label.startswith("F ·") or route in {"pd", "pd-full"} and (
        action == "burst" or label.startswith("P ·"))


def title(label: str) -> str:
    """Расшифровать идентификатор при просмотре журнала."""
    mode, _, key = label.partition("-")
    names = {"D": "новые договоры", "G": "текст и код", "Chat": "диалоги", "X": "смешанный поток",
             "N": "параллельность", "Lite": "чат и договоры", "chunk": "порции prefill",
             "routing": "маршрутизация", "base": "контроль MTP", "mtp": "спекулятивная выдача",
             "reason": "время ответа при разных уровнях рассуждений",
             "cap": "лимит активных запросов", "mem": "доля статической памяти"}
    word = re.match(r"[a-zA-Z]*", key)[0]
    return f"{mode} · {names.get(word, key)}"


def main() -> None:
    """Запустить проверенный план одним процессом на хосте."""
    os.umask(0o077)
    config, target = map(Path, sys.argv[1:])
    plan = json.loads(config.read_text())
    target = target.resolve()
    target.mkdir(mode=0o700, exist_ok=True)
    if (target / "timeline.jsonl").exists():
        raise FileExistsError("Этот каталог уже использовался")
    traffic.dump(target / "manifest.json", plan)
    Runner(plan, target).run()


if __name__ == "__main__":
    main()

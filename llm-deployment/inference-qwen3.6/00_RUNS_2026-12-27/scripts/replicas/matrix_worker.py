"""Одна подтверждённая подготовка или нагрузка из архивной программы за команду."""

import json
import os
import secrets
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import corpus
import load
import options
import owner
import traffic
from matrix_checks import check_point, read, remaining, require, rows_for
from mix_worker import observe
from mixed_pair import read_batches
from p_live import audit
from runner import Runner
from servers import Servers, URLS, _check_flags
from stages import Rejected

sys.modules["control"] = sys.modules[__name__]
from split import Split
from original import Replicas

FRACTION = 0.7675554687499999
SEED = 312817968


class Diagnostics(Servers):
    """Добавить одинаковый сбор всех проходов в обеих ветвях MTP и на контрольной ёмкости."""

    phase = ""

    def reset(self, deadline: float) -> None:
        """Подтвердить очистку всех запущенных воркеров перед каждой нагрузкой."""
        super().reset(deadline)
        workers = {key:proc.pid for key,proc in self._procs.items() if key != "router"}
        traffic.journal(self._folder / "flushes.jsonl", dict(at=time.time(), workers=workers, status="ok"))

    def _plan(self, mode: str, policy: str, kv_events: bool, worker_args: tuple, router_args: tuple) -> dict:
        """Проверить реальные флаги образа до передачи аргументов SGLang."""
        plan = super()._plan(mode, policy, kv_events, worker_args, router_args)
        if self.phase.startswith("MTP"):
            plan["w0"] += ("--enable-forward-pass-metrics",)
            if self.phase == "MTP-19":
                plan["w0"] += ("--max-running-requests", "19")
        if self.phase == "MIX-8192":
            plan["w0"] += ("--enable-mixed-chunk", "--prefill-decode-interval", "0",
                           "--enable-forward-pass-metrics", "--random-seed", str(SEED))
        _check_flags(plan["w0"], self._server_help)
        return plan


class Matrix(Runner):
    """Исполнить выбранную точку на сохранённом состоянии сервера без переходов вслед за ней."""

    def __init__(self, plan: dict, root: Path, pause_check=None) -> None:
        """Изолировать каждый набор и привязаться к общему подтверждённому времени UTC."""
        super().__init__(plan, root)
        self.deadline = time.monotonic() + remaining(plan)
        self.group = plan["group"]
        self.program = plan["steps"]
        self.index = 0
        self.windows = []
        self.token = ""
        self.group_args = plan
        self.on_capacity = None
        cls = {"P": Split, "ROUTE": Replicas}.get(self.group, Diagnostics)
        self.servers = cls(root, self.settings["model_dir"])

    def state(self) -> dict:
        """Вернуть очередной допустимый шаг, пользовательскую метку и имя набора."""
        pair = list(self.program.items())[self.index:self.index+1]
        choices = {k:v["budget"] + 30 for k,v in pair}
        return dict(mode=self.mode, group=self.group, windows=self.windows, token=self.token,
                    choices=choices, deadline=self.deadline, on_capacity=self.on_capacity)

    def identity(self, name: str) -> None:
        """Привязать процесс и журналы к каждой подаче, включая обе роли P."""
        if self.demo:
            return
        self.servers._live()
        folder = self.servers._folder
        records = {}
        for key, proc in self.servers._procs.items():
            source = self.servers.logs / "001-A" if key == "w0" else folder
            log = source / f"{key}.log"
            require(log.samefile(f"/proc/{proc.pid}/fd/1") and proc.pid == int((source / f"{key}.pid").read_text()),
                    "Процесс или журнал отличается.")
            records[key] = dict(pid=proc.pid, inode=log.stat().st_ino, url=URLS[key], size=log.stat().st_size)
        require(len(records) == (3 if self.mode in ("C","P") else 2), "Не все процессы схемы доступны.")
        traffic.dump(folder / (name + "-processes.json"), records)
        if self.mode == "P":
            audit(folder, folder / (name + "-decode.json"))

    def prepare(self, target: str, step: dict) -> None:
        """Проверить роли и флаги конфигурации, выполнить штатный прогрев и очистку."""
        if not self.mode:
            with self.timer.interval("Проверка стенда " + self.group):
                self.servers.preflight()
        if target == "C" and not self.demo:
            self.identity("C-before")
            before = self.servers._procs["w0"].pid
            old_router = self.servers._procs["router"].pid
            expected = self.servers._plan("C", "round_robin", False, (), ())
            require(self.servers._commands["w0"] == expected["w0"], "Нельзя сохранить w0 с этими параметрами.")
            self.servers.reset(min(self.deadline, time.monotonic() + 15))
        self.servers.phase = target
        deadline = self.deadline
        if target == "ROUTE":
            self.switch("C", policy="cache_aware", kv_events=True)
            if not self.demo:
                self.servers.verify_pair(corpus.trace("Router", 1), self.deadline)
                self.pids = [self.servers._procs[k].pid for k in ("w0", "w1")]
        elif target == "MTP-ON":
            options.start_mtp(self)
        elif self.group == "CHUNK":
            size = 2048 if target == "CHUNK-2048" else 8192
            self.switch("A", worker_args=("--mem-fraction-static", str(FRACTION), "--chunked-prefill-size", str(size)))
            if not self.demo:
                actual = options._state(self)
                require(actual["chunked_prefill_size"] == size and actual["mem_fraction_static"] == FRACTION
                        and actual["enable_mixed_chunk"] == (target == "MIX-8192"), "Параметры chunked prefill отличаются.")
                if target == "MIX-8192":
                    require(actual["enable_forward_pass_metrics"] and actual["prefill_decode_interval"] == 0
                            and actual["random_seed"] == SEED, "Параметры 08b отличаются.")
        else:
            self.switch(step["mode"])
        self.deadline = deadline
        if target == "C" and not self.demo:
            workers = self.servers._procs
            require(before == workers["w0"].pid and workers["w1"].pid != before and old_router != workers["router"].pid,
                    "Не подтверждён переход между одной и двумя копиями.")
            warm = self.root / "warm-02-C"
            allocation = options.replica_counts(warm, URLS)
            require(all(sum(c.get(key,0) for c in allocation.values()) == 4 for key in ("w0", "w1")),
                    "Не подтверждён прогрев по четыре запроса.")
            require(all(c.get("cached") == 0 for c in read(warm / "calls.json")), "Прогрев C не с пустым кэшем.")
            traffic.dump(warm / "replicas.json", allocation)
        self.identity(target)

    def rotate_router(self, policy: str) -> None:
        """Сменить только роутер при неизменных процессах и равной конфигурации копий."""
        if not self.demo:
            old = self.servers._procs["router"].pid
            self.servers.reset(min(self.deadline, time.monotonic() + 15))
        self.switch("C", policy=policy, kv_events=True)
        if not self.demo:
            require(self.pids == [self.servers._procs[k].pid for k in ("w0", "w1")]
                    and old != self.servers._procs["router"].pid, "Не подтверждена смена только роутера.")
            commands = dict(self.servers._commands)
            router = list(commands["router"])
            pos = router.index("--policy") + 1
            require(router[pos] == policy, "Иная политика.")
            router[pos] = "policy"
            commands["router"] = router
            if policy == "round_robin":
                self.reference = commands
            else:
                require(commands == self.reference, "Кроме политики отличаются параметры запуска.")

    def sample(self, target: str, step: dict) -> None:
        """Замерить ровно одну трассу с сохранением всех клиентских и серверных записей."""
        rows = rows_for(target, step)
        aware = target.endswith("-cache_aware")
        if self.group == "ROUTE":
            self.rotate_router(step["profile"].split("-",1)[1])
            if aware and not self.demo:
                before = self.servers.kv(self.deadline, "start", empty=True)
        self.identity(target + "-before")
        folder = self.root / target
        observe_steps = not self.demo and (self.group == "MTP" or step["phase"] == "MIX-8192")
        if observe_steps:
            log = self.servers._folder / "w0.log"
            offset = log.stat().st_size
            config = options._state(self)
        arm = None
        if self.group == "MTP":
            arm = "ON" if step["phase"] == "MTP-ON" else "OFF"
        with observe(log, folder) if observe_steps else nullcontext():
            result = self.point(target, rows, step["timeout"], step["duration"], concurrency=step["concurrency"], mtp_arm=arm)
        self.identity(target + "-after")
        if observe_steps:
            keys = ("effective_max_running_requests_per_dp", "max_running_requests", "max_total_num_tokens",
                    "max_mamba_cache_size", "mem_fraction_static", "chunked_prefill_size", "random_seed",
                    "speculative_algorithm", "enable_forward_pass_metrics", "enable_mixed_chunk")
            traffic.dump(folder / "runtime.json", {key:config.get(key) for key in keys})
            with log.open("rb") as file:
                file.seek(offset)
                (folder / "decode.log").write_bytes(file.read())
            if step["phase"] == "MIX-8192":
                traffic.dump(folder / "prefill-log.json", read_batches(log))
        if self.group == "ROUTE" and not self.demo:
            if aware:
                after = self.servers.kv(self.deadline, "end", filled=True)
                require(after["stores"] > before["stores"], "Не подтверждены новые события KV.")
                control = read(self.root / target.replace("-cache_aware","-round_robin") / "summary.json")
                require(control["trace_id"] == step["digest"], "Для разных политик использованы разные трассы.")
            if not step["profile"].startswith("09"):
                traffic.dump(folder / "routing-stats.json", options._routing_details(folder, options._events(folder), rows))
            else:
                from routing_x2 import assignment
                traffic.dump(folder / "assignment.json", assignment(folder, rows))
            routes = read(folder / "routes.json")
            require(len(routes) == len(rows) and all(r["worker"] in (URLS["w0"], URLS["w1"]) for r in routes),
                    "Нет подтверждённого маршрута для каждого обращения.")
        if not self.demo and self.mode == "P" and not step["concurrency"]:
            result["worker_coverage"] = bool(load._workers("C", result["metrics"], step["duration"]))
            traffic.dump(folder / "summary.json", result)
        with self.timer.interval("Сверка " + target):
            traffic.dump(folder / "integrity.json", check_point(folder, step))
        self.windows.append(target)

    def series(self, command: dict) -> None:
        """Проверить свежий допуск, ограничить время и не подавать следующий шаг автоматически."""
        target = command["target"]
        allowed = self.state()["choices"]
        if target not in allowed or command["monitor_ok"] != self.token:
            raise Rejected("Нужны очередной шаг и актуальный ОК.")
        step = self.program[target]
        if command["action"] != step["action"] or not self.can_spend(allowed[target]):
            raise Rejected("Неверная команда или мало времени. Выполните finish.")
        if target == "MTP-19" and not self.demo and self.on_capacity != 19:
            raise Rejected("Фактическая ёмкость ON отличается от 19. Выполните finish.")
        with self.timer.interval("Этап " + target):
            if step["action"] == "prepare":
                self.prepare(target, step)
            else:
                self.sample(target, step)
        self.index += 1
        self.token = secrets.token_hex(4)


def main() -> None:
    """Изолировать владельца от основной сессии и не допускать повторной подачи."""
    os.umask(0o077)
    if sys.argv[1:] == ["serve"]:
        owner.Stages = Matrix
        owner.serve()
        return
    request = json.loads(sys.stdin.readline())
    command = request["command"]
    action = command["action"]
    if action in ("prepare", "run"):
        task = dict(action="run", mode=command)
        if command["target"] == read(Path("plan.json"))["group"]:
            with owner.locked():
                if owner.STATE.exists():
                    raise Rejected("Уже запущено, выполните watch.")
                owner.publish(status="busy", command=task)
                owner.launch()
        else:
            owner.submit(task)
    elif action == "finish":
        owner.submit(command)
    elif action not in ("watch", "status", "fetch"):
        raise Rejected("Неизвестная команда.")
    elif not owner.STATE.exists() and not owner.PROGRESS.exists() and not owner.alive():
        print(traffic.line(dict(event="state", status="unstarted", remaining=0)), end="")
        return
    owner.stream(request["offset"], action not in ("status", "fetch"))

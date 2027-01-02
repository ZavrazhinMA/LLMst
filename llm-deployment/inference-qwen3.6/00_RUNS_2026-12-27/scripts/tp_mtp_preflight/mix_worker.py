"""Одна A на свободной машине после закрытия основной сетки. Только один явный шаг за вызов."""

import json
import os
import re
import secrets
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import options
import owner
import traffic
from mix_checks import FRACTION, SEED, STEPS, budget, check_trace, read, require, verify
from mixed_pair import read_batches
from post_clock import remaining
from runner import Runner
from servers import Servers, _check_flags
from stages import Rejected


class A(Servers):
    """Идентичные параметры A за исключением флага mixed-chunk."""

    mixed = False

    def close(self) -> None:
        """Подтвердить остановку собственных групп до перехода в closed."""
        super().close()
        require(not self._procs, "Не закрыты процессы A.")
        traffic.dump(self.logs / "shutdown.json", dict(groups_closed=True, at=time.time()))

    def _plan(self, mode: str, policy: str, kv_events: bool, worker_args: tuple, router_args: tuple) -> dict:
        """Включить одинаковую диагностику и seed сервера в обеих конфигурациях."""
        require(mode == "A", "Разрешена только A.")
        plan = super()._plan(mode, policy, kv_events, worker_args, router_args)
        plan["w0"] += ("--prefill-decode-interval", "0", "--enable-forward-pass-metrics", "--random-seed", str(SEED))
        if self.mixed:
            plan["w0"] += ("--enable-mixed-chunk",)
        _check_flags(plan["w0"], self._server_help)
        return plan


@contextmanager
def observe(log: Path, folder: Path):
    """Пометить время приёма FPM по тем же монотонным часам VM, что и клиент SSE."""
    import msgspec
    import zmq

    line = re.search(r"FPM: ZMQ PUB bound on (ipc://\S+) \(dp_rank=0\)", log.read_text(errors="replace"))
    require(line, "В журнале нет адреса FPM.")
    ready, stop = threading.Event(), threading.Event()
    frames, errors = [], []

    def collect() -> None:
        """Владеть сокетом подписки в одном потоке и принять проходы в исходном порядке."""
        try:
            with zmq.Context.instance().socket(zmq.SUB) as sock:
                sock.setsockopt(zmq.LINGER, 0)
                sock.setsockopt(zmq.RCVHWM, 20000)
                sock.setsockopt(zmq.SUBSCRIBE, b"")
                sock.connect(line.group(1))
                ready.set()
                while not stop.is_set() or sock.poll(75, zmq.POLLIN):
                    if not sock.poll(50, zmq.POLLIN):
                        continue
                    _, seq, payload = sock.recv_multipart()
                    seen = time.monotonic()
                    msg = msgspec.msgpack.decode(payload)
                    row = msg["scheduled_requests"]
                    frames.append(dict(sequence=int.from_bytes(seq, "big"), counter=msg["counter_id"], dp=msg["dp_rank"],
                                       seen=seen, wall_time=msg["wall_time"], requests=row["num_prefill_requests"],
                                       prefill=row["sum_prefill_tokens"], decode=row["num_decode_requests"]))
        except BaseException as exc:
            errors.append(str(exc))
            ready.set()

    thread = threading.Thread(target=collect, daemon=True)
    thread.start()
    try:
        require(ready.wait(3) and not errors, f"Нет подписки FPM {errors}.")
        time.sleep(.4)
        yield
    finally:
        stop.set()
        thread.join(3)
        if folder.is_dir():
            traffic.dump(folder / "forward-passes.json", frames)
        require(not thread.is_alive() and not errors, f"Сбой FPM {errors}.")


class Mixed(Runner):
    """Четыре изолированных окна в порядке OFF-фон, OFF-D, ON-D, ON-фон."""

    def __init__(self, plan: dict, root: Path, pause_check=None) -> None:
        """Контролировать исходный дедлайн и запретить запуск до закрытия основной сессии."""
        super().__init__(dict(plan, route="all"), root)
        self.route = self.timer.route = "mixed-2048"
        self.steps = []
        self.index = 0
        self.token = ""
        self.deadline = time.monotonic() + remaining(self.settings)
        self.raw = Path("08b.jsonl").read_bytes()
        check_trace(self.raw, True)
        if not self.demo:
            parent = Path("..") / plan["parent"]
            previous = read(parent / "state.json")
            require(previous["status"] == "closed" and "F-X2" in previous["done"]
                    and read(parent / "plan.json")["settings"] == self.settings, "Основной сеанс не закрыт.")
            self.servers = A(root, self.settings["model_dir"])

    def state(self) -> dict:
        """Выдать короткий допуск только к ближайшей команде."""
        completed = list(STEPS)[:self.index]
        choices = {list(STEPS)[self.index]: budget(self.index)} if self.index < len(STEPS) else {}
        return dict(mode="A", windows=[s for s in completed if "-" in s], steps=completed,
                    token=self.token, choices=choices, deadline=self.deadline)

    def prepare(self, target: str) -> None:
        """Загрузить A и проверить неизменность всех существенных параметров."""
        if target == "OFF":
            with self.timer.interval("Проверка стенда A"):
                self.servers.preflight()
        self.servers.mixed = target == "ON"
        deadline = self.deadline
        self.switch("A", worker_args=("--mem-fraction-static", str(FRACTION), "--chunked-prefill-size", "2048"))
        self.deadline = deadline
        if not self.demo:
            values = options._state(self)
            expected = dict(chunked_prefill_size=2048, mem_fraction_static=FRACTION, enable_mixed_chunk=target == "ON",
                            prefill_decode_interval=0, random_seed=SEED, dcp_size=1, page_size=1, enable_unified_memory=False,
                            enable_forward_pass_metrics=True, mamba_radix_cache_strategy="extra_buffer",
                            mamba_track_interval=256, max_prefill_tokens=16384, enable_dynamic_chunking=False,
                            speculative_algorithm=None)
            require(all(k in values and values[k] == v for k,v in expected.items()), "Не подтверждены настройки A.")
            if target == "ON":
                before, after = [read(self.servers.logs / f"00{i}-A" / "commands.json") for i in (1, 2)]
                after["w0"].remove("--enable-mixed-chunk")
                require(before == after, "Помимо mixed изменились другие флаги.")

    def sample(self, target: str) -> None:
        """Повторить один план с очисткой кэша и измерением этапов на VM."""
        added = target.endswith("-D")
        raw = self.raw if added else b"".join(self.raw.splitlines(True)[:-1])
        rows = check_trace(raw, added)
        folder = self.root / target
        if self.demo:
            raise ValueError("Для этой серии нужна реальная VM.")
        log = self.servers._folder / "w0.log"
        with observe(log, folder):
            self.point(target, rows, 35, 1)
        traffic.dump(folder / "prefill-log.json", read_batches(log))
        with self.timer.interval("Сверка " + target):
            traffic.dump(folder / "integrity.json", verify(folder))

    def series(self, command: dict) -> None:
        """Проверить метку, порядок шагов и достаточность оставшегося времени."""
        target = command["target"]
        if self.index >= len(STEPS) or target != list(STEPS)[self.index] or command["monitor_ok"] != self.token:
            raise Rejected("Нужны очередной шаг и актуальный ОК.")
        if not self.can_spend(budget(self.index)):
            raise Rejected("Не хватает времени до общего резерва. Выполните finish.")
        with self.timer.interval("Этап " + target):
            if "-" in target:
                self.sample(target)
            else:
                self.prepare(target)
        self.index += 1
        self.token = secrets.token_hex(4)


def main() -> None:
    """Изолировать владельца от основной сессии и не допускать повторной подачи."""
    os.umask(0o077)
    if sys.argv[1:] == ["serve"]:
        owner.Stages = Mixed
        owner.serve()
        return
    request = json.loads(sys.stdin.readline())
    command = request["command"]
    action = command["action"]
    if action in ("prepare", "run"):
        task = dict(action="run", mode=command)
        if command["target"] == "OFF":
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

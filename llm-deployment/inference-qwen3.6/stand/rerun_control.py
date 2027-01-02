"""Отдельный владелец повторной аренды. Каждая команда выполняет максимум одну точку."""

import json
import os
import secrets
import sys
import time
from pathlib import Path

import load
import owner
import options
import traffic
from p_live import audit
from rerun_archive import verify_point
from rerun_plan import SWITCH, WINDOWS, choices, remaining, trace
from runner import Runner
from servers import Servers, URLS
from stages import Rejected


def require(good: bool, message: str) -> None:
    """Прервать выполнение при неподтверждённой работе стенда или транспорта."""
    if not good:
        raise RuntimeError(message)


class Measurements(Runner):
    """Выполнять только указанный шаг, сохраняя процессы и единый срок между командами."""

    def __init__(self, plan: dict, root: Path, pause_check=None) -> None:
        """Получить общий стенд без автоматического маршрута и рассчитать срок от Rent."""
        super().__init__(dict(plan, route="all"), root)
        self.route = self.timer.route = "rerun"
        self.steps = []
        self.deadline = time.monotonic() + remaining(self.settings)
        self.done = []
        self.token = ""
        if not self.demo:
            from split import Split

            self.servers = Split(root, self.settings["model_dir"])

    def state(self) -> dict:
        """Показать владельца, выполненные точки, одноразовую метку и резервы пар."""
        return dict(mode=self.mode, done=self.done, token=self.token,
                    choices=choices(self.mode, self.done), deadline=self.deadline)

    def prepare(self, target: str) -> None:
        """Проверить стенд, переключить схему и выполнить только её прогрев и пробы."""
        if not self.mode:
            with self.timer.interval("Проверка стенда", target):
                if self.demo:
                    self.servers.preflight()
                else:
                    # NIXL нужен лишь при переходе к P, его отсутствие не должно исключить C/B.
                    Servers.preflight(self.servers)
        if target == "P" and not self.demo:
            backend = os.getenv("SGLANG_DISAGGREGATION_NIXL_BACKEND", "UCX")
            require(backend == "UCX", "Нужен транспорт NIXL/UCX.")
            traffic.dump(self.servers.logs / "transfer.json", dict(backend=backend, devices=os.getenv("UCX_NET_DEVICES")))
        deadline = self.deadline
        self.switch(target)
        self.deadline = deadline
        if target == "P":
            with self.timer.interval("Контроль ролей P и передачи NIXL"):
                self.servers.pd_probe(min(self.deadline, time.monotonic() + 30))
        if not self.demo:
            self.identity(target)

    def identity(self, label: str) -> None:
        """Привязать URL, процесс и журнал к текущему шагу и проверить непрерывность P."""
        if self.demo:
            return
        self.servers._live()
        folder = self.servers._folder
        processes = {}
        for key, proc in self.servers._procs.items():
            log = folder / f"{key}.log"
            require(int((folder / f"{key}.pid").read_text()) == proc.pid and log.samefile(f"/proc/{proc.pid}/fd/1"),
                    f"Сменился процесс или журнал {key}.")
            processes[key] = dict(url=URLS[key], pid=proc.pid, log=str(log.relative_to(self.root)),
                                  inode=log.stat().st_ino, bytes=log.stat().st_size)
        traffic.dump(folder / f"{label}-processes.json", processes)
        if self.mode == "P":
            audit(folder, folder / f"{label}-decode.json")

    def capture(self, folder: Path, rows: list[dict], timeout: int, duration: float, concurrency: int) -> None:
        """В имитации добавить явные заменители служебных записей для проверки архива."""
        super().capture(folder, rows, timeout, duration, concurrency)
        if self.demo:
            events = folder / "events.jsonl"
            lines = [traffic.line(dict(json.loads(line), request_id=f"demo-{folder.name}-{i}"))
                     for i, line in enumerate(events.read_text().splitlines())]
            events.write_text("".join(lines))
            traffic.dump(folder / "clock.json", dict(simulated=True, monotonic=0, baseline=0, utc_epoch=time.time()))
            (folder / "gpu.csv").write_text("simulated, no GPU\n")

    def measure(self, label: str) -> None:
        """Записать ровно один профиль и проверить подачу независимо от смысловых ошибок."""
        key = label.partition("-")[2]
        duration, timeout, _ = WINDOWS[key]
        rows = trace(key)
        self.identity(f"{label}-before")
        result = self.point(label, rows, timeout, duration)
        self.identity(f"{label}-after")
        folder = self.root / label
        with self.timer.interval(f"Проверка архива {label}"):
            mode = "C" if self.mode == "P" else self.mode
            metrics = result["metrics"]
            result["worker_coverage"] = bool(load._workers(mode, metrics, duration))
            if not self.demo and self.mode == "F":
                for kind in ("queue", "active"):
                    keys = [v["key"] for k, v in metrics.items() if k.startswith(f"{kind}/w0/")]
                    result["worker_coverage"] &= all(any(f'dp_rank="{rank}"' in k for k in keys) for rank in (0, 1))
            if not self.demo and self.mode == "C":
                result["delivery"]["replicas"] = options.replica_counts(folder, URLS)
            traffic.dump(folder / "summary.json", result)
            check = verify_point(folder)
            traffic.dump(folder / "integrity.json", check)
            require(result["lag"] is not None and result["lag"] <= .1, "Генератор отстал от расписания.")
            if not self.demo:
                require(result["delivery"]["received"] == len(rows), "Роутер не подтвердил все вызовы.")
                require(result["worker_coverage"], "Нет полных локальных метрик воркеров.")
                require(all(not e["error"] or e["error"] == "timeout"
                            for e in json.loads((folder / "calls.json").read_text())), "Ошибка транспорта или SSE.")
        self.done.append(label)

    def series(self, command: dict) -> None:
        """Проверить разрешение ровно на один шаг без очереди и автоперехода."""
        target = command["target"]
        allowed = choices(self.mode, self.done)
        if target not in allowed:
            raise Rejected(f"Шаг {target} недоступен. Проверьте status.")
        if self.token != command.get("monitor_ok", ""):
            raise Rejected("Нужна текущая метка после подтверждения мониторинга.")
        if not self.can_spend(allowed[target]):
            raise Rejected(f"До резерва закрытия нужно {allowed[target]} с с учётом пар.")
        with self.timer.interval(f"Этап {target}", "Старт" if not self.token else "Мониторинг подтверждён оператором"):
            if target in SWITCH:
                self.prepare(target)
            else:
                self.measure(target)
        self.token = secrets.token_hex(4)
        self.note("Остановка до отдельной команды. Время аренды идёт.")


def main() -> None:
    """Использовать существующие блокировки, фоновый процесс и восстановление чтения журнала."""
    os.umask(0o077)
    if sys.argv[1:] == ["serve"]:
        owner.Stages = Measurements
        owner.serve()
        return
    request = json.loads(sys.stdin.readline())
    command = request["command"]
    action = command["action"]
    if action in ("status", "watch", "fetch") and not owner.STATE.exists():
        if owner.PROGRESS.exists() or owner.alive():
            raise Rejected("Нет состояния при наличии владельца или журнала. Проверьте каталог сеанса.")
        print(traffic.line(dict(event="state", status="unstarted", remaining=0)), end="")
        return
    if action in ("prepare", "run"):
        target = command["target"]
        if (target in SWITCH) != (action == "prepare"):
            raise Rejected("Для смены схемы нужна prepare, для одной точки run.")
        task = dict(action="run", mode=command)
        if target == "C":
            if command.get("monitor_ok"):
                raise Rejected("Старт C не принимает метку предыдущего сеанса.")
            with owner.locked():
                if owner.STATE.exists():
                    raise Rejected("Сеанс уже начат. Проверьте status.")
                owner.publish(status="busy", command=task)
                owner.launch()
        else:
            owner.submit(task)
    elif action == "finish":
        owner.submit(command)
    elif action not in ("status", "watch", "fetch"):
        raise Rejected("Неизвестная команда.")
    owner.stream(request["offset"], action not in ("status", "fetch"))


if __name__ == "__main__":
    try:
        main()
    except Rejected as exc:
        sys.exit(str(exc))

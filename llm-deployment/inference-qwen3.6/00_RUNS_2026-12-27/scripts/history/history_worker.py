"""Два независимых разрешения на цепочку B и точку G1.6."""

import hashlib
import json
import os
import secrets
import sys
import time
from pathlib import Path

import corpus
import load
import owner
import traffic
from history_checks import CLOSE, LABELS, MIXED, STEPS, TRACES, WARM, read, require, verify
from post_clock import remaining
from rerun_plan import trace
from runner import Runner
from servers import Servers
from stages import Rejected


class B(Servers):
    """Один процесс B, уже запущенный при согласовании старта нагрузки."""

    def switch(self, mode: str, deadline: float, **overrides) -> None:
        """Сохранить сервер и роутер между prepare и исходным прогревом."""
        require(mode == "B" and not overrides, "Иная схема.")
        if not self._procs:
            super().switch(mode, deadline)
            return
        self._live()
        require(self._commands == self._plan("B", "round_robin", False, (), ()), "Сменились параметры.")

    def identity(self, name: str) -> None:
        """Подтвердить PID и открытые журналы обоих процессов."""
        self._live()
        require(set(self._procs) == {"router", "w0"}, "Не все процессы B.")
        ids = {}
        for key, proc in self._procs.items():
            log = self._folder / f"{key}.log"
            require(log.samefile(f"/proc/{proc.pid}/fd/1") and proc.pid == int((self._folder / f"{key}.pid").read_text()),
                    "Процесс или журнал отличается.")
            ids[key] = dict(pid=proc.pid, inode=log.stat().st_ino)
        if name != "prepare":
            require(ids == read(self._folder / "prepare.json"), "PID или журнал изменился.")
        traffic.dump(self._folder / f"{name}.json", ids)

    def close(self) -> None:
        """Подтвердить завершение B до следующего отдельного опыта."""
        super().close()
        require(not self._procs, "Не закрыты процессы B.")
        traffic.dump(self.logs / "shutdown.json", dict(groups_closed=True, at=time.time()))


class History(Runner):
    """Вызвать загруженные из старого архива методы прогрева, N и D без новых пауз."""

    def __init__(self, plan: dict, root: Path, pause_check=None) -> None:
        """Оставить отдельное защищённое окно запуска mixed и проверить предшествующий finish."""
        super().__init__(plan, root)
        self.index = 0
        self.token = ""
        self.windows = []
        self.deadline = time.monotonic() + remaining(self.settings) - MIXED - CLOSE
        parent = Path("..") / plan["parent"]
        previous = read(parent / "state.json")
        require(previous["status"] == "closed" and "F-X2" in previous["done"]
                and read(parent / "plan.json")["settings"] == self.settings, "Основной сеанс не закрыт.")
        self.servers = B(root, self.settings["model_dir"])

    def state(self) -> dict:
        """Показать только допустимый следующий выбор и фактическую метку."""
        choices = dict([list(STEPS.items())[self.index]]) if self.index < len(STEPS) else {}
        return dict(mode="B", windows=self.windows, token=self.token, choices=choices, deadline=self.deadline)

    def prepare(self) -> None:
        """Запустить готовую B без прогрева до двух подтверждений."""
        with self.timer.interval("Проверка стенда B"):
            self.servers.preflight()
        with self.timer.interval("Старт B без подачи нагрузки"):
            self.servers.switch("B", self.deadline)
            if not self.demo:
                self.servers.identity("prepare")
        traces = [corpus.trace("Warm", 1), *[corpus.trace("N", n) for n in (1, 8, 16)],
                  corpus.trace("D", 1), corpus.trace("D", 8), corpus.trace("G", 1.6), trace("D6")]
        for rows, digest in zip(traces, [WARM, *TRACES.values()], strict=True):
            require(hashlib.sha256("".join(map(traffic.line, rows)).encode()).hexdigest() == digest, "Иная трасса.")

    def point(self, label: str, *args, **kwargs) -> dict:
        """Проверить техническую полноту по уже рассчитанному штатному результату."""
        result = super().point(label, *args, **kwargs)
        require(label == LABELS[len(self.recorded)] and result["trace_id"] == TRACES[label], "Нарушена цепочка.")
        require(result["expected"] == result["count"] and result["lag"] <= .1, "Ошибка расписания.")
        if not self.demo:
            require(result["delivery"]["received"] == result["expected"], "Не все вызовы дошли.")
        if label not in ("B-D-8", "B-G-1.6", "B-D6"):
            require(not result["errors"], "Срыв до достижения D8.")
        self.recorded.append(label)
        return result

    def sample(self, target: str) -> None:
        """Выполнять непрерывную цепочку после разрешения, проверять файлы после последней точки."""
        if not self.demo:
            self.servers.identity(f"{target}-before")
        self.recorded = self.windows.copy()
        if target == "history":
            self.switch("B")
            load.concurrency(self, [1, 8, 16])
            require(self.recorded == LABELS[:3], "Обрыв серии N.")
            load._attempt(self, "D", 1)
            load._attempt(self, "D", 8)
            require(self.recorded == LABELS[:5], "Неполная цепочка D.")
            if not self.demo:
                warm = (self.root / "warm-01-B" / "trace.jsonl").read_bytes()
                require(hashlib.sha256(warm).hexdigest() == WARM, "Иной прогрев.")
        elif target == "G":
            load._attempt(self, "G", 1.6)
            require(self.recorded == LABELS[:6], "Нет контрольной G.")
        else:
            self.point("B-D6", trace("D6"), 15, 40)
        if not self.demo:
            self.servers.identity(f"{target}-after")
        with self.timer.interval("Сверка " + target):
            for label in self.recorded[len(self.windows):]:
                folder = self.root / label
                traffic.dump(folder / "integrity.json", verify(folder))
        self.windows = self.recorded

    def series(self, command: dict) -> None:
        """Проверить однократное разрешение и все резервы, не ставить вторую команду в очередь."""
        target = command["target"]
        if self.index >= len(STEPS) or target != list(STEPS)[self.index] or command["monitor_ok"] != self.token:
            raise Rejected("Нужны очередной шаг и актуальный ОК.")
        if not self.can_spend(STEPS[target]):
            raise Rejected("Не хватает времени до резерва mixed. Выполните finish.")
        with self.timer.interval("Этап " + target):
            if target == "B":
                self.prepare()
            else:
                self.sample(target)
        self.index += 1
        self.token = secrets.token_hex(4)


def main() -> None:
    """Изолировать владельца от основной сессии и не допускать повторной подачи."""
    os.umask(0o077)
    if sys.argv[1:] == ["serve"]:
        owner.Stages = History
        owner.serve()
        return
    request = json.loads(sys.stdin.readline())
    command = request["command"]
    action = command["action"]
    if action in ("prepare", "run"):
        task = dict(action="run", mode=command)
        if command["target"] == "B":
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

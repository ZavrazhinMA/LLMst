"""Догрузить одну явную точку на C, не меняя владельца или срок истории."""

import fcntl
import json
import os
import secrets
import shutil
import sys
import time
from pathlib import Path

import owner
import traffic
from common import B, DELAY, DIGESTS, read, require, verify
from post_clock import remaining
from runner import Runner
from servers import Servers, URLS
from stages import Rejected


class Attached(Servers):
    """Проверить живой воркер без владения процессами."""

    def attach(self, folder: Path, deadline: float) -> None:
        """Сверить сервер с зафиксированной командой и проверить готовность."""
        self._server_help = (folder.parent / "server-help.txt").read_text()
        self._router_help = (folder.parent / "router-help.txt").read_text()
        self._commands = self._plan("C", "round_robin", False, (), ())
        expected = {key: list(cmd) for key, cmd in self._commands.items()}
        require(json.loads((folder / "commands.json").read_text()) == expected, "Иные флаги сервера.")
        self._verify("w0", "C", deadline)
        self._verify("w1", "C", deadline)
        self._http("router", "/readiness", deadline)

    @property
    def metrics(self) -> dict:
        """Записать все локальные метрики и роутер."""
        return {key: URLS[key] + "/metrics" for key in ("w0", "w1", "router")}

    def reset(self, deadline: float) -> None:
        """Очистить кэш на том же сервере."""
        self._http("w0", "/flush_cache", deadline, post=True)
        self._http("w1", "/flush_cache", deadline, post=True)


class Extra(Runner):
    """Блокировать исходный сеанс исключительно на время одной подачи."""

    def __init__(self, plan: dict, root: Path, pause_check=None) -> None:
        """Подтвердить привязку к родительской C и её жёсткий срок."""
        super().__init__(plan, root)
        self.mode = "C"
        self.windows = []
        self.token = self.original = plan["original"]
        self.deadline = time.monotonic() + remaining(self.settings) - DELAY
        self.parent = Path("..") / plan["history"]
        require(read(self.parent / "plan.json")["settings"] == self.settings, "Иная аренда.")
        self.deadline = min(self.deadline, read(self.parent / "state.json")["deadline"])
        self.servers = Attached(root, self.settings["model_dir"])

    def state(self) -> dict:
        """Показать одноразовый допуск и текущий предел."""
        if not self.windows:
            names = ["C-D12"]
        elif len(self.windows) == 1:
            names = ["C-D10","C-D16"]
        elif len(self.windows) == 2:
            names = ["C-D10-120"] if self.windows[-1]=="C-D10" else ["C-D12-120","C-D16-120"]
        else:
            names = []
        choices = {k:B[k] for k in names}
        return dict(mode="C", windows=self.windows, token=self.token, choices=choices, deadline=self.deadline)

    def identity(self, folder: Path, name: str) -> None:
        """Совместить PID с владельцем и открытым им журналом."""
        ids = read(folder / "C-processes.json")
        for key in ("w0", "w1", "router"):
            base = folder.parent / "001-A" if key == "w0" else folder
            log = base / f"{key}.log"
            pid = int((base / f"{key}.pid").read_text())
            require(pid == ids[key]["pid"] and log.stat().st_ino == ids[key]["inode"]
                    and log.samefile(f"/proc/{pid}/fd/1"), "Изменился PID или журнал.")
        traffic.dump(self.root / f"{name}-pids.json", ids)

    def capture(self, folder: Path, rows: list[dict], timeout: int, duration: float, concurrency: int) -> None:
        """Перед сверкой доставки перенести журнал действующего роутера C."""
        super().capture(folder, rows, timeout, duration, concurrency)
        if not self.demo:
            target = self.root / "servers/002-C"
            target.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(self.parent / "results/servers/002-C/router.log", target / "router.log")

    def sample(self, target: str) -> None:
        """Передать исходный JSONL в архивный Runner.point и сохранить полную проверку."""
        import hashlib
        raw = Path(target + ".jsonl").read_bytes()
        require(hashlib.sha256(raw).hexdigest() == DIGESTS[target], "Изменилась трасса.")
        rows = list(map(json.loads, raw.splitlines()))
        duration = 120 if target.endswith("-120") else 40
        result = self.point(target, rows, 15, duration)
        if not self.demo:
            stop = min(self.deadline,time.monotonic()+15)
            self.servers._http("router","/readiness",stop)
            for key in ("w0","w1"):
                self.servers._http(key,"/health",stop)
                while time.monotonic() < stop:
                    data = self.servers._http(key,"/metrics",stop).decode()
                    (self.root/target/(key+".prom")).write_text(data)
                    amounts = [float(line.rsplit(" ",1)[1]) for line in data.splitlines()
                               if line.startswith(("sglang:num_running_reqs{","sglang:num_queue_reqs{"))]
                    require(len(amounts)>=2,"Нет метрик очереди.")
                    if not any(amounts):
                        break
                    time.sleep(.25)
                else:
                    raise RuntimeError("Очередь не пуста.")
            require(result["worker_coverage"] and sorted(result["delivery"]["replicas"]["D"].values()) == [len(rows)//2]*2,
                    "Реплики не подтвердили равную подачу.")
        folder = self.root / target
        traffic.dump(folder / "integrity.json", verify(folder))

    def measure(self, target: str) -> None:
        """Запретить параллельный переход C, проверить процессы с обеих сторон."""
        with (self.parent / "state.lock").open("rb") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            current = read(self.parent / "state.json")
            require(current["status"] == "ready" and current["mode"] == "C" and current["token"] == self.original
                    and current["windows"][-1] == "C-Lite1", "Владелец C не готов.")
            with (self.parent / "owner.lock").open("rb") as owner_lock:
                try:
                    fcntl.flock(owner_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    pass
                else:
                    raise RuntimeError("Владелец C не работает.")
            folder = self.parent / "results/servers/002-C"
            self.identity(folder, target + "-before")
            self.servers.attach(folder, min(self.deadline, time.monotonic() + 10))
            try:
                self.sample(target)
            finally:
                self.identity(folder, target + "-after")
                dest = self.root / "servers" / folder.name
                dest.mkdir(parents=True, exist_ok=True)
                for name in ("w0.log","w0.pid"):
                    shutil.copyfile(folder.parent / "001-A" / name, dest / name)
                for path in folder.iterdir():
                    if path.is_file() and not path.is_symlink():
                        shutil.copyfile(path, dest / path.name)

    def series(self, command: dict) -> None:
        """Разрешить одну подачу и обновить одноразовый ключ."""
        target = command["target"]
        if target not in self.state()["choices"] or command["monitor_ok"] != self.token:
            raise Rejected("Нужны очередной шаг и актуальный ОК.")
        if not self.can_spend(B[target] + 30):
            raise Rejected("Исчерпан допуск. Нужен finish.")
        with self.timer.interval("Этап " + target):
            if self.demo:
                self.sample(target)
            else:
                self.measure(target)
        self.windows.append(target)
        self.token = secrets.token_hex(4)


def main() -> None:
    """Изолировать владельца от основной сессии и не допускать повторной подачи."""
    os.umask(0o077)
    if sys.argv[1:] == ["serve"]:
        owner.Stages = Extra
        owner.serve()
        return
    request = json.loads(sys.stdin.readline())
    command = request["command"]
    action = command["action"]
    if action in ("prepare", "run"):
        task = dict(action="run", mode=command)
        if command["target"] == "C-D12":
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

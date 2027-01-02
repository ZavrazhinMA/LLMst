"""Догрузить одну явную точку на B, не меняя владельца или срок истории."""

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
        self._commands = self._plan("B", "round_robin", False, (), ())
        expected = {key: list(cmd) for key, cmd in self._commands.items()}
        require(json.loads((folder / "commands.json").read_text()) == expected, "Иные флаги сервера.")
        self._verify("w0", "B", deadline)
        self._http("router", "/readiness", deadline)

    @property
    def metrics(self) -> dict:
        """Записать все локальные метрики и роутер."""
        return {key: URLS[key] + "/metrics" for key in ("w0", "router")}

    def reset(self, deadline: float) -> None:
        """Очистить кэш на том же сервере."""
        self._http("w0", "/flush_cache", deadline, post=True)


class Extra(Runner):
    """Блокировать исходный сеанс исключительно на время одной подачи."""

    def __init__(self, plan: dict, root: Path, pause_check=None) -> None:
        """Подтвердить привязку к родительской B и её жёсткий срок."""
        super().__init__(plan, root)
        self.mode = "B"
        self.windows = []
        self.token = self.original = plan["original"]
        self.deadline = time.monotonic() + remaining(self.settings) - DELAY
        self.parent = Path("..") / plan["history"]
        require(read(self.parent / "plan.json")["settings"] == self.settings, "Иная аренда.")
        self.deadline = min(self.deadline, read(self.parent / "state.json")["deadline"])
        self.servers = Attached(root, self.settings["model_dir"])

    def state(self) -> dict:
        """Показать одноразовый допуск и текущий предел."""
        choices = dict(list(B.items())[len(self.windows):len(self.windows) + 1])
        return dict(mode="B", windows=self.windows, token=self.token, choices=choices, deadline=self.deadline)

    def identity(self, folder: Path, name: str) -> None:
        """Совместить PID с владельцем и открытым им журналом."""
        ids = read(folder / "prepare.json")
        for key in ("w0", "router"):
            log = folder / f"{key}.log"
            pid = int((folder / f"{key}.pid").read_text())
            require(pid == ids[key]["pid"] and log.stat().st_ino == ids[key]["inode"]
                    and log.samefile(f"/proc/{pid}/fd/1"), "Изменился PID или журнал.")
        traffic.dump(self.root / f"{name}-pids.json", ids)

    def sample(self, target: str) -> None:
        """Передать исходный JSONL в архивный Runner.point и сохранить полную проверку."""
        import hashlib
        raw = Path(target + ".jsonl").read_bytes()
        require(hashlib.sha256(raw).hexdigest() == DIGESTS[target], "Изменилась трасса.")
        rows = list(map(json.loads, raw.splitlines()))
        n = 32 if target == "B-N32" else 0
        timeout = 15 if n else 35 if "Chat" in target else 95
        duration = 45 if n else 60 if "-X-" in target else 40
        self.point(target, rows, timeout, duration, concurrency=n)
        folder = self.root / target
        traffic.dump(folder / "integrity.json", verify(folder))

    def measure(self, target: str) -> None:
        """Запретить параллельный переход B, проверить процессы с обеих сторон."""
        with (self.parent / "state.lock").open("rb") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            current = read(self.parent / "state.json")
            require(current["status"] == "ready" and current["mode"] == "B" and current["token"] == self.original
                    and current["windows"][-1] == "B-D6", "Владелец B не готов.")
            with (self.parent / "owner.lock").open("rb") as owner_lock:
                try:
                    fcntl.flock(owner_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    pass
                else:
                    raise RuntimeError("Владелец B не работает.")
            folder = self.parent / "results/servers/001-B"
            self.identity(folder, target + "-before")
            self.servers.attach(folder, min(self.deadline, time.monotonic() + 10))
            try:
                self.sample(target)
            finally:
                self.identity(folder, target + "-after")
                dest = self.root / "servers" / folder.name
                dest.mkdir(parents=True, exist_ok=True)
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
        if command["target"] == "B-N32":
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

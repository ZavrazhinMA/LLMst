"""Изолированное подключение к готовой паре A. Существующий владелец не меняется."""

import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

import corpus
import load
import traffic
from servers import Servers, URLS
from repeat import LABEL, RESERVE, TRACE, require, verify
from control import Diagnostics as A, observe, read_batches, FRACTION, SEED
from post_clock import remaining
from runner import Runner
from timeline import iso

ROOT = Path("results").resolve()
STATE = Path("state.json")


class Attached(A):
    """Проверить живой воркер без владения процессами."""

    def attach(self, folder: Path, deadline: float) -> None:
        """Сверить сервер с зафиксированной командой и проверить готовность."""
        self._server_help = (folder.parent / "server-help.txt").read_text()
        self._router_help = (folder.parent / "router-help.txt").read_text()
        self.phase = "MIX-8192"
        self._commands = self._plan("A", "round_robin", False,
                                    ("--mem-fraction-static", str(FRACTION), "--chunked-prefill-size", "8192"), ())
        expected = {key: list(cmd) for key, cmd in self._commands.items()}
        require(json.loads((folder / "commands.json").read_text()) == expected, "Иные флаги сервера.")
        self._verify("w0", "A", deadline)
        info = json.loads((self._folder / "w0.json").read_text())["server"]
        require(info["enable_mixed_chunk"] and info["enable_forward_pass_metrics"] and info["random_seed"] == SEED
                and info["chunked_prefill_size"] == 8192, "Изменились параметры A.")
        self._http("router", "/readiness", deadline)

    @property
    def metrics(self) -> dict:
        """Записать все локальные метрики и роутер."""
        return {key: URLS[key] + "/metrics" for key in ("w0", "router")}

    def reset(self, deadline: float) -> None:
        """Очистить кэш на том же сервере."""
        self._http("w0", "/flush_cache", deadline, post=True)


def note(text: str) -> None:
    """Показать служебную стадию."""
    print(json.dumps(dict(event="stage", at=iso(time.time()), text=text), ensure_ascii=False), flush=True)


def workers(parent: Path, folder: Path, when: str) -> dict:
    """Сверить PID и открытые журналы обоих воркеров и роутера."""
    data = {}
    for key in ("w0", "router"):
        pid = int((folder / f"{key}.pid").read_text())
        log = folder / f"{key}.log"
        require(pid > 0 and log.samefile(f"/proc/{pid}/fd/1"), f"Изменён журнал {key}.")
        data[key] = (pid, log.stat().st_ino)
    traffic.dump(ROOT / f"workers-{when}.json", dict(parent=parent.name, path=str(folder), pids=data))
    return data


def measure(plan: dict) -> None:
    """Сохранить собственный архив и провести только ON-D под блокировкой штатного владельца."""
    parent = Path("..") / plan["parent"]
    require(plan["settings"] == json.loads((parent / "plan.json").read_text())["settings"], "Настройки не совпали.")
    with (parent / "state.lock").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        current = json.loads((parent / "state.json").read_text())
        require(current["status"] == "ready" and current["mode"] == "A" and current["token"] == plan["monitor_ok"]
                and current["windows"] == ["A-chunk-before-0","A-chunk-before-1","A-chunk-after-1","A-chunk-after-0","A-mixed-before-1"], "Ожидается A после MIX-8192 и текущий ОК.")
        deadline = min(current["deadline"], time.monotonic() + remaining(plan["settings"]))
        require(deadline - time.monotonic() >= RESERVE, "Недостаточно времени для продолжения.")
        r = Runner(dict(plan, route="all"), ROOT)
        r.mode, r.route, r.timer.route = "A", "A-extra", "A-extra"
        r.deadline = deadline - 90
        rows = list(map(json.loads, Path("A-mixed-before-1.jsonl").read_bytes().splitlines()))
        raw = "".join(map(traffic.line, rows)).encode()
        require(hashlib.sha256(raw).hexdigest() == TRACE, "Иная трасса.")
        if not r.demo:
            with (parent / "owner.lock").open("rb") as owner:
                try:
                    fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    pass
                else:
                    raise RuntimeError("Владелец A не работает.")
            r.servers = Attached(ROOT, plan["settings"]["model_dir"])
            folders = list((parent / "results" / "servers").glob("003-A"))
            require(len(folders) == 1, "Не найдены однозначные журналы A.")
            folder = folders[0]
            before = workers(parent, folder, "before")
            r.servers.attach(folder, min(r.deadline, time.monotonic() + 10))
        else:
            raise ValueError("Для этой серии нужна реальная VM.")
            r.servers.switch("A", r.deadline)
        note("Подтверждены готовность A и резерв продолжения.")
        require(r.can_spend(51), "Исчерпан допуск.")
        try:
            if r.demo:
                r.point(LABEL, rows, 35, 1)
            else:
                log = folder / "w0.log"
                begin = log.stat().st_size
                with observe(log, ROOT / LABEL):
                    r.point(LABEL, rows, 35, 1)
                traffic.dump(ROOT / LABEL / "prefill-log.json", read_batches(log))
                with log.open("rb") as source:
                    source.seek(begin)
                    (ROOT / LABEL / "decode.log").write_bytes(source.read())
            traffic.dump(ROOT / LABEL / "integrity.json", verify(ROOT / LABEL))
        finally:
            if not r.demo:
                require(before == workers(parent, folder, "after"), "Процессы изменились.")
                dest = ROOT / "servers" / folder.name
                dest.mkdir(parents=True)
                for path in folder.iterdir():
                    if path.is_file() and not path.is_symlink():
                        shutil.copyfile(path, dest / path.name)
        note("Подача и архив проверены. Владелец A оставлен на паузе.")


def serve() -> None:
    """Пережить потерю подключения клиента и оставить читаемый статус."""
    error = ""
    try:
        plan = json.loads(Path("plan.json").read_text())
        traffic.dump(ROOT / "manifest.json", plan)
        measure(plan)
    except BaseException as exc:
        error = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
    finally:
        traffic.dump(STATE, dict(status="failed" if error else "closed", error=error))


def main() -> None:
    """Разрешить один запуск и безопасное дочитывание."""
    os.umask(0o077)
    action = sys.argv[1]
    if action == "serve":
        serve()
        return
    if action == "run":
        ROOT.mkdir(mode=0o700)
        traffic.dump(STATE, dict(status="busy"))
        with Path("progress.jsonl").open("xb") as out, Path("owner.log").open("xb") as err:
            subprocess.Popen([sys.executable, "-B", "-u", "warm_worker.py", "serve"], stdin=subprocess.DEVNULL,
                             stdout=out, stderr=err, start_new_session=True)
    limit = time.monotonic() + 180
    with Path("progress.jsonl").open("rb") as source:
        while True:
            state = json.loads(STATE.read_text())
            while line := source.readline():
                if not line.endswith(b"\n"):
                    source.seek(-len(line), 1)
                    break
                event = json.loads(line)
                if event["event"] == "stage":
                    print(event["at"], event["text"], flush=True)
                if event["event"] == "log" and event["status"] != "NOTE":
                    print(event["end"] or event["start"], event["status"], event["name"], flush=True)
            if state["status"] != "busy":
                return
            require(time.monotonic() < limit, "Владелец не ответил. Нужна проверка.")
            time.sleep(.25)

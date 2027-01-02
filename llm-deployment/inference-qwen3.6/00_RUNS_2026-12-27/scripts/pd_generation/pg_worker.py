"""Изолированное подключение к готовой паре P. Существующий владелец не меняется."""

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
from p_live import Attached, audit
from pg_check import CUSHION, EF, LABEL, RESERVE, TRACE, require, verify
from rerun_plan import remaining
from runner import Runner
from timeline import iso

ROOT = Path("results").resolve()
STATE = Path("state.json")


def note(text: str) -> None:
    """Показать служебную стадию."""
    print(json.dumps(dict(event="stage", at=iso(time.time()), text=text), ensure_ascii=False), flush=True)


def workers(parent: Path, folder: Path, when: str) -> dict:
    """Сверить PID и открытые журналы обоих воркеров и роутера."""
    data = {}
    for key in ("w0", "w1", "router"):
        pid = int((folder / f"{key}.pid").read_text())
        log = folder / f"{key}.log"
        require(pid > 0 and log.samefile(f"/proc/{pid}/fd/1"), f"Изменён журнал {key}.")
        data[key] = (pid, log.stat().st_ino)
    audit(folder, ROOT / f"decode-{when}.json")
    traffic.dump(ROOT / f"workers-{when}.json", dict(parent=parent.name, path=str(folder), pids=data))
    return data


def measure(plan: dict) -> None:
    """Сохранить собственный архив и провести только G1.6 под блокировкой штатного владельца."""
    parent = Path("..") / plan["parent"]
    require(plan["settings"] == json.loads((parent / "plan.json").read_text())["settings"], "Настройки не совпали.")
    with (parent / "state.lock").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        current = json.loads((parent / "state.json").read_text())
        require(current["status"] == "ready" and current["mode"] == "P" and current["token"] == plan["monitor_ok"]
                and {"P-D8", "P-X2"} <= set(current["done"]), "Ожидается ПД после D8/X2 и текущий ОК.")
        deadline = min(current["deadline"], time.monotonic() + remaining(plan["settings"]))
        require(deadline - time.monotonic() >= RESERVE, "Недостаточно времени до E/F.")
        r = Runner(dict(plan, route="all"), ROOT)
        r.mode, r.route, r.timer.route = "P", "P-extra", "P-extra"
        r.deadline = deadline - EF - CUSHION
        rows = corpus.trace("G", 1.6)
        raw = "".join(map(traffic.line, rows)).encode()
        require(hashlib.sha256(raw).hexdigest() == TRACE, "Иная трасса.")
        if not r.demo:
            with (parent / "owner.lock").open("rb") as owner:
                try:
                    fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    pass
                else:
                    raise RuntimeError("Владелец P не работает.")
            r.servers = Attached(ROOT, plan["settings"]["model_dir"])
            folders = list((parent / "results" / "servers").glob("*-P"))
            require(len(folders) == 1, "Не найдены однозначные журналы P.")
            folder = folders[0]
            before = workers(parent, folder, "before")
        else:
            raise ValueError("Для этой серии нужна реальная VM.")
            r.servers.switch("P", r.deadline)
        note("Подтверждены готовность P и резерв E/F.")
        require(r.can_spend(150), "Исчерпан допуск.")
        try:
            stats = r.point(LABEL, rows, 95, 40)
            stats["worker_coverage"] = bool(load._workers("C", stats["metrics"], 40))
            traffic.dump(ROOT / LABEL / "summary.json", stats)
            traffic.dump(ROOT / LABEL / "integrity.json", verify(ROOT / LABEL))
        finally:
            if not r.demo:
                require(before == workers(parent, folder, "after"), "Процессы изменились.")
                dest = ROOT / "servers" / folder.name
                dest.mkdir(parents=True)
                for path in folder.iterdir():
                    if path.is_file() and not path.is_symlink():
                        shutil.copyfile(path, dest / path.name)
        note("Подача и архив проверены. Владелец P оставлен на паузе.")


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
            subprocess.Popen([sys.executable, "-B", "-u", "pg_worker.py", "serve"], stdin=subprocess.DEVNULL,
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

"""Пошаговая повторная аренда двух H100 из Jupyter и терминала. По умолчанию имитация."""

import argparse
import fcntl
import io
import json
import os
import re
import shlex
import subprocess
import sys
import tarfile
import time
import tempfile
import uuid
from datetime import UTC, datetime
from pathlib import Path

from stand import notebook, traffic
from stand.rerun_archive import install, known_files
from stand.rerun_plan import POINTS, PROFILES, SWITCH, WINDOWS, choices, remaining

SETTINGS = Path(os.environ.get("RERUN_SETTINGS", Path(__file__).with_name("rerun-settings.json"))).expanduser().resolve()
MODULES = (*notebook.MODULES, "stages", "split", "p_live", "rerun_plan", "rerun_archive")
ACTIONS = ("preview", "prepare", "run", "status", "watch", "fetch", "finish")


def session_root(config: dict, settings: Path) -> Path:
    """Вернуть каталог сеансов относительно файла настроек."""
    output = Path(config["output"]).expanduser() if config["output"] else Path.home() / ".local/state/sglang-benchmarks"
    return (settings.expanduser().resolve().parent / output).resolve() / "rerun"


def create(root: Path, settings: dict) -> Path:
    """Зафиксировать код и настройки для всех точек в одном пакете без старого маршрута."""
    if remaining(settings) < choices("", [])["C"]:
        raise ValueError("Недостаточно времени даже на C/B-D8 и завершение.")
    prefix = "run-" if settings["live"] else "demo-"
    name = prefix + datetime.now(UTC).strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:8]
    directory = root / name
    directory.mkdir(mode=0o700)
    plan = dict(run_id=name, route="rerun", settings=settings, options={}, points=POINTS)
    traffic.dump(directory / "plan.json", plan)
    modules = {f"{m}.py": notebook.HERE / f"{m}.py" for m in MODULES}
    modules.update({"owner.py": notebook.HERE / "control.py", "control.py": notebook.HERE / "rerun_control.py",
                    "plan.json": directory / "plan.json"})
    host = directory / ".host"
    if not settings["live"]:
        host.mkdir(mode=0o700)
    with tarfile.open(directory / "source.tar.gz", "w:gz") as archive:
        for name, source in modules.items():
            body = source.read_bytes()
            info = tarfile.TarInfo(name)
            info.size = len(body)
            archive.addfile(info, io.BytesIO(body))
            if not settings["live"]:
                (host / name).write_bytes(body)
    if settings["live"]:
        notebook.access(settings, directory.name, (directory / "source.tar.gz").read_bytes())
    return directory


def connect(directory: Path, settings: dict, script: str) -> tuple[list[str], Path]:
    """Адресовать ровно один ранее подготовленный сеанс."""
    if not settings["live"]:
        return [sys.executable, "-B", "-u", script], directory / ".host"
    python = settings["python"]
    env = f'PATH={shlex.quote(str(Path(python).parent))}:"$PATH" ' if python.startswith("/") else ""
    command = f"cd sglang-runs/{directory.name} && umask 077 && " + env + shlex.join([python, "-B", "-u", script])
    return notebook.ssh(settings) + [command], directory


def exchange(directory: Path, settings: dict, command: dict) -> dict:
    """Читать только новые полные события и показывать стадии без аналитики."""
    cmd, cwd = connect(directory, settings, "control.py")
    with (directory / "console.log").open("ab") as log:
        payload = traffic.line(dict(command=command, offset=log.tell())).encode()
        with subprocess.Popen(cmd, cwd=cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
            try:
                proc.stdin.write(payload)
                proc.stdin.close()
                for line in proc.stdout:
                    if not line.endswith(b"\n"):
                        break
                    event = json.loads(line)
                    if event["event"] == "state":
                        if proc.wait() == 0:
                            return event
                        break
                    log.write(line)
                    log.flush()
                    if event["event"] == "log" and event["status"] != "NOTE":
                        print(event["end"] or event["start"], event["status"], event["name"], event["details"], flush=True)
            finally:
                if proc.poll() is None:
                    proc.terminate()
    raise RuntimeError("Управление прервано. Проверьте status и watch до следующего запуска.")


def fetch(directory: Path, settings: dict) -> dict:
    """Забрать недостающие записи в том числе между замерами, проверить копию до продолжения."""
    print("Выгрузка и сверка", directory, flush=True)
    known = known_files(directory)
    cmd, cwd = connect(directory, settings, "rerun_archive.py")
    with tempfile.TemporaryFile() as raw:
        subprocess.run(cmd, cwd=cwd, input=json.dumps(known).encode(), stdout=raw, check=True, timeout=300)
        raw.seek(0)
        state = install(directory, raw, known)
    if state["status"] in ("closed", "failed"):
        (directory / ".saved").touch()
    print("Копия проверена", directory, flush=True)
    return state


def display(state: dict) -> None:
    """Показать переходы и требуемый запас времени без интерпретации результатов."""
    if state["status"] == "unstarted":
        print("Пакет передан, запуск C не получен. Повторите prepare C в том же сеансе.")
        return
    print(state["status"], "· схема", state.get("mode") or "подготовка", "· до резерва закрытия", state["remaining"], "с")
    if state["status"] == "ready":
        for target, budget in state["choices"].items():
            warning = "· не помещается" if budget > state["remaining"] else ""
            print("prepare" if target in SWITCH else "run", target, "· с учётом пар", budget, "с", warning)
        if "B" in state["choices"]:
            print("Переход на B закрывает выбор дополнительных точек C.")
        if state["choices"]:
            print("Пауза. Только после ОК мониторинга укажите --monitor-ok", state["token"])
        else:
            print("Программа завершена. Закройте процессы командой finish.")
    if state["status"] in ("closed", "failed"):
        print("Проверьте архив. Завершите платную аренду отдельно у провайдера.")


def execute(action: str, target: str = "", *, monitor_ok: str = "", settings: str | Path = SETTINGS) -> dict:
    """Выполнить один явный шаг с блокировкой команд в разных ядрах и терминалах."""
    config = json.loads(Path(settings).expanduser().read_text())
    if action not in ACTIONS or (action == "prepare" and target not in SWITCH) or (action == "run" and target not in POINTS):
        raise ValueError("Проверьте команду и имя точки.")
    live = config["live"]
    if type(live) is not bool:
        raise ValueError("Укажите явно live как true или false.")
    print("VM · " + config["target"] if live else "ИМИТАЦИЯ · без SSH и GPU", flush=True)
    root = session_root(config, Path(settings))
    if action == "preview":
        print(root, "· до резерва закрытия", int(remaining(config)), "с")
        for mode, keys in PROFILES.items():
            if not target or target == mode:
                print(f"prepare {mode} · до {SWITCH[mode]} с по смете")
                for key in keys:
                    print(f"run {mode}-{key} · подача {WINDOWS[key][0]} с · резерв {WINDOWS[key][2]} с")
        return {}
    first = action == "prepare" and target == "C"
    step = action in ("prepare", "run")
    if step and not first and not re.fullmatch("[0-9a-f]{8}", monitor_ok):
        raise ValueError("Нужно отдельное подтверждение мониторинга и текущая метка из status.")
    if first and monitor_ok:
        raise ValueError("Для первого запуска C метка не нужна.")
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    bookmark = root / (".live.json" if live else ".demo.json")
    with bookmark.with_suffix(".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Занято. Новая команда не поставлена в очередь.") from None
        directory = None
        if bookmark.exists():
            name = json.loads(bookmark.read_text())["run"]
            if not re.fullmatch(r"(run|demo)-\d{8}-\d{6}-[0-9a-f]{8}", name):
                raise ValueError("Некорректное имя сеанса.")
            directory = root / name
            old = json.loads((directory / "plan.json").read_text())["settings"]
            if first and (directory / ".saved").exists() and (not live or old["started_at"] != config["started_at"]):
                directory = None
            elif old != config:
                raise ValueError("Настройки изменились. Используйте настройки из plan.json текущего сеанса.")
        if first:
            if directory is None:
                directory = create(root, config)
                traffic.dump(bookmark, {"run": directory.name})
            elif (directory / "state.json").exists() or exchange(directory, config, {"action": "status"})["status"] != "unstarted":
                raise ValueError("Сеанс уже начат. Проверьте status или watch.")
            else:
                print("Повтор команды в том же подготовленном каталоге.", flush=True)
        elif directory is None:
            raise ValueError("Нет сеанса. Подготовьте C.")
        print(directory, flush=True)
        if step and not first:
            state = json.loads((directory / "state.json").read_text())
            if state.get("token") != monitor_ok or state["status"] != "ready":
                raise ValueError("Метка устарела или архив не получен. Выполните watch.")
        command = dict(action=action, target=target, monitor_ok=monitor_ok)
        state = exchange(directory, config, command)
        if action != "status" and state["status"] in ("ready", "closed", "failed"):
            started = time.monotonic()
            snapshot = fetch(directory, config)
            state["remaining"] -= int(time.monotonic() - started)
            if live:
                state["remaining"] = min(state["remaining"], int(remaining(config)))
            if snapshot["status"] != state["status"]:
                print("Состояние изменилось во время выгрузки. Проверьте watch.")
                state = exchange(directory, config, {"action": "status"})
        display(state)
        if state.get("error"):
            raise RuntimeError(state["error"])
        if step and state.get("refusal"):
            raise ValueError(state["refusal"])
        return state


def prompt(mode: str, *, settings: str | Path = SETTINGS) -> None:
    """Принять в ноутбуке одну команду для текущей схемы и вернуться без автоперехода."""
    parts = input("Одна команда, Enter для выхода: ").split()
    if not parts:
        return
    if len(parts) == 1 and parts[0] in ("status", "watch", "fetch", "finish"):
        execute(parts[0], settings=settings)
        return
    if len(parts) in (2, 3):
        action, target = parts[:2]
        if (action == "prepare" and target == mode) or (action == "run" and target.startswith(mode + "-")):
            execute(action, target, monitor_ok=parts[2] if len(parts) == 3 else "", settings=settings)
            return
    raise ValueError(f"Введите одну команду для схемы {mode} по образцу в ноутбуке.")


def main() -> None:
    """Вызвать те же отдельные команды без Jupyter."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--settings", type=Path, default=SETTINGS)
    commands = parser.add_subparsers(dest="action", required=True)
    for name in ACTIONS:
        command = commands.add_parser(name)
        if name in ("prepare", "run"):
            command.add_argument("target", choices=tuple(SWITCH) if name == "prepare" else POINTS)
            command.add_argument("--monitor-ok", default="")
    execute(**vars(parser.parse_args()))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError, tarfile.TarError) as exc:
        sys.exit(str(exc))

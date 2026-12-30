"""Управление серией A → C → B → E из Jupyter и терминала."""

import argparse
import fcntl
import json
import math
import re
import shlex
import shutil
import subprocess
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path

from stand import notebook
from stand.report import block, mtp_acceptance, overview, reasoning_values, save_report, show_num
from stand.schedule import MTP_BUDGET, REASON_BUDGET, allocation

HERE = Path(__file__).resolve().parent
MODES = tuple("ACBE")
EXTRA = ("control", "stages")


def prepare(session: notebook.Session, root: Path) -> Path:
    """Сохранить программу на Mac и передать её один раз до первого замера."""
    if session.required_time() > allocation(session.settings, "all"):
        raise ValueError("Недостаточно времени на обязательные этапы all и закрытие.")
    prefix = "run-" if session.live else "demo-"
    name = prefix + datetime.now(UTC).strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:8]
    directory = root / name
    directory.mkdir(mode=0o700)
    print("Каталог", directory, flush=True)
    plan = dict(route="all", options={}, settings=session.settings, run_id=name)
    package = notebook.payload(plan, EXTRA)
    (directory / "source.tar.gz").write_bytes(package)
    (directory / "plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2))
    if session.live:
        notebook.access(session.settings, name, package)
    else:
        host = directory / ".host"
        host.mkdir(mode=0o700)
        for module in (*notebook.MODULES, *EXTRA):
            shutil.copyfile(notebook.HERE / f"{module}.py", host / f"{module}.py")
        shutil.copyfile(directory / "plan.json", host / "plan.json")
    return directory


def connect(session: notebook.Session) -> tuple[list[str], Path]:
    """Адресовать рабочую папку сеанса через штатное соединение или локальную имитацию."""
    directory = session.directory
    if not session.live:
        return [sys.executable, "-B", "-u", "control.py"], directory / ".host"
    python = session.settings["python"]
    command = (f"cd sglang-runs/{directory.name} && umask 077 && "
               f'PATH={shlex.quote(str(Path(python).parent))}:"$PATH" '
               + shlex.join([python, "-B", "-u", "control.py"]))
    return notebook.ssh(session.settings) + [command], HERE


def read_points(directory: Path) -> list[dict]:
    """Прочитать только полностью записанные результаты, в том числе из другого ядра."""
    if (directory / ".saved").exists():
        return sorted((json.loads(p.read_text()) for p in directory.glob("*/summary.json")), key=lambda p: p["order"])
    path = directory / "live.jsonl"
    if not path.is_file():
        return []
    with path.open() as file:
        return [json.loads(row) for row in file if row.endswith("\n")]


def restore(directory: Path) -> None:
    """После обрыва восстановить оба локальных журнала из полных строк console.log."""
    when_interrupted = directory / ".reading"
    if when_interrupted.exists() and (directory / "console.log").is_file():
        files = {"point": "live.jsonl", "log": "live-timeline.jsonl"}
        records = {key: [] for key in files}
        with (directory / "console.log").open("rb+") as source:
            while line := source.readline():
                if not line.endswith(b"\n"):
                    source.truncate(source.tell() - len(line))
                    break
                event = json.loads(line)
                if event["event"] == "point":
                    line = (json.dumps(event["point"], ensure_ascii=False) + "\n").encode()
                records[event["event"]].append(line)
        for key, name in files.items():
            path = directory / name
            temp = path.with_suffix(".tmp")
            temp.write_bytes(b"".join(records[key]))
            temp.replace(path)
    when_interrupted.touch()


def brief(point: dict, points: list[dict] | None = None) -> None:
    """Показать основные показатели без вывода длинных массивов в терминал."""
    if "reasoning" in point:
        name = point["label"].rsplit("-", 1)[0] + "-off"
        base = next((p for p in points or [] if p["label"] == name), None)
        arm, full, thought, first, end, start_ratio, end_ratio, matched, length, errors = reasoning_values(point, base)
        print(f"{arm} · полных {full} · с рассуждением {thought} · медиана до текста {first} с · до конца {end} с · "
              f"лимит токенов {length} · ошибок {errors}", flush=True)
        if arm != "OFF":
            print(f"  Относительно OFF · до текста {start_ratio} · до конца {end_ratio} · пар {matched}", flush=True)
        return
    print(f"{point['label']} · {point['count']}/{point['expected']} · {point['output_tps']} ток/с · "
          f"ошибок {point['errors']} · удержание N {point['saturation'].get('held', '—')}")
    for name, group in point["groups"].items():
        if "mtp" in point:
            data = point["mtp"]
            speed = data["speed"][name]
            accepted = mtp_acceptance(data["acceptance"].get(name)) if data["arm"] == "ON" else "MTP OFF"
            print(f"  {name} · медиана {show_num(speed['median_tps'])} ток/с "
                  f"({speed['n']}/{group['tasks']}) · {accepted}", flush=True)
            continue
        print(f"  {name} · в срок {group['timely']}/{group['tasks']} · p95 до текста {group['ttft']} с · "
              f"до конца {group['e2e']} с · пауза {group['gap']} с", flush=True)


def exchange(session: notebook.Session, command: dict) -> dict:
    """Продолжить чтение событий с последнего байта без повторной подачи запросов."""
    cmd, cwd = connect(session)
    state = None
    with (session.directory / "console.log").open("ab") as log:
        request = dict(command=command, offset=log.tell())
        with subprocess.Popen(cmd, cwd=cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
            try:
                proc.stdin.write((json.dumps(request, allow_nan=False) + "\n").encode())
                proc.stdin.close()
                for line in proc.stdout:
                    if not line.endswith(b"\n"):
                        break
                    event = json.loads(line)
                    if event["event"] == "state":
                        state = event
                        break
                    log.write(line)
                    log.flush()
                    session.receive(event)
                    if event["event"] == "point":
                        brief(event["point"], session.points)
                if proc.wait() or not state:
                    raise RuntimeError("Ответ прерван. Проверьте status и watch до любой новой команды.")
            except BaseException:
                if proc.poll() is None:
                    proc.terminate()
                raise
    return state


def bookmark(session: notebook.Session) -> Path:
    """Вернуть путь к указателю сеанса для VM или локального симулятора."""
    root = Path(session.settings["output"]).expanduser().resolve()
    kind = "live" if session.live else "demo"
    return root / f".benchmark-{kind}.json"


def current(session: notebook.Session) -> Path | None:
    """Не присоединяться к другой машине или времени Rent."""
    path = bookmark(session)
    if not path.is_file():
        return None
    name = json.loads(path.read_text())["run"]
    if not re.fullmatch(r"(run|demo)-\d{8}-\d{6}-[0-9a-f]{8}", name):
        raise ValueError("Некорректное имя сеанса.")
    directory = path.parent / name
    old = json.loads((directory / "plan.json").read_text())["settings"]
    if old != session.settings:
        if session.live and old["started_at"] != session.settings["started_at"]:
            return None
        raise ValueError("Изменились настройки сеанса. Проверьте рабочую копию settings.json.")
    return directory


def preview(mode: str) -> None:
    """Проверить рабочую копию без подключения и показать границы одного Run All."""
    session = notebook.session("all")
    directory = current(session)
    print("РЕАЛЬНАЯ VM · " + session.settings["target"] if session.live else "ИМИТАЦИЯ · без SSH и GPU")
    print("Рабочая папка", HERE)
    print("Пауза из второго терминала", shlex.join(["python3", "-B", str(HERE / "benchmark.py"), "pause"]))
    if directory:
        print("Общий сеанс", directory)
    elif mode != "A":
        raise ValueError("Нет сеанса A. Проверьте рабочую папку.")
    for label, seconds, *_ in session.steps:
        if label.startswith(mode + " ·"):
            print(f"{seconds:4d} с   {label}")
    print(f"После {mode} переключение вручную. Резерв на закрытие 12 мин.")


def archive(session: notebook.Session) -> None:
    """Забрать сырые данные и перестроить отчёт без второго запуска модели."""
    if session.live:
        session.recover()
    else:
        shutil.copytree(session.directory / ".host" / "results", session.directory, dirs_exist_ok=True)
        session.points = notebook.replay(session.directory)
    (session.directory / ".saved").touch()
    print("Архив на Mac", session.directory, "· замеров", len(session.points))


def perform(session: notebook.Session, command: dict) -> None:
    """Принять результаты одной команды и обновить общий отчёт."""
    directory = session.directory
    restore(directory)
    session.points = read_points(directory)
    state = exchange(session, command)
    (directory / ".reading").unlink()
    status = state["status"]
    if status in {"closed", "failed"}:
        print("Сеанс закрыт." if status == "closed" else "Ошибка владельца процессов. Проверьте GPU и owner.log.")
        if (directory / ".saved").exists():
            print("Архив уже на Mac", directory)
        elif command["action"] in {"finish", "fetch"}:
            archive(session)
        else:
            print("Архив ещё не забран. Проверьте остаток времени и выполните fetch.")
    else:
        free = state["remaining"] - state.get("reserve", 0)
        if status == "ready":
            arm = f" · MTP {state['mtp_arm']}" if state.get("mtp_arm") else ""
            print(f"ready · схема {state.get('mode') or 'старт'}{arm} · до закрытия {state['remaining']} с · "
                  f"запас сверх плана {free} с · следующая {state.get('next') or 'finish'}")
            if state.get("mode") == "E" and not state.get("next") and free >= MTP_BUDGET:
                if free >= REASON_BUDGET + MTP_BUDGET:
                    print("Перед MTP доступна команда reasoning на E · по 10 запросов OFF и ON.")
                print("До finish доступна отдельная команда mtp. Она завершит работу на E и перейдёт на A.")
        elif status == "paused":
            print(f"paused · перед {state['before']} · до закрытия {state['remaining']} с · "
                  "продолжить через resume или завершить через finish")
        else:
            pending = " · пауза запрошена" if state.get("pause_requested") else ""
            print(f"{status} · {state.get('command', {})}{pending} · ждите завершения через watch")
        if command["action"] == "status" and session.points:
            brief(session.points[-1], session.points)
        if command["action"] == "fetch":
            raise ValueError("Сеанс активен. Для просмотра используйте status, для закрытия и выгрузки finish.")
    if state.get("error"):
        raise RuntimeError(state["error"])
    if state.get("refusal") and command["action"] in {"run", "add", "repeat", "mtp", "reasoning", "resume"}:
        raise ValueError(state["refusal"])


def execute(action: str, **fields) -> None:
    """Сериализовать управление из разных ядер и терминалов на Mac."""
    if action in {"run", "add", "repeat"} and fields.get("mode") not in MODES:
        raise ValueError("Нужна схема A, C, B или E.")
    if action == "add":
        level = fields.get("level")
        if type(level) not in (int, float) or not math.isfinite(level) or level <= 0:
            raise ValueError("Уровень должен быть положительным числом.")
        if fields.get("profile") not in ("N", "D", "G", "Chat", "X"):
            raise ValueError("Выберите N, D, G, Chat или X.")
        for key in ("count", "seconds"):
            value = fields.get(key)
            if value is not None and (type(value) is not int or value < 1):
                raise ValueError(f"{key} должен быть положительным целым числом.")
    session = notebook.session("all")
    if action == "pause":
        # Занятый клиент держит блокировку журнала до конца замера. Пауза не читает и не пишет этот журнал.
        session.directory = current(session)
        if not session.directory:
            raise ValueError("Нет сеанса в этой рабочей копии. Проверьте запуск A.")
        cmd, cwd = connect(session)
        result = subprocess.run(cmd, cwd=cwd, input=json.dumps({"command": {"action": "pause"}}) + "\n",
                                text=True, capture_output=True, timeout=25)
        if result.returncode:
            raise RuntimeError(result.stderr.strip() or "Нет подтверждения паузы. Проверьте status.")
        print(session.directory.name, result.stdout.strip())
        return
    path = bookmark(session)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            if action == "status":
                print("Команда выполняется. Последние полученные результаты на Mac")
                show()
                return
            raise RuntimeError("Выполняется другая команда. Новая не поставлена в очередь.") from None
        directory = current(session)
        start = action == "run" and fields["mode"] == "A"
        if directory is None or (start and not session.live and (directory / ".saved").exists()):
            if not start:
                raise ValueError("Сеанс не найден. Начните с run A в той же рабочей копии.")
            directory = prepare(session, path.parent)
            temp = path.with_suffix(".tmp")
            temp.write_text(json.dumps({"run": directory.name}))
            temp.replace(path)
        session.directory = directory
        print("РЕАЛЬНАЯ VM" if session.live else "ИМИТАЦИЯ", directory, flush=True)
        try:
            perform(session, dict(action=action, **fields))
        finally:
            if session.points:
                save_report(directory, session.points)
                print("Отчёт", directory / "report.html")


def run(mode: str) -> None:
    """Запустить только выбранную очередную схему."""
    execute("run", mode=mode)


def add(mode: str, profile: str, level: float, *, count: int | None = None, seconds: int | None = None) -> None:
    """Добавить замер с заданным числом запросов или длительностью подачи."""
    execute("add", mode=mode, profile=profile, level=level, count=count, seconds=seconds)


def repeat(mode: str) -> None:
    """Повторить последний замер на тех же входах в новом каталоге."""
    execute("repeat", mode=mode)


def pause() -> None:
    """Запросить паузу из свободного ядра или другой оболочки между замерами."""
    execute("pause")


def resume() -> None:
    """Продолжить прерванную серию без повтора уже записанных замеров."""
    execute("resume")


def reasoning() -> None:
    """После основной серии E сравнить задержки OFF и ON до перехода к MTP."""
    execute("reasoning")
    if "ipykernel" in sys.modules:
        show("reasoning")


def mtp() -> None:
    """Запустить после E только дополнительную серию OFF и ON на одной карте."""
    execute("mtp")


def show(mode: str | None = None) -> None:
    """Обновить таблицы и графики из общей локальной копии без нагрузки и SSH."""
    session = notebook.session("all")
    directory = current(session)
    if not directory:
        print("Сеанс ещё не начат.")
        return
    points = read_points(directory)
    selected = [p for p in points if mode is None or ("MTP" if "mtp" in p else p["mode"]) == mode]
    if mode == "reasoning":
        selected = [p for p in points if "reasoning" in p]
    print("РЕАЛЬНАЯ VM" if session.live else "ИМИТАЦИЯ", directory.name, "· замеров", len(selected))
    if not selected:
        return
    brief(selected[-1], points)
    if "ipykernel" in sys.modules:
        notebook.render(block(selected, "Результаты · все завершённые замеры", figures=False))
        if mode != "reasoning":
            notebook.render(overview(selected if mode == "MTP" else points))
        for point in selected:
            notebook.render(f'<details><summary>{point["label"]} · графики и показатели</summary>'
                            + block([point], point["label"]) + "</details>")
    print("Общий отчёт", directory / "report.html")


def main() -> None:
    """Дать те же команды из Python CLI, без установки Jupyter."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for name in ("run", "repeat", "add"):
        cmd = commands.add_parser(name)
        cmd.add_argument("mode", choices=MODES)
        if name == "add":
            cmd.add_argument("profile", choices=("N", "D", "G", "Chat", "X"))
            cmd.add_argument("level", type=float)
            cmd.add_argument("--count", type=int)
            cmd.add_argument("--seconds", type=int)
    for name in ("status", "watch", "finish", "fetch"):
        commands.add_parser(name)
    commands.add_parser("pause", help="приостановить серию после текущего замера, сохранив модель")
    commands.add_parser("resume", help="продолжить с места паузы")
    commands.add_parser("reasoning", help="на прогретой E сравнить задержки OFF/ON с резервом на MTP")
    commands.add_parser("mtp", help="после E перейти на одну H100 и сравнить OFF/ON при N=1,16,64")
    args = vars(parser.parse_args())
    execute(**args)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, OSError, subprocess.SubprocessError) as exc:
        sys.exit(str(exc))

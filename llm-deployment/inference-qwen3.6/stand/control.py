"""Владелец SGLang и короткие команды из терминала или ноутбука в каталоге одного сеанса."""

import fcntl
import json
import os
import signal
import subprocess
import sys
import time
import traceback
from contextlib import contextmanager
from pathlib import Path

from stages import Rejected, Stages
from timeline import SessionClosed

STATE = Path("state.json")
PROGRESS = Path("progress.jsonl")
ALIVE = Path("owner.lock")


class StopRequested(BaseException):
    """Прервать и штатные повторы GET, обрабатывающие сетевые ошибки OSError."""


@contextmanager
def locked():
    """Исключить параллельную запись команды и смену состояния."""
    with Path("state.lock").open("a") as file:
        fcntl.flock(file, fcntl.LOCK_EX)
        yield


def read_state() -> dict:
    """Прочитать последний полный снимок."""
    return json.loads(STATE.read_text())


def publish(**fields) -> None:
    """Опубликовать новый снимок целиком."""
    temp = STATE.with_suffix(".tmp")
    temp.write_text(json.dumps(fields, ensure_ascii=False))
    temp.replace(STATE)


def alive() -> bool:
    """Проверить владение блокировкой без доверия номеру процесса."""
    with ALIVE.open("a") as file:
        try:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def launch() -> None:
    """Запустить единственного владельца без привязки к SSH или ядру Jupyter."""
    with ALIVE.open("a") as lock, PROGRESS.open("xb") as log, Path("owner.log").open("xb") as errors:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        subprocess.Popen([sys.executable, "-B", "-u", "control.py", "serve"], stdin=subprocess.DEVNULL,
                         stdout=log, stderr=errors, start_new_session=True, pass_fds=(lock.fileno(),))


def request_pause() -> str:
    """Пометить только выполняемую команду без второй очереди и без воздействия на процессы."""
    with locked():
        if not STATE.exists() or not alive():
            raise Rejected("Нет работающего управляющего процесса. Проверьте status.")
        state = read_state()
        if state["status"] == "paused":
            return f"Уже на паузе перед {state['before']}. Доступны resume и finish."
        if state["status"] == "ready":
            return "Серия уже завершена. Новых замеров без команды не будет."
        if state["status"] != "busy" or state["command"]["action"] == "finish":
            raise Rejected("Сеанс закрывается. Пауза недоступна.")
        state["pause_requested"] = True
        publish(**state)
        return "Запрос принят. Текущий замер или запуск модели завершится. Дождитесь paused или ready."


def pause_boundary(runner: Stages, before: str, cost: int) -> None:
    """Сохранить ход команды на сервере и дождаться продолжения, закрытия или общего срока."""
    with locked():
        state = read_state()
        if not state.get("pause_requested"):
            return
        runner.note(f"Пауза перед {before}. Модель не переключаем. Время аренды идёт.")
        publish(status="paused", command=state["command"], before=before, cost=cost, **runner.state())
    while True:
        time.sleep(.2)
        with locked():
            state = read_state()
            if time.monotonic() >= runner.deadline or state["command"]["action"] == "finish":
                publish(status="closing", **runner.state())
                raise SessionClosed("Сеанс завершён на паузе.")
            if state["status"] == "busy":
                if state.get("pause_requested"):
                    publish(status="paused", command=state["command"], before=before, cost=cost, **runner.state())
                    continue
                if not runner.can_spend(cost):
                    publish(status="paused", command=state["command"], before=before, cost=cost,
                            refusal="Резерв исчерпан. Выполните finish.", **runner.state())
                    continue
                runner.note(f"Продолжаем с {before}.")
                return


def submit(command: dict) -> None:
    """Передать одну команду без очереди будущих переключений."""
    with locked():
        if not STATE.exists():
            if command != {"action": "run", "mode": "A"}:
                raise Rejected("Сначала запустите A.")
            publish(status="busy", command=command)
            launch()
            return
        state = read_state()
        if state["status"] in {"closed", "failed"} and command["action"] == "finish":
            return
        if state["status"] == "paused":
            if command["action"] not in {"resume", "finish"}:
                raise Rejected("Сеанс на паузе. Доступны resume и finish.")
            if not alive():
                raise Rejected("Управляющий процесс завершился. Проверьте status.")
            if command["action"] == "finish":
                state["command"] = command
            elif time.monotonic() + state["reserve"] + state["cost"] > state["deadline"]:
                raise Rejected("После паузы не хватает времени с учётом обязательных этапов. Выполните finish.")
            state.update(status="busy", refusal="")
            publish(**state)
            return
        if command["action"] == "resume":
            raise Rejected("Нет приостановленной серии. Проверьте status и дождитесь paused.")
        if state["status"] != "ready":
            raise Rejected("Сеанс занят или закрыт. Проверьте status. Команда не поставлена в очередь.")
        if not alive():
            raise Rejected("Управляющий процесс завершился. Проверьте owner.log и заберите архив.")
        state.update(status="busy", command=command, refusal="")
        publish(**state)


def operate(runner: Stages) -> None:
    """Ждать следующую явную команду до предела времени, даже если SSH отключился."""
    while True:
        with locked():
            state = read_state()
            if time.monotonic() >= runner.deadline:
                publish(status="closing", **runner.state())
                runner.note("Исчерпан бюджет измерений. Закрываю процессы без перехода к следующей схеме.")
                return
            command = state.get("command")
            if command and command["action"] == "finish":
                publish(status="closing", **runner.state())
                return
        if not command:
            time.sleep(.25)
            continue
        refusal = ""
        try:
            if command["action"] == "run":
                runner.series(command["mode"])
            elif command["action"] == "reasoning":
                runner.reasoning()
            elif command["action"] == "mtp":
                runner.mtp()
            elif command["action"] in {"add", "repeat"}:
                runner.extra(command)
            else:
                raise Rejected("Неизвестная команда.")
        except SessionClosed as exc:
            runner.note(str(exc))
            return
        except Rejected as exc:
            refusal = str(exc)
            runner.note(f"Команда отклонена. {refusal}")
        with locked():
            publish(status="ready", refusal=refusal, **runner.state())


def serve() -> None:
    """Сохранить результат и закрыть только свои группы при остановке или ошибке."""
    def interrupt(signum: int, frame: object) -> None:
        """Обработать адресную аварийную остановку."""
        raise StopRequested(f"Сигнал {signum}")

    runner = None
    error = ""
    try:
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, interrupt)
        plan = json.loads(Path("plan.json").read_text())
        root = Path("results").resolve()
        root.mkdir(mode=0o700)
        (root / "manifest.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2))
        runner = Stages(plan, root, pause_boundary)
        with locked():
            publish(**read_state(), **runner.state())
        try:
            operate(runner)
        finally:
            runner.servers.close()
            runner.note("Процессы закрыты. Заберите архив. Платная аренда завершается у провайдера отдельно.")
    except BaseException as exc:
        error = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
    finally:
        with locked():
            publish(status="failed" if error else "closed", error=error, **(runner.state() if runner else {}))


def stream(offset: int, wait: bool) -> None:
    """Передать только недостающие полные события и последнее состояние."""
    with PROGRESS.open("rb") as file:
        if not 0 <= offset <= os.fstat(file.fileno()).st_size:
            raise RuntimeError("Журнал сеанса расходится с локальной копией.")
        file.seek(offset)
        while True:
            state = read_state()
            if state["status"] in {"ready", "busy", "closing"} and not alive():
                state.update(status="failed", error="Потерян управляющий процесс. Проверьте owner.log и GPU.")
            while line := file.readline():
                if not line.endswith(b"\n"):
                    file.seek(-len(line), 1)
                    break
                sys.stdout.buffer.write(line)
            sys.stdout.buffer.flush()
            if not wait or state["status"] not in {"busy", "closing"}:
                break
            time.sleep(.25)
    state["remaining"] = int(state.get("deadline", time.monotonic()) - time.monotonic())
    print(json.dumps({"event": "state", **state}, ensure_ascii=False))


def main() -> None:
    """Читать только запрос указанного сеанса, без сетевого порта управления."""
    os.umask(0o077)
    if sys.argv[1:] == ["serve"]:
        serve()
        return
    request = json.loads(sys.stdin.readline())
    command = request["command"]
    if command["action"] == "pause":
        print(request_pause())
        return
    if command["action"] not in {"status", "watch", "fetch"}:
        submit(command)
    stream(request["offset"], command["action"] not in {"status", "fetch"})


if __name__ == "__main__":
    try:
        main()
    except Rejected as exc:
        sys.exit(str(exc))

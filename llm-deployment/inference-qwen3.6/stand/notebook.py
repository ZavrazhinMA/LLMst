"""Запуск из Jupyter. На VM передаётся только код эксперимента и выбранная конфигурация."""

import io
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import uuid
from datetime import UTC, datetime
from html import escape
from pathlib import Path

from .report import block, overview, pairs, save_report
from .schedule import CLOSE, SETUP, allocation, basic_cost, itinerary

HERE = Path(__file__).resolve().parent
MODULES = ("runner", "servers", "timeline", "traffic", "measure", "corpus", "load", "options", "schedule", "simulator")


def render(html: str) -> None:
    """Вывести интерактивный фрагмент только в Jupyter."""
    if "ipykernel" in sys.modules:
        from IPython.display import HTML, display
        display(HTML(html))


def ssh(settings: dict) -> list[str]:
    """Не хранить ключи в ноутбуке, использовать SSH config или открытый master-сокет."""
    target = settings["target"]
    if not re.fullmatch(r"(?:[a-zA-Z0-9_][\w.-]*@)?[a-zA-Z0-9][\w.-]*", target):
        raise ValueError("Укажите псевдоним SSH или user@host без опций")
    cmd = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=12", "-o", "StrictHostKeyChecking=yes",
           "-o", "ServerAliveInterval=10", "-o", "ServerAliveCountMax=3", "-o", "ClearAllForwardings=yes"]
    if settings.get("socket"):
        cmd += ["-S", str(Path(settings["socket"]).expanduser()), "-o", "ProxyCommand=false"]
    if settings.get("port"):
        cmd += ["-p", str(int(settings["port"]))]
    return cmd + [target]


def fetch(settings: dict, directory: Path) -> None:
    """Скачать каталог сессии по SSH, исключая ссылки и пути за его пределами."""
    if not re.fullmatch(r"run-[a-zA-Z0-9-]+", directory.name):
        raise ValueError("Нужно имя каталога run-…")
    command = f"cd sglang-runs/{directory.name}/results && tar -czf - ."
    with tempfile.TemporaryFile() as raw:
        subprocess.run(ssh(settings) + [command], stdout=raw, timeout=540, check=True)
        raw.seek(0)
        with tarfile.open(fileobj=raw, mode="r:gz") as archive:
            for entry in archive:
                if entry.isdir():
                    continue
                target = (directory / entry.name).resolve()
                if not entry.isfile() or not target.is_relative_to(directory.resolve()):
                    raise ValueError(f"Недопустимый путь {entry.name}")
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(entry) as source, target.open("wb") as out:
                    shutil.copyfileobj(source, out)


def payload(plan: dict, extra: tuple[str, ...] = ()) -> bytes:
    """Упаковать только известные модули для воспроизводимости замера."""
    data = io.BytesIO()
    with tarfile.open(fileobj=data, mode="w:gz") as archive:
        for name in (*MODULES, *extra):
            archive.add(HERE / f"{name}.py", arcname=f"{name}.py")
        config = json.dumps(plan, ensure_ascii=False).encode()
        info = tarfile.TarInfo("plan.json")
        info.size = len(config)
        archive.addfile(info, io.BytesIO(config))
    return data.getvalue()


def access(settings: dict, run_id: str, package: bytes) -> list[str]:
    """Убедиться в правильном времени на VM и передать комплект без установки пакетов."""
    connection = ssh(settings)
    python = settings["python"]
    if python != "python3" and not re.fullmatch(r"/[A-Za-z0-9/_.+-]+", python):
        raise ValueError("Укажите python3 или полный путь к Python окружения SGLang")
    now = time.time()
    check = shlex.join([python, "-c", "import sys, time\nprint(sys.version_info[:2] >= (3,11), time.time())"])
    version, stamp = subprocess.check_output(connection + [check], text=True, timeout=35).split()
    if version != "True" or not now - 2 <= float(stamp) <= time.time() + 2:
        raise RuntimeError("Нужен Python ≥3.11 и синхронизированные часы VM и Mac")
    base = f"sglang-runs/{run_id}"
    create = f"umask 077 && mkdir -p sglang-runs && mkdir {base} && cd {base} && tar -xzf -"
    subprocess.run(connection + [create], input=package, check=True, timeout=60)
    bin_dir = f'PATH={shlex.quote(str(Path(python).parent))}:"$PATH" ' if python.startswith("/") else ""
    return connection + [f"umask 077 && cd {base} && {bin_dir}{python} -B -u runner.py plan.json results"]


class Session:
    """Один запуск выбранного маршрута без скрытых повторов."""

    def __init__(self, route: str, options: dict, settings: dict) -> None:
        """Собрать предстоящие операции без сети."""
        self.route, self.options, self.settings = route, options, settings
        self.steps = itinerary(route, options)
        self.live = settings.get("live") is True
        self.points = []
        self.directory = None

    def required_time(self) -> int:
        """Для общей программы защищать все виды нагрузок, уточнения выполнять при запасе."""
        if self.route == "all":
            return sum(basic_cost(step, self.route) for step in self.steps)
        return sum(step[1] for step in self.steps)

    def preview(self) -> None:
        """Показать порядок режимов, резерв времени и факт подключения."""
        print("РЕАЛЬНАЯ VM · " + self.settings["target"] if self.live else "ИМИТАЦИЯ · без SSH и GPU")
        print("Маршрут", self.route)
        for label, seconds, *_ in self.steps:
            print(f"{seconds:4d} с   {label}")
        planned = sum(step[1] for step in self.steps)
        available = allocation(self.settings, self.route)
        print(f"Опыты {planned // 60} мин {planned % 60:02} с. Доступно до {available:.0f} с. "
              "12 минут на закрытие оставлены отдельно.")
        if self.route == "all":
            print("Все четыре нагрузки на C, B, E. Основные замеры и переходы 96 мин, "
                  "уточнения D и G до 11 мин. Лимит аренды 3 ч или $20, что наступит раньше.")
            extra = self.settings.get("other_usd", 0)
            print(f"При прочих расходах ${extra:g} предельная цена пары с округлением вниз за час")
            for name, span in (("полная аренда", 10800), ("с уточнениями", SETUP + planned + CLOSE),
                               ("обязательная часть", SETUP + self.required_time() + CLOSE)):
                cents = int((20 - extra) * 360000 / span)
                print(f"  {name} ({span // 60} мин) до ${cents / 100:.2f}/ч")
            if self.live:
                print(f"Введённый тариф ${self.settings['pair_usd_hour']:.2f}/ч за обе карты.")
        if self.required_time() > available:
            raise ValueError("Недостаточно времени на обязательные замеры. Проверьте цену и время от начала аренды.")
        if planned > available:
            print("Запаса на все уточнения нет. Общие точки сохраняем для всех четырёх нагрузок.")

    def receive(self, event: dict) -> None:
        """Отобразить метки UTC и результаты сразу по завершении точки."""
        if event["event"] == "point":
            point = event["point"]
            self.points.append(point)
            with (self.directory / "live.jsonl").open("a") as out:
                print(json.dumps(point, ensure_ascii=False), file=out)
            compare = [pair for pair in pairs(self.points) if pair[1] is point]
            selected = list(compare[-1][:2]) if compare else [point]
            render(block(selected, "Ход измерений · секунды от старта"))
        elif event["event"] == "log":
            timestamp = event["end"] or event["start"]
            print(timestamp, event["status"], event["name"], event["details"], flush=True)
            with (self.directory / "live-timeline.jsonl").open("a") as out:
                print(json.dumps(event, ensure_ascii=False), file=out)
            if event["status"] == "END" and event["name"].startswith("Замер") and event["links"]:
                render(" · ".join(f'<a href="{escape(url)}">{key} в Grafana</a>' for key, url in event["links"].items()))

    def run(self) -> list[dict]:
        """Запустить весь маршрут и собрать отчёт также при частичном результате."""
        if self.directory is not None:
            raise RuntimeError("Сеанс уже запускался. Для повторной выгрузки используйте plan.recover()")
        seconds = allocation(self.settings, self.route)
        if self.required_time() > seconds:
            raise RuntimeError("Недостаточно времени на выбранную программу")
        run_id = datetime.now(UTC).strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:8]
        name = ("run-" if self.live else "demo-") + run_id
        root = Path(self.settings.get("output", "~/sglang-runs")).expanduser().resolve()
        self.directory = root / name
        self.directory.mkdir(mode=0o700, parents=True)
        print("Каталог", self.directory, flush=True)
        plan = dict(route=self.route, options=self.options, settings=self.settings, run_id=name)
        package = payload(plan)
        (self.directory / "source.tar.gz").write_bytes(package)
        config = self.directory / "plan.json"
        config.write_text(json.dumps(plan, ensure_ascii=False, indent=2))
        if self.live:
            command = access(self.settings, name, package)
            print(f"На VM ~/sglang-runs/{name}/results", flush=True)
        else:
            command = [sys.executable, "-B", "-u", str(HERE / "runner.py"), str(config), str(self.directory)]
        path = self.directory / "console.log"
        try:
            with path.open("w") as log, subprocess.Popen(command, stdout=subprocess.PIPE,
                                                        stderr=subprocess.STDOUT, text=True) as proc:
                try:
                    for raw in proc.stdout:
                        log.write(raw)
                        log.flush()
                        try:
                            message = json.loads(raw)
                        except ValueError:
                            print(raw.rstrip())
                        else:
                            if isinstance(message, dict) and "event" in message:
                                self.receive(message)
                except BaseException:
                    proc.terminate()
                    raise
                if proc.wait() != 0:
                    raise RuntimeError(f"Исполнение прервано. Проверьте {path}")
        finally:
            save_report(self.directory, self.points)
            if self.live:
                print("Загрузка данных. Аренда всё ещё оплачивается. После сверки архива завершите её у провайдера.")
                self.recover()
        print("Сохранено точек", len(self.points))
        return self.points

    def recover(self) -> None:
        """Повторить только получение данных, без перезапуска опытов."""
        if not self.live or self.directory is None:
            raise ValueError("Нет сессии на VM")
        fetch(self.settings, self.directory)
        self.points = replay(self.directory)
        print("Выгрузка завершена", self.directory)

    def compare(self) -> None:
        """Вывести сводку и одну ключевую пару, все пары доступны в HTML."""
        if not self.points:
            print("Нет завершённых точек. Смотрите журнал.")
            return
        render(block(self.points, "Итоги по классам", figures=False))
        render(overview(self.points))
        comparison = pairs(self.points)
        if comparison:
            preferred = [p for p in comparison if p[2] == "Контроль и изменение" or
                         p[2] == "Одинаковые входы" and p[1]["mode"] in ("E", "F", "P")]
            a, b, title = (preferred or comparison)[-1]
            render(block([a, b], title))
        diagnostics = self.directory / "diagnostics.json"
        if diagnostics.exists():
            print(diagnostics.read_text())
        print("Полный отчёт", self.directory / "report.html")


def session(route: str, *, options: dict | None = None) -> Session:
    """Подхватить явные настройки из каталога ноутбуков. Без них работает имитация."""
    settings = HERE.parent / "settings.json"
    return Session(route, options or {}, json.loads(settings.read_text()) if settings.exists() else {})


def replay(directory: Path | str) -> list[dict]:
    """Пересобрать отчёт с диска после закрытия VM."""
    directory = Path(directory).expanduser().resolve()
    summaries = directory.glob("*/summary.json")
    points = sorted((json.loads(file.read_text()) for file in summaries), key=lambda p: p["order"])
    save_report(directory, points)
    return points

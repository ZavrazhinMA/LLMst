"""Единая шкала UTC для notebook, сохранённых событий хоста и местной Grafana."""

import json
import time
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Iterator


class SessionClosed(Exception):
    """Штатно прекратить оставшиеся шаги при закрытии сеанса из паузы."""


def iso(epoch: float) -> str:
    """Сформировать метку UTC в миллисекундах."""
    return datetime.fromtimestamp(epoch, UTC).isoformat(timespec="milliseconds")


def links(start: float, end: float) -> dict[str, str]:
    """Показать фрагмент с 30 секундами контекста с обеих сторон."""
    base = "http://127.0.0.1:13000/d"
    interval = f"from={int(start * 1000) - 30000}&to={int(end * 1000) + 30000}&timezone=utc"
    return {
        "Две GPU": f"{base}/sglang-experiments/sglang-c2b7-jeksperimenty-na-dvuh-gpu?{interval}",
        "SGLang": f"{base}/llmkube-sglang/sglang-c2b7-monitoring-inferensa?{interval}",
        "GPU": f"{base}/Oxed_c6Wz/nvidia-dcgm-exporter-dashboard?{interval}",
    }


def emit(event: str, **fields) -> None:
    """Вывести одну запись для оболочки на Mac, не смешивая её с логами сервера."""
    print(json.dumps(dict(event=event, **fields), ensure_ascii=False, allow_nan=False), flush=True)


class Timeline:
    """Журнал ведётся на узле нагрузки, не зависит от времени передачи по SSH."""

    def __init__(self, path: Path, route: str, demo: bool) -> None:
        """Привязать события к одной программе и каталогу."""
        self.path = path
        self.route = route
        self.demo = demo

    def log(self, name: str, status: str, start: float, details: str = "") -> None:
        """Сохранить начало даже при последующем разрыве связи."""
        end = time.time()
        item = dict(name=name, route=self.route, demo=self.demo, status=status,
                    start=iso(start), details=details, end=iso(end) if status != "START" else None,
                    seconds=round(end - start, 3), links={} if self.demo else links(start, end))
        with (self.path / "timeline.jsonl").open("a") as out:
            print(json.dumps(item, ensure_ascii=False), file=out)
        if status != "START":
            text = f'{item["start"]} — {item["end"]} | {self.route} | {name} | {details} | {status} | {self.path.name}'
            with (self.path / "experiments.log").open("a") as out:
                print(("ИМИТАЦИЯ | " if self.demo else "") + text, file=out)
        try:
            emit("log", **item)
        except BrokenPipeError:
            if status != "ERROR":
                raise

    @contextmanager
    def interval(self, name: str, details: str = "") -> Iterator[None]:
        """Закрыть интервал с точным статусом и причиной незавершения."""
        start = time.time()
        self.log(name, "START", start, details)
        try:
            yield
        except SessionClosed as exc:
            self.log(name, "STOP", start, str(exc))
            raise
        except BaseException as exc:
            self.log(name, "ERROR", start, f"{details} · {type(exc).__name__} {exc}")
            raise
        self.log(name, "END", start, details)

    def note(self, text: str) -> None:
        """Пометить решение планировщика на шкале времени."""
        self.log("Решение", "NOTE", time.time(), text)

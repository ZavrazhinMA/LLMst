"""Дозагрузка проверяемых копий между замерами без повторной подачи нагрузки."""

import hashlib
import io
import json
import math
import shutil
import sys
import tarfile
import tempfile
from collections import Counter
from pathlib import Path
from typing import BinaryIO

if __package__:
    from . import traffic
    from .rerun_plan import POINTS, trace
else:
    import traffic
    from rerun_plan import POINTS, trace

CONTROL = ("state.json", "owner.log", "progress.jsonl")
INDEX = "checksums.json"


def digest(path: Path) -> str:
    """Посчитать SHA-256 без загрузки всего файла в память."""
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def verify_point(folder: Path) -> dict:
    """Проверить идентичность трассы и связность всех клиентских записей по запросам и ходам."""
    key = folder.name.partition("-")[2]
    summary = json.loads((folder / "summary.json").read_text())
    rows = trace(key)
    expected = hashlib.sha256("".join(map(traffic.line, rows)).encode()).hexdigest()
    if digest(folder / "trace.jsonl") != expected or summary["trace_id"] != expected:
        raise ValueError(f"{folder.name} · трасса расходится с программой.")
    files = ("events.jsonl", "metrics.jsonl", "clock.json", "calls.json", "gpu.csv")
    if any((folder / name).stat().st_size == 0 for name in files):
        raise ValueError(f"{folder.name} · пустой файл замера.")
    clock = json.loads((folder / "clock.json").read_text())
    if not (clock["utc_epoch"] > 0 and clock["monotonic"] >= clock["baseline"]):
        raise ValueError(f"{folder.name} · повреждена шкала времени.")
    calls = json.loads((folder / "calls.json").read_text())
    ids = {c["request_id"]: c for c in calls}
    slots = {(r["session_id"], 2 if "delay" in r else 1): r for r in rows}
    initial = {c["id"]: c["end"] for c in calls if c["turn"] == 1}
    seen = set()
    with (folder / "events.jsonl").open() as source:
        for line in source:
            event = json.loads(line)
            request_id = event["request_id"]
            call = ids.get(request_id)
            if (not call or not request_id or request_id in seen or
                    any(event[k] != call[k] for k in ("id", "turn", "group", "planned", "start", "end", "finish", "error"))):
                raise ValueError(f"{folder.name} · несогласованный request_id {request_id}.")
            row = slots[call["id"], call["turn"]]
            planned = (initial[call["id"]] + row["delay"] / 1000 if call["turn"] == 2 else row["timestamp"] / 1000)
            if (call["planned"] != planned or not planned <= call["start"] <= call["end"]
                    or not math.isfinite(call["end"]) or call["lag"] != call["start"] - planned):
                raise ValueError(f"{folder.name} · не совпали старты и расписание {request_id}.")
            if (event["usage"].get("prompt_tokens") != call["prompt"]
                    or (event["usage"].get("completion_tokens") or 0) != call["tokens"]
                    or not call["error"] and (not call["prompt"] or not call["tokens"]
                                             or not summary["demo"] and not event.get("done"))):
                raise ValueError(f"{folder.name} · неполные данные потока {request_id}.")
            seen.add(request_id)
    plan = Counter((r["session_id"], r["_class"], 2 if "delay" in r else 1) for r in rows)
    actual = Counter((c["id"], c["group"], c["turn"]) for c in calls)
    if len(seen) != len(calls) or actual != plan or len(calls) != summary["count"] or len(rows) != summary["expected"]:
        raise ValueError(f"{folder.name} · неполная подача или повторные вызовы.")
    if summary["delivery"]["missing_usage"] != sum(not c["prompt"] or not c["tokens"] for c in calls):
        raise ValueError(f"{folder.name} · неверное число вызовов без usage.")
    if not summary["demo"] and key in ("D8", "D8-r2") and all(c["prompt"] for c in calls):
        if sum(c["prompt"] for c in calls) != 1466697:
            raise ValueError(f"{folder.name} · отличается число входных токенов.")
    return dict(requests=len(ids), starts=sum(c["turn"] == 1 for c in calls),
                outcomes=dict(Counter(c["error"] or c["finish"] for c in calls)),
                max_lag=max(c["lag"] for c in calls), missing_usage=summary["delivery"]["missing_usage"])


def export(known: dict) -> None:
    """Передать изменения и список хешей на момент выгрузки, включая журналы владельца."""
    root = Path("results")
    files = {str(path.relative_to(root)): path for path in root.rglob("*") if path.is_file()}
    files.update({name: Path(name) for name in CONTROL})
    hashes = {}
    with tarfile.open(fileobj=sys.stdout.buffer, mode="w|gz") as archive:
        for name, path in sorted(files.items()):
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"Недопустимый файл {name}.")
            # Логи серверов могут дописываться между хешированием и передачей.
            data = path.read_bytes()
            hashes[name] = hashlib.sha256(data).hexdigest()
            if known.get(name) != hashes[name]:
                item = tarfile.TarInfo(name)
                item.size = len(data)
                archive.addfile(item, io.BytesIO(data))
        data = json.dumps(hashes).encode()
        item = tarfile.TarInfo(INDEX)
        item.size = len(data)
        archive.addfile(item, io.BytesIO(data))


def safe_path(root: Path, name: str) -> Path:
    """Принять только обычные файлы сеанса, без ссылок и путей за пределами каталога."""
    target = root / name
    parts = Path(name).parts
    if (not parts or Path(name).is_absolute() or name != str(Path(name)) or ".." in parts or target.resolve() != target
            or not target.is_relative_to(root) or any(p.startswith(".") for p in parts)
            or parts[0] in ("plan.json", "source.tar.gz", "console.log")):
        raise ValueError(f"Недопустимое имя файла {name!r}.")
    return target


def known_files(directory: Path) -> dict:
    """Повторно запросить также утерянные или повреждённые части предыдущей копии."""
    index = directory / INDEX
    if not index.exists():
        return {}
    files = json.loads(index.read_text())
    return {name: digest(path) for name in files if (path := safe_path(directory, name)).is_file()}


def install(directory: Path, stream: BinaryIO, known: dict) -> dict:
    """Проверить весь снимок до замены локальных файлов и записать индекс последним."""
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        staged = Path(tmp)
        received = {}
        with tarfile.open(fileobj=stream, mode="r:gz") as archive:
            for entry in archive:
                path = safe_path(staged, entry.name)
                if not entry.isfile() or path.exists():
                    raise ValueError(f"Недопустимый элемент {entry.name}.")
                path.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(entry) as source, path.open("xb") as out:
                    shutil.copyfileobj(source, out)
                if entry.name != INDEX:
                    received[entry.name] = digest(path)
        hashes = json.loads((staged / INDEX).read_text())
        if known | received != hashes or not set(CONTROL) <= hashes.keys():
            raise ValueError("Неполная копия или другой SHA-256. Повторите fetch.")
        for name in known.keys() - received.keys():
            path = safe_path(staged, name)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.hardlink_to(safe_path(directory, name))
        plan = json.loads((directory / "plan.json").read_text())
        if json.loads((staged / "manifest.json").read_text()) != plan:
            raise ValueError("Архив другой аренды.")
        state = json.loads((staged / "state.json").read_text())
        for label in state.get("done", []):
            if label not in POINTS:
                raise ValueError("Неизвестный замер в архиве.")
            folder = staged / label
            if verify_point(folder) != json.loads((folder / "integrity.json").read_text()):
                raise ValueError(f"{label} · проверка на VM и на Mac дала разные результаты.")
        for name in received:
            target = safe_path(directory, name)
            target.parent.mkdir(parents=True, exist_ok=True)
            (staged / name).replace(target)
        (staged / INDEX).replace(directory / INDEX)
    return state


if __name__ == "__main__":
    export(json.load(sys.stdin))

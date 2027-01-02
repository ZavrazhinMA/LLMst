"""Адаптировать только разбор loopback-адреса издателя нагрузки пары C."""

import hashlib
import json
import runpy
import sys
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path

PORTS = {31000: 5557, 32000: 5567}
HOST = "127.0.0.1"
FILES = {
    "srt/disaggregation/kv_events.py": "bcdf238155ff415d65d14930cfddbb48f5c492feb3e4bb2563e12aa7ffd6fb44",
    "srt/managers/scheduler_components/load_publisher.py": "d33287bdf2d49f8e1a5df523a9fd360033d20410df1773c5ef1b8e7f9e1e26e9",
    "srt/runtime_context.py": "30c0820e7f362b024b0d02cc88a3eb916f24b858c5de38ba86a8cc4d563653bf",
    "srt/arg_groups/validation_hook.py": "46fea30ac21d5807f61b70c9c240e87d68fc090adb468f15da0e743a234e76c7",
    "launch_server.py": "579ceeda3fe5602c385352fb69727c8441b4fc8fc896ab83049c955c7adb8028",
}
ROUTER = "4c5a073f7c635578ea68194778db4d85cd17667dcfdd39596a5d38407e23eac7"


def check(path: Path, expected: str) -> None:
    """Отклонить другую сборку до обращения к рабочим портам."""
    with path.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != expected:
            raise RuntimeError(f"Другая сборка {path.name}. Запуск отменён.")


def build() -> Path:
    """Проверить версию и все затронутые исходники SGLang."""
    if version("sglang") != "1.0.0":
        raise RuntimeError("Нужна проверенная версия SGLang 1.0.0.")
    root = Path(find_spec("sglang").origin).resolve().parent
    for name, digest in FILES.items():
        check(root / name, digest)
    return root


def config(port: int) -> dict:
    """Выбрать для каждой копии собственный локальный порт KV."""
    return dict(publisher="zmq", endpoint=f"tcp://{HOST}:{PORTS[port]}", topic="kv", bind=True)


def worker_port(args: list[str]) -> int:
    """Принимать только аргументы двух локальных копий этого опыта."""
    def value(key: str) -> str:
        """Не принимать повторные или неоднозначные флаги."""
        if args.count(key) != 1 or any(s.startswith(key + "=") for s in args):
            raise ValueError(f"Ожидался один {key}")
        return args[args.index(key) + 1]

    port = int(value("--port"))
    if (value("--host") != HOST or port not in PORTS or value("--dp-size") != "1"
            or value("--attn-dp-size") != "1" or value("--load-publish-endpoint") != "auto"
            or json.loads(value("--kv-events-config")) != config(port)):
        raise ValueError("Разрешена только локальная пара KV и нагрузки для C.")
    return port


def install(port: int) -> None:
    """Допустить ровно один локальный endpoint в этом процессе, сохранив штатный расчёт портов."""
    root = build()
    from sglang.srt.disaggregation import kv_events

    if Path(kv_events.__file__).resolve() != root / "srt/disaggregation/kv_events.py":
        raise RuntimeError("Загружен другой модуль KV.")
    address = config(port)["endpoint"]
    base = PORTS[port]

    def local(endpoint: str | None) -> tuple[str, int]:
        """Отклонять все адреса вне закреплённой пары этого воркера."""
        if endpoint != address:
            raise ValueError("Недопустимый адрес издателя.")
        return HOST, base

    kv_events.parse_bindable_tcp = local
    resolved, reason = kv_events.resolve_load_pub_range(
        kv_endpoint=address, replay_endpoint=None, dp_size=1, load_publish_endpoint="auto"
    )
    if reason or resolved != (HOST, base + 1):
        raise RuntimeError("Не подтверждён локальный адрес публикации нагрузки.")


if __name__ in ("__main__", "__mp_main__"):
    install(worker_port(sys.argv[1:]))
    if __name__ == "__main__":
        runpy.run_module("sglang.launch_server", run_name="__main__")

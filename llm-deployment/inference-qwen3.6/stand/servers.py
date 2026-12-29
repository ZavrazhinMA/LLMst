"""Жизненный цикл локальных SGLang и sgl-router на выделенной паре H100."""

import hashlib
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

MODEL = "Qwen/Qwen3.6-35B-A3B-FP8"
HOST = "127.0.0.1"
PORTS = {"w0": 31000, "w1": 32000, "router": 30000}
URLS = {name: f"http://{HOST}:{port}" for name, port in PORTS.items()}
SERVER = (sys.executable, "-m", "sglang.launch_server")
WORKER_OPTIONS = {
    "--speculative-algorithm", "--speculative-draft-model-path", "--speculative-num-steps", "--speculative-eagle-topk",
    "--speculative-num-draft-tokens", "--linear-attn-verify-backend",
    "--mem-fraction-static", "--chunked-prefill-size",
}


def _remaining(deadline: float) -> float:
    """Вернуть оставшееся время или завершить просроченную операцию."""
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("Истёк бюджет операции SGLang")
    return remaining


def _check_flags(argv: tuple[str, ...], help_text: str) -> None:
    """Сверить полные имена флагов с фактической справкой установленной программы."""
    flags = set(re.findall(r"(?<![\w-])--[\w-]+", help_text))
    missing = {arg for arg in argv if arg.startswith("--")} - flags
    if missing:
        raise RuntimeError(f"{argv[0]}: нет опций в --help: {sorted(missing)}")


def _probe(argv: tuple[str, ...], output: Path, timeout: float = 45) -> str:
    """Сохранить вывод проверки, включая сообщение о сбое."""
    result = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
    output.write_text(result.stdout + result.stderr, encoding="utf-8")
    if result.returncode:
        raise RuntimeError(f"Ошибка {argv[0]}, код {result.returncode}, см. {output}")
    return result.stdout + result.stderr


def _available(port: int) -> None:
    """Не присоединяться к уже занятому адресу."""
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((HOST, port))
        except OSError as exc:
            raise RuntimeError(f"Порт {HOST}:{port} занят или недоступен") from exc


def _workers_ready(workers: object, roles: dict[str, str]) -> bool:
    """Проверить весь состав исполнителей, включая реально обнаруженные роли."""
    if not isinstance(workers, list) or len(workers) != len(roles):
        return False
    pending = roles.copy()
    for view in workers:
        if not isinstance(view, dict) or not isinstance(view.get("url"), str):
            return False
        role = pending.pop(view["url"], None)
        if role is None or view.get("mode") != role or view.get("deleted") is not False:
            return False
        runtime = view.get("runtime")
        if not isinstance(runtime, dict) or runtime.get("mode") != role:
            return False
        if runtime.get("healthy") is not True or runtime.get("registered") is not True:
            return False
        if role == "prefill" and view.get("bootstrap_port") != 8998:
            return False
    return not pending


def _registry_ready(metrics: bytes, roles: dict[str, str]) -> bool:
    """Проверить живой реестр sgl-router 1.0.0 по режимам и точным адресам."""
    lines = metrics.decode().splitlines()
    counts = [line for line in lines if line.startswith("sgl_router_workers{")]
    health = [line for line in lines if line.startswith("sgl_router_worker_health{")]
    if not counts or not health:
        raise RuntimeError("Роутер не отдал ни /workers, ни метрики живого реестра исполнителей")
    expected = [f'sgl_router_worker_health{{worker_url="{url}"}} 1' for url in roles]
    sizes = [f'sgl_router_workers{{mode="plain"}} {len(roles)}',
             'sgl_router_workers{mode="prefill"} 0', 'sgl_router_workers{mode="decode"} 0']
    return set(roles.values()) == {"plain"} and sorted(counts) == sorted(sizes) and sorted(health) == sorted(expected)


class Servers:
    """Управляет только процессами одной сессии из одного процесса Python."""

    def __init__(self, root: Path, model_dir: str) -> None:
        """Подготовить приватный каталог журналов без запуска процессов."""
        self.model = Path(model_dir)
        if not root.is_absolute() or not self.model.is_absolute():
            raise ValueError("Нужны абсолютные пути root и model_dir")
        self.logs = root / "servers"
        self.logs.mkdir(mode=0o700, parents=True, exist_ok=True)
        self._opener = build_opener(ProxyHandler({}))
        self._procs: dict[str, subprocess.Popen] = {}
        self._commands: dict[str, tuple[str, ...]] = {}
        self._server_help = ""
        self._router_help = ""
        self._admin = os.environ.get("SGLANG_ADMIN_API_KEY", "")
        self._cycle = 0
        self._folder = self.logs

    @property
    def metrics(self) -> dict[str, str]:
        """Вернуть адреса метрик запущенных процессов."""
        return {key: URLS[key] + "/metrics" for key in self._procs}

    def _snapshot(self) -> None:
        """Проверить комплектность шардов и сохранить отпечатки метаданных снимка."""
        files = ("config.json", "tokenizer_config.json", "tokenizer.json", "chat_template.jinja",
                 "preprocessor_config.json", "model.safetensors.index.json")
        for filename in files:
            if not (self.model / filename).is_file():
                raise FileNotFoundError(self.model / filename)
        config = json.loads((self.model / "config.json").read_text(encoding="utf-8"))
        if (config.get("model_type") != "qwen3_5_moe"
                or config.get("architectures") != ["Qwen3_5MoeForConditionalGeneration"]
                or config.get("quantization_config", {}).get("quant_method") != "fp8"):
            raise ValueError("Нужен снимок Qwen3.6-35B-A3B-FP8")
        index = json.loads((self.model / "model.safetensors.index.json").read_text(encoding="utf-8"))
        weights = index.get("weight_map")
        if not isinstance(weights, dict) or not weights:
            raise ValueError("Пустой или неверный weight_map в индексе весов")
        shards = {}
        for name in sorted(set(weights.values())):
            if Path(name).name != name or not name.endswith(".safetensors"):
                raise ValueError(f"Некорректное имя шарда {name!r}")
            path = self.model / name
            if not path.is_file() or path.stat().st_size == 0:
                raise FileNotFoundError(f"Шард отсутствует или пуст: {path}")
            shards[name] = path.stat().st_size
        root = self.model.resolve()
        revision = root.name if root.parent.name == "snapshots" and re.fullmatch("[0-9a-f]{40}", root.name) else None
        metadata = {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in files}
        report = {"path": str(root), "revision": revision, "metadata_sha256": metadata, "shard_bytes": shards}
        (self.logs / "snapshot.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    def preflight(self) -> None:
        """До загрузки весов проверить снимок, видимые CUDA-устройства и команды."""
        self._snapshot()
        _probe(("nvidia-smi",), self.logs / "gpu.txt")
        _probe(("nvidia-smi", "topo", "-m"), self.logs / "topology.txt")
        cuda = """
import json
from importlib.metadata import version
import torch

cuda = torch.cuda
n = cuda.device_count()
print(json.dumps({
    "torch": torch.__version__, "cuda": torch.version.cuda, "sglang": version("sglang"),
    "gpu": [cuda.get_device_name(i) for i in range(n)],
    "p2p": [cuda.can_device_access_peer(i, 1-i) for i in range(2)] if n == 2 else [],
}))
"""
        raw = _probe((sys.executable, "-c", cuda), self.logs / "cuda.txt")
        info = next(json.loads(line) for line in raw.splitlines() if line.startswith('{"torch":'))
        if info["sglang"] != "1.0.0":
            raise RuntimeError(f"Ожидался SGLang 1.0.0, получен {info['sglang']}")
        if len(info["gpu"]) != 2 or len(set(info["gpu"])) != 1 or "H100" not in info["gpu"][0]:
            raise RuntimeError(f"Ожидались две видимые H100, получены {info['gpu']}")
        self._server_help = _probe((*SERVER, "--help"), self.logs / "server-help.txt", 90)
        self._router_help = _probe(("sgl-router", "--help"), self.logs / "router-help.txt")
        _probe(("sgl-router", "--version"), self.logs / "router-version.txt")
        self._plan("A", "round_robin", False, (), ())
        for port in PORTS.values():
            _available(port)

    def _plan(self, mode: str, policy: str, kv_events: bool, worker_args: tuple[str, ...],
              router_args: tuple[str, ...]) -> dict[str, tuple[str, ...]]:
        """Построить и проверить команды до остановки текущего режима."""
        if mode not in {"A", "C", "B", "E", "F", "P"}:
            raise ValueError(f"Неизвестный режим {mode}")
        if policy not in {"round_robin", "cache_aware"} or router_args:
            raise ValueError("Допустимы round_robin и cache_aware без дополнительных флагов")
        if policy == "cache_aware" and not (mode == "C" and kv_events):
            raise ValueError("cache_aware требует C с публикацией событий")
        if kv_events and mode not in {"A", "C"}:
            raise ValueError("Публикация событий предусмотрена только для A/C")
        if (len(worker_args) % 2 or set(worker_args[::2]) - WORKER_OPTIONS
                or len(set(worker_args[::2])) != len(worker_args) // 2
                or any(x.startswith("--") for x in worker_args[1::2])):
            raise ValueError("Некорректные флаги опыта для воркера")
        tp = 2 if mode in {"B", "E", "F"} else 1
        ep = 2 if mode in {"E", "F"} else 1
        dpa = 2 if mode == "F" else 1
        plan = {}
        for gpu in range(2 if mode in {"C", "P"} else 1):
            name = f"w{gpu}"
            args = (
                *SERVER, "--model-path", str(self.model), "--served-model-name", MODEL,
                "--host", HOST, "--port", str(PORTS[name]), "--base-gpu-id", str(gpu),
                "--context-length", "32768", "--reasoning-parser", "qwen3",
                "--enable-metrics", "--enable-cache-report", "--tp-size", str(tp),
                "--dp-size", "1", "--ep-size", str(ep), "--attn-dp-size", str(dpa),
                "--moe-a2a-backend", "none", "--moe-runner-backend", "auto", *worker_args,
            )
            if kv_events:
                endpoint = f"tcp://{HOST}:{5557 + 10 * gpu}"
                config = json.dumps({"publisher": "zmq", "endpoint": endpoint, "topic": "kv"})
                args += ("--kv-events-config", config, "--load-publish-endpoint", "auto")
            if mode == "P":
                role = "decode" if gpu else "prefill"
                args += ("--disaggregation-mode", role, "--disaggregation-transfer-backend", "nixl")
                if not gpu:
                    args += ("--disaggregation-bootstrap-port", "8998")
            _check_flags(args, self._server_help)
            plan[name] = args
        tokenizer = ("--no-tokenizer",)
        if kv_events:
            path = self.model / "tokenizer-compat" / "tokenizer.json"
            if not path.is_file():
                raise FileNotFoundError(path)
            tokenizer = ("--tokenizer-path", str(path))
        router = (
            "sgl-router", "--host", HOST, "--port", str(PORTS["router"]), "--model-id", MODEL,
            *tokenizer, "--chat-routing", "legacy",
            "--policy", policy, "--retry-max-attempts", "1", "--worker-urls", *(URLS[k] for k in plan),
        )
        _check_flags(router, self._router_help)
        for value in (policy, "legacy"):
            if value not in self._router_help:
                raise RuntimeError(f"Справка sgl-router не подтверждает {value}")
        plan["router"] = router
        return plan

    def _launch(self, key: str, argv: tuple[str, ...]) -> None:
        """Открыть новый сеанс ОС и записать команду без переменных окружения."""
        _available(PORTS[key])
        env = os.environ.copy()
        env.pop("HF_TOKEN", None)
        env.pop("HUGGING_FACE_HUB_TOKEN", None)
        if key == "router":
            env.pop("SGLANG_ADMIN_API_KEY", None)
        with (self._folder / f"{key}.log").open("xb") as log:
            proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                    start_new_session=True, env=env)
        self._procs[key] = proc
        self._commands[key] = argv
        (self._folder / f"{key}.pid").write_text(str(proc.pid), encoding="utf-8")

    def _live(self) -> None:
        """Прервать ожидание при ранней смерти любого дочернего процесса."""
        for key, proc in self._procs.items():
            code = proc.poll()
            if code is not None:
                raise RuntimeError(f"{key} завершился с кодом {code}, см. {self.logs}/*/{key}.log")

    def _http(self, key: str, path: str, deadline: float, *, post: bool = False) -> bytes:
        """Дождаться готовности, не повторяя управляющий POST при потере ответа."""
        req = Request(URLS[key] + path, method="POST" if post else "GET")
        if post and self._admin:
            req.add_header("Authorization", "Bearer " + self._admin)
        while True:
            self._live()
            try:
                with self._opener.open(req, timeout=min(10, _remaining(deadline))) as response:
                    return response.read()
            except (URLError, OSError) as exc:
                if key == "router" and path == "/workers" and isinstance(exc, HTTPError) and exc.code == 404:
                    raise
                if post or (isinstance(exc, HTTPError) and exc.code not in {502, 503, 504}):
                    raise RuntimeError(f"{key} {path}: {exc}") from exc
                if deadline - time.monotonic() < 0.5:
                    raise TimeoutError(f"{key} {path}: {exc}, см. {self._folder}") from exc
                time.sleep(0.5)

    def _verify(self, key: str, mode: str, deadline: float) -> None:
        """Сопоставить конфигурацию запущенного сервера с запрошенной схемой."""
        self._http(key, "/health", deadline)
        model = json.loads(self._http(key, "/model_info", deadline))
        info = json.loads(self._http(key, "/server_info", deadline))
        report = json.dumps({"model": model, "server": info}, ensure_ascii=False, indent=2)
        if self._admin and self._admin in report:
            raise RuntimeError("Образ не маскирует ключ администратора в метаданных")
        (self._folder / f"{key}.json").write_text(report, encoding="utf-8")
        if model.get("served_model_name") != MODEL or Path(model["model_path"]).resolve() != self.model.resolve():
            raise RuntimeError(f"{key}: другой снимок или имя модели")
        args = self._commands[key]
        fields = ("tp_size", "dp_size", "ep_size", "attn_dp_size", "base_gpu_id", "context_length")
        expected = {field: int(args[args.index("--" + field.replace("_", "-")) + 1]) for field in fields}
        expected["moe_a2a_backend"] = "none"
        if mode == "P":
            expected["disaggregation_mode"] = "prefill" if key == "w0" else "decode"
            expected["disaggregation_transfer_backend"] = "nixl"
            if key == "w0":
                expected["disaggregation_bootstrap_port"] = 8998
        if "--speculative-algorithm" not in args and info.get("speculative_algorithm") not in (None, "NONE"):
            raise RuntimeError(f"{key}: неожиданный спекулятивный режим")
        for field, value in expected.items():
            if info.get(field) != value:
                raise RuntimeError(f"{key}: ожидалось {field}={value}, получено {info.get(field)}")
        if len(info.get("internal_states", [])) != expected["attn_dp_size"]:
            raise RuntimeError(f"{key}: число планировщиков не подтверждено")
        if b"sglang:" not in self._http(key, "/metrics", deadline):
            raise RuntimeError(f"{key}: нет метрик SGLang")

    def switch(self, mode: str, deadline: float, *, policy: str = "round_robin", kv_events: bool = False,
               worker_args: tuple[str, ...] = (), router_args: tuple[str, ...] = ()) -> None:
        """Сменить режим, сохранив неизменные процессы и заново создав роутер."""
        plan = self._plan(mode, policy, kv_events, worker_args, router_args)
        try:
            self._activate(mode, deadline, plan)
        except BaseException:
            self.close()
            raise

    def _activate(self, mode: str, deadline: float, plan: dict[str, tuple[str, ...]]) -> None:
        """Запустить проверенную последовательность и дождаться регистрации каждого адреса."""
        self._cycle += 1
        self._folder = self.logs / f"{self._cycle:03d}-{mode}"
        self._folder.mkdir()
        (self._folder / "commands.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
        if mode == "P":
            _probe((sys.executable, "-c", "import nixl._api"), self._folder / "nixl.txt",
                   min(20, _remaining(deadline)))
            if self._commands.get("w0") != plan["w0"]:
                _available(8998)
        _remaining(deadline)
        self._stop(["router"])
        self._stop([key for key, args in self._commands.items() if plan.get(key) != args])
        for key, argv in plan.items():
            _remaining(deadline)
            if key not in self._procs:
                self._launch(key, argv)
            if key != "router":
                self._verify(key, mode, deadline)
        self._http("router", "/readiness", deadline)
        models = json.loads(self._http("router", "/v1/models", deadline))
        if MODEL not in {row["id"] for row in models["data"]}:
            raise RuntimeError("Роутер не объявил требуемую модель")
        roles = {URLS[k]: "plain" for k in plan if k != "router"}
        if mode == "P":
            roles = {URLS["w0"]: "prefill", URLS["w1"]: "decode"}
        snapshot = self._folder / "workers.json"
        use_metrics = False
        while True:
            if not use_metrics:
                try:
                    workers = self._http("router", "/workers", deadline)
                except HTTPError as exc:
                    if exc.code != 404 or set(roles.values()) != {"plain"}:
                        raise
                    use_metrics = True
                    snapshot = self._folder / "workers.prom"
                    continue
                snapshot.write_bytes(workers)
                ready = _workers_ready(json.loads(workers), roles)
            else:
                metrics = self._http("router", "/metrics", deadline)
                snapshot.write_bytes(metrics)
                ready = _registry_ready(metrics, roles)
            if ready:
                break
            if deadline - time.monotonic() < 0.5:
                raise TimeoutError(f"Не все исполнители готовы, ожидались {roles}, см. {snapshot}")
            time.sleep(0.5)
        self._http("router", "/metrics", deadline)
        self._live()

    def pd_probe(self, deadline: float) -> None:
        """На C и P проверить извлечение нескольких кодов и продолжение длинного диалога."""
        if set(self._procs) != {"w0", "w1", "router"}:
            raise RuntimeError("Для контроля нужны оба исполнителя и роутер")
        records = {8: "JH-34792", 175: "FG-62047", 382: "WA-09831", 589: "KC-52714"}
        lines = [f"Record {i:03d}. Warehouse {i % 47:02d} confirmed receipt of {10 + i % 87} boxes."
                 for i in range(600)]
        for i, code in records.items():
            lines[i] += f" Audit code: {code}."
        messages = [{"role": "user", "content": "\n".join(lines)}]
        turns = ((8, 382), (589, 175))
        for turn, ids in enumerate(turns, 1):
            question = (f"Give the audit codes for records {ids[0]:03d} and {ids[1]:03d}, in that order. "
                        "Return only a JSON array of two strings.")
            if turn == 1:
                messages[0]["content"] += "\n" + question
            else:
                messages.append({"role": "user", "content": question})
            data = {"model": MODEL, "messages": messages, "max_tokens": 64, "temperature": 0,
                    "reasoning_effort": "off", "stream": False}
            req = Request(URLS["router"] + "/v1/chat/completions", json.dumps(data).encode(),
                          {"Content-Type": "application/json", "X-Request-ID": f"probe-{self._cycle}-{turn}"})
            self._live()
            with self._opener.open(req, timeout=min(12, _remaining(deadline))) as response:
                answer = json.load(response)
            _remaining(deadline)
            expected = [records[i] for i in ids]
            report = {"request": data, "expected": expected, "response": answer}
            (self._folder / f"probe-{turn}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            choice = answer["choices"][0]
            content = choice["message"]["content"]
            usage = answer.get("usage", {})
            if (choice.get("finish_reason") != "stop" or not 8192 <= usage.get("prompt_tokens", 0) <= 16000
                    or usage.get("completion_tokens", 0) < 2 or json.loads(content) != expected):
                raise RuntimeError(f"Контроль состояния не пройден, см. {self._folder}/probe-{turn}.json")
            messages.append({"role": "assistant", "content": content})

    def reset(self, deadline: float) -> None:
        """После завершения запросов отдельно очистить кэш каждого сервера."""
        if "router" not in self._procs:
            raise RuntimeError("Нет готового роутера")
        for key in self._procs:
            if key != "router":
                self._http(key, "/flush_cache", deadline, post=True)

    def _stop(self, keys: list[str]) -> None:
        """Дать своим сеансам время на выход и погасить оставшиеся группы."""
        owned = {key: self._procs[key] for key in keys if key in self._procs}
        for sig, grace in ((signal.SIGTERM, 12), (signal.SIGKILL, 3)):
            for key, proc in owned.items():
                try:
                    os.killpg(proc.pid, sig)
                except ProcessLookupError:
                    pass
            until = time.monotonic() + grace
            while owned and time.monotonic() < until:
                for key, proc in list(owned.items()):
                    proc.poll()
                    try:
                        os.killpg(proc.pid, 0)
                    except PermissionError:
                        # На macOS завершающаяся группа может на один опрос вернуть EPERM.
                        continue
                    except ProcessLookupError:
                        proc.wait(timeout=1)
                        self._procs.pop(key)
                        self._commands.pop(key)
                        owned.pop(key)
                if owned:
                    time.sleep(0.1)
        if owned:
            raise RuntimeError(f"Группы не завершились: {list(owned)}")

    def close(self) -> None:
        """Закрыть сначала вход, затем обе собственные группы исполнителей."""
        try:
            self._stop(["router"])
        finally:
            self._stop([key for key in self._procs if key != "router"])

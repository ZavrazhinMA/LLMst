"""Владелец только дополнительного этапа в отдельной папке VM."""

import json
import os
import re
import shutil
import sys
import time
from pathlib import Path
from urllib.request import Request

import corpus
import options
import owner
import traffic
from schedule import remaining
from servers import HOST, PORTS, SERVER, URLS, Servers, _available, _check_flags
from stages import Rejected, Stages


def require(good: bool, message: str) -> None:
    """Отменить неподтверждённое сравнение с явной причиной."""
    if not good:
        raise RuntimeError(message)


def verify_bound(lines: list[str], ports: set[int]) -> None:
    """Убедиться в наличии ровно одного IPv4 listener на 127.0.0.1 для каждого порта."""
    seen = []
    for line in lines:
        fields = line.split()
        if len(fields) < 4 or fields[3] != "0A":
            continue
        ip, port = fields[1].split(":")
        if int(port, 16) in ports:
            require(ip == "0100007F", "Издатель вне loopback. Остановка.")
            seen.append(int(port, 16))
    require(sorted(seen) == sorted(ports), "Неполный набор локальных издателей KV и нагрузки.")


class Replicas(Servers):
    """Две одинаковые копии с проверенной локальной публикацией KV и нагрузки."""

    def preflight(self) -> None:
        """Проверить сборку, токенизатор и все порты до создания процессов."""
        import loopback

        super().preflight()
        loopback.build()
        loopback.check(Path(shutil.which("sgl-router")), loopback.ROUTER)
        for port in loopback.PORTS.values():
            _available(port)
            _available(port + 1)
        for policy in ("round_robin", "cache_aware"):
            self._plan("C", policy, True, (), ())

    def _plan(self, mode: str, policy: str, kv_events: bool, worker_args: tuple, router_args: tuple) -> dict:
        """Сохранить штатную команду C, меняя лишь политику, публикацию и путь HF."""
        import loopback

        if not kv_events:
            return super()._plan(mode, policy, False, worker_args, router_args)
        require(mode == "C" and policy in ("round_robin", "cache_aware"), "Допустима только пара C.")
        plan = super()._plan(mode, "round_robin", False, worker_args, router_args)
        for key in ("w0", "w1"):
            cfg = json.dumps(loopback.config(PORTS[key]), separators=(",", ":"))
            args = (*plan[key][len(SERVER):], "--kv-events-config", cfg, "--load-publish-endpoint", "auto")
            loopback.worker_port(list(args))
            _check_flags(args, self._server_help)
            plan[key] = (sys.executable, "-B", str(Path("loopback.py").resolve()), *args)
        tokenizer = self.model / "tokenizer.json"
        require(tokenizer.is_file() and policy in self._router_help, "Не найдены токенизатор или политика.")
        router = list(plan["router"])
        i = router.index("--no-tokenizer")
        router[i:i + 1] = ["--tokenizer-path", str(tokenizer)]
        router[router.index("--policy") + 1] = policy
        plan["router"] = tuple(router)
        _check_flags(plan["router"], self._router_help)
        return plan

    def _verify(self, key: str, mode: str, deadline: float) -> None:
        """Сверить фактические сокеты с параметрами именно этой копии."""
        import loopback

        super()._verify(key, mode, deadline)
        info = json.loads((self._folder / f"{key}.json").read_text())["server"]
        kv = info.get("kv_events") or {}
        port = loopback.PORTS[PORTS[key]]
        need = dict(publisher="zmq", endpoint_host=HOST, endpoint_port_base=port, dp_size=1,
                    topic="kv", load_endpoint_port_base=port + 1, load_topic="load")
        require(all(kv.get(k) == v for k, v in need.items()), f"{key} не подтверждает KV и нагрузку.")
        require(kv.get("block_size", 0) > 0 and not info.get("disable_radix_cache")
                and info.get("enable_cache_report") and Path(info["tokenizer_path"]).resolve() == self.model.resolve()
                and not info.get("chat_template"), f"{key} не подтверждает токенизатор или кэш.")
        sockets = [row for name in ("tcp", "tcp6") for row in Path("/proc/net", name).read_text().splitlines()]
        verify_bound(sockets, {port, port + 1})
        traffic.dump(self._folder / f"{key}-local.json", {"host": HOST, "kv": port, "load": port + 1})

    def kv(self, deadline: float, name: str, *, empty: bool = False, filled: bool = False) -> dict:
        """Проверить реальное дерево и не подменять отсутствие показателей нулями."""
        stop = min(deadline, time.monotonic() + 8)
        while True:
            raw = self._http("router", "/metrics", stop).decode()
            lines = [x for x in raw.splitlines() if x.startswith(("sgl_router_kv_", "sgl_router_cache_aware_"))]
            (self._folder / f"{name}.prom").write_text("\n".join(lines))
            values = {row.rsplit(" ", 1)[0]: float(row.rsplit(" ", 1)[1]) for row in lines}
            require(values.get("sgl_router_kv_event_batches_lost_total") == 0, "Потери KV или нет метрики.")
            blocks = {key: sum(v for k, v in values.items() if k.startswith("sgl_router_kv_tree_blocks{")
                               and f'worker_url="{URLS[key]}"' in k) for key in ("w0", "w1")}
            stores = sum(v for k, v in values.items() if k.startswith("sgl_router_kv_events_total{")
                         and 'event="block_stored"' in k)
            hits = sum(v for k, v in values.items() if k.startswith("sgl_router_cache_aware_decisions_total{")
                       and 'decision="cache_hit"' in k)
            require(values.get("sgl_router_kv_tree_maintained") == 1, "Роутер не ведёт локальное дерево KV.")
            if (not empty or not any(blocks.values())) and (not filled or all(blocks.values())):
                return dict(blocks=blocks, stores=stores, hits=hits, size=values.get("sgl_router_kv_block_size"))
            require(time.monotonic() < stop - .2, f"Неверное состояние блоков KV {blocks}.")
            time.sleep(.15)

    def reset(self, deadline: float) -> None:
        """Очищать обе копии и подтверждать отсутствие префиксов у роутера."""
        super().reset(deadline)
        if "cache_aware" in self._commands["router"]:
            self.kv(deadline, "empty", empty=True)

    def loads(self) -> None:
        """Получить фактическую сводку нагрузки с обеих локальных копий."""
        import loopback
        import msgspec
        import zmq

        for port in loopback.PORTS.values():
            with zmq.Context.instance().socket(zmq.SUB) as sock:
                sock.setsockopt(zmq.LINGER, 0)
                sock.setsockopt(zmq.SUBSCRIBE, b"load")
                sock.connect(f"tcp://{HOST}:{port + 1}")
                require(sock.poll(4500, zmq.POLLIN), f"Нет сообщений нагрузки с {port + 1}.")
                frames = sock.recv_multipart()
                data = msgspec.msgpack.decode(frames[-1])
                require(data[0] == "LoadStat" and len(data) >= 5, "Неверное сообщение нагрузки.")
                traffic.dump(self._folder / f"load-{port + 1}.json", data)

    def tokenizer(self, rows: list[dict]) -> None:
        """Сопоставить ID HF и роутера на тех же 32 строках, включая границы блоков."""
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(self.model, local_files_only=True, trust_remote_code=False)
        sizes = {json.loads((self._folder / f"{k}.json").read_text())["server"]["kv_events"]["block_size"]
                 for k in ("w0", "w1")}
        require(len(sizes) == 1, "Разные размеры блоков KV.")
        size = sizes.pop()
        first, stats = {}, []
        for row in rows:
            text = tok.apply_chat_template(row["messages"], tokenize=False, add_generation_prompt=True,
                                           **row["extra"]["chat_template_kwargs"])
            ids = tok.encode(text, add_special_tokens=False)
            req = Request(URLS["router"] + "/v1/tokenize",
                          json.dumps(dict(model=traffic.MODEL, prompt=text)).encode(),
                          {"Content-Type": "application/json"})
            with self._opener.open(req, timeout=5) as response:
                actual = json.load(response)["tokens"]
            require(actual == ids, f"Разные ID для {row['session_id']}.")
            ref = first.setdefault(row["_document_id"], ids)
            common = next((i for i, (a, b) in enumerate(zip(ref, ids)) if a != b), min(len(ids), len(ref)))
            require(common >= size and 3686 <= len(ids) <= 4506, "Нет общего префикса или нарушены длины.")
            stats.append(dict(id=row["session_id"], tokens=len(ids), block=size, shared_blocks=common // size))
        traffic.dump(self._folder / "tokenizer-check.json", stats)

    def verify_pair(self, rows: list[dict], deadline: float) -> None:
        """Подтвердить локальный повтор, публикацию обеих карт, выбор роутера и очистку."""
        self.loads()
        self.tokenizer(rows)
        self.reset(deadline)
        before = self.kv(deadline, "initial", empty=True)

        def probe(key: str, row: dict) -> tuple[int, str]:
            """Записать один внеизмерительный SSE и требовать действительное usage."""
            original = traffic.PORT
            try:
                traffic.PORT = PORTS[key]
                event = traffic.call(row, row["messages"], time.monotonic(), 0, 15, deadline)
            finally:
                traffic.PORT = original
            traffic.journal(self._folder / "probe.jsonl", dict(target=key, event=event))
            usage = event.get("usage") or {}
            cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
            require(not event["error"] and event["finish"] == "stop" and isinstance(cached, int)
                    and 0 <= cached <= usage.get("prompt_tokens", 0), f"Нет подтверждения usage для {key}.")
            return cached, event["request_id"]

        for key, row in zip(("w0", "w1"), rows):
            cold, _ = probe(key, row)
            warm, _ = probe(key, row)
            require(warm > cold, f"{key} не подтвердил локальный повтор.")
        after = self.kv(deadline, "both", filled=True)
        require(after["stores"] > before["stores"], "Нет новых сообщений KV.")
        self.reset(deadline)
        cold, rid1 = probe("router", rows[2])
        time.sleep(.3)
        warm, rid2 = probe("router", rows[2])
        routes = options._workers(self.logs)
        addresses = routes.get(rid1, set())
        require(len(addresses) == 1 and addresses == routes.get(rid2) and warm > cold,
                "Не подтверждены адрес и попадание на повторе через роутер.")
        require(self.kv(deadline, "repeat")["hits"] > after["hits"], "Не подтверждено решение cache_hit.")
        self.reset(deadline)


class Extra(Stages):
    """Только согласованный этап с общим предельным временем аренды."""

    def __init__(self, plan: dict, root: Path, pause_check) -> None:
        """Не повторять A/C/B/E и оставить прежний резерв на закрытие."""
        super().__init__(plan, root, pause_check)
        self.deadline = time.monotonic() + remaining(self.settings, "all")
        if self.route == "routing":
            self.steps = [("C · две копии и допуск", 420, "switch", "C"),
                          ("C · сравнение политик", 182, "routing", None)]
            if not self.demo:
                self.servers = Replicas(root, self.settings["model_dir"])
        elif self.route == "attention":
            self.steps = [step for step in self.steps if step[0].startswith("F ·")]
        else:
            raise ValueError("Неизвестный дополнительный этап.")
        self.reserve = sum(step[1] for step in self.steps)
        require(self.reserve == self.options["budget"], "Смета расходится с фактическим планом.")

    def checkpoint(self, before: str, cost: int) -> None:
        """При закрытии на паузе не разрешать возврат к другой политике."""
        try:
            super().checkpoint(before, cost)
        except BaseException:
            self.fatal = True
            raise

    def execute(self, action: str, arg: object) -> None:
        """Допуск выполняется перед первой парой на тех же двух процессах."""
        if self.route == "routing" and action == "switch":
            self.switch("C", policy="cache_aware", kv_events=True)
            self.checkpoint("проверка ID, попаданий и KV", 180)
            self.require(180)
            if not self.demo:
                self.servers.verify_pair(corpus.trace("Router", 1), self.deadline)
                self.options["routing_verified"] = True
                self.note("Подтверждены токенизатор, оба канала KV и нагрузки, повтор, очистка и ID.")
            else:
                self.note("Имитация не подтверждает KV и не даёт допуска к реальному запуску.")
            return
        super().execute(action, arg)

    def switch(self, mode: str, **kwargs) -> None:
        """Сверить сохранность двух процессов и остаток перед каждой сменой роутера."""
        router = self.route == "routing" and self.mode == "C"
        first = not self.mode
        lease_deadline = self.deadline
        if router:
            self.checkpoint("смена роутера", self.step_left)
            self.require(self.step_left)
            self.step_left -= 30
        super().switch(mode, **kwargs)
        if first:
            self.deadline = lease_deadline
        if self.route == "routing" and not self.demo:
            pids = [self.servers._procs[key].pid for key in ("w0", "w1")]
            if router:
                require(pids == self.pids, "Между политиками сменились копии.")
            self.pids = pids

    def point(self, label: str, rows: list[dict], timeout: int, duration: float, **kwargs) -> dict:
        """Сохранить контроль равенства трасс, событий и адресов по обеим политикам."""
        if self.route != "routing":
            return super().point(label, rows, timeout, duration, **kwargs)
        aware = label.endswith("cache_aware") and not self.demo
        if aware:
            before = self.servers.kv(self.deadline, "start", empty=True)
        result = super().point(label, rows, timeout, duration, **kwargs)
        if not self.demo:
            require(result["delivery"]["matched"] == len(rows) and result["count"] == len(rows)
                    and not result["errors"], "Срыв подачи, сравнение остановлено.")
            if aware:
                control = json.loads((self.root / "C-routing-round_robin/summary.json").read_text())
                require(result["trace_id"] == control["trace_id"], "Списки договоров различаются.")
                after = self.servers.kv(self.deadline, "end", filled=True)
                require(after["stores"] > before["stores"], "Нет событий KV во время замера.")
            result["delivery"]["replicas"] = options.replica_counts(self.root / label, URLS)
            traffic.dump(self.root / label / "summary.json", result)
        return result


def main() -> None:
    """Повторно использовать штатные паузу, журнал и закрытие без первой команды A."""
    os.umask(0o077)
    if sys.argv[1:] == ["serve"]:
        if json.loads(Path("plan.json").read_text())["route"] == "pd":
            from split import Lite

            owner.Stages = Lite
        else:
            owner.Stages = Extra
        owner.serve()
        return
    request = json.loads(sys.stdin.readline())
    command = request["command"]
    action = command["action"]
    if action == "pause":
        print(owner.request_pause())
        return
    if action == "run":
        route = json.loads(Path("plan.json").read_text())["route"]
        require(command["mode"] == {"routing": "C", "pd": "C", "attention": "F"}[route], "Неверная схема.")
        with owner.locked():
            if owner.STATE.exists():
                raise Rejected("Дополнительная серия уже начата.")
            owner.publish(status="busy", command=command)
            owner.launch()
    elif action in {"resume", "finish"}:
        owner.submit(command)
    elif action not in {"watch", "status", "fetch"}:
        raise Rejected("Команда не входит в дополнительный этап.")
    owner.stream(request["offset"], action not in {"status", "fetch"})

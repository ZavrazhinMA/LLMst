"""Короткое сравнение C и P с одинаковой нагрузкой Lite."""

import json
import os
import re
import shutil
import sys
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request

import corpus
import options
import traffic
from control import require
from schedule import remaining
from servers import MODEL, URLS, Servers, _probe, _remaining
from stages import Stages


def registry(metrics: str) -> bool:
    """Сверить точные адреса и роли роутера после прямой сверки /server_info."""
    items = {s for s in metrics.splitlines() if s.startswith(("sgl_router_worker_health{", "sgl_router_workers{"))}
    expected = {f'sgl_router_worker_health{{worker_url="{URLS[k]}"}} 1' for k in ("w0", "w1")}
    expected.update(f'sgl_router_workers{{mode="{mode}"}} {int(mode != "plain")}'
                    for mode in ("plain", "prefill", "decode"))
    return items == expected


class Split(Servers):
    """Проверять роли и NIXL до выдачи нагрузки на P."""

    def preflight(self) -> None:
        """Подтвердить готовый NIXL и выбранный UCX до запуска C."""
        super().preflight()
        self._plan("P", "round_robin", False, (), ())
        _probe((sys.executable, "-c", "import nixl._api"), self.logs / "nixl-import.txt")
        if shutil.which("ucx_info"):
            _probe(("ucx_info", "-d"), self.logs / "ucx-devices.txt")
        backend = os.getenv("SGLANG_DISAGGREGATION_NIXL_BACKEND", "UCX")
        require(backend == "UCX", "Требуется NIXL с UCX.")
        traffic.dump(self.logs / "transfer.json", dict(backend=backend, devices=os.getenv("UCX_NET_DEVICES")))

    def _activate(self, mode: str, deadline: float, plan: dict) -> None:
        """Использовать метрики реестра только при отсутствии /workers у 1.0.0."""
        try:
            super()._activate(mode, deadline, plan)
        except HTTPError as exc:
            if mode != "P" or exc.code != 404 or exc.url != URLS["router"] + "/workers":
                raise
            while True:
                metrics = self._http("router", "/metrics", deadline).decode()
                (self._folder / "workers.prom").write_text(metrics)
                if registry(metrics):
                    break
                require(_remaining(deadline) >= .5, "Роутер не подтвердил роли P.")
                time.sleep(.5)
            self._live()

    def counts(self, deadline: float) -> dict:
        """Снять счётчики фактических назначений на оба адреса."""
        metrics = self._http("router", "/metrics", deadline).decode().splitlines()
        return {key: sum(float(s.rsplit(" ", 1)[1]) for s in metrics
                         if s.startswith("sgl_router_worker_requests_total{") and URLS[key] in s)
                for key in ("w0", "w1")}

    def pd_probe(self, deadline: float) -> None:
        """На C и P проверить извлечение нескольких кодов и продолжение длинного диалога."""
        if set(self._procs) != {"w0", "w1", "router"}:
            raise RuntimeError("Для контроля нужны оба исполнителя и роутер")
        before = self.counts(deadline)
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
                    "chat_template_kwargs": {"enable_thinking": False}, "stream": False}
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

        after = self.counts(deadline)
        traffic.dump(self._folder / "probe-workers.json", {"before": before, "after": after})
        require(all(after[k] > before[k] for k in before), "Не подтверждена работа двух адресов.")


class Lite(Stages):
    """Отдельный контроль C, переход к P только при успешном допуске."""

    def __init__(self, plan: dict, root: Path, pause_check) -> None:
        """Сохранить общий срок аренды и резерв второй части."""
        super().__init__(plan, root, pause_check)
        self.deadline = time.monotonic() + remaining(self.settings, "all")
        self.steps = [s for s in self.steps if s[2] in {"switch", "burst"} and s[3] in {"C", "P"}]
        self.reserve = sum(s[1] for s in self.steps)
        require(self.reserve == self.options["budget"], "Ошибка сметы C/P.")
        if not self.demo:
            self.servers = Split(root, self.settings["model_dir"])

    def series(self, mode: str) -> None:
        """Продолжить только при полном прохождении контроля C."""
        require(mode == "C", "Начинайте с контроля C.")
        super().series("C")
        if self.pd_control:
            super().series("P")
        else:
            self.note("Контроль C не пройден. P не запускалась.")

    def switch(self, mode: str, **kwargs) -> None:
        """Не менять первоначальный предел от Rent при запуске дополнительного маршрута."""
        deadline = self.deadline
        super().switch(mode, **kwargs)
        self.deadline = deadline

    def burst(self) -> None:
        """Проверить два хода и повторить полные файлы 0 и 1 на P."""
        self.checkpoint("контроль продолжения диалога", 250)
        self.require(250)
        with self.timer.interval(f"{self.mode} · два хода с проверкой состояния"):
            self.servers.pd_probe(min(self.deadline, time.monotonic() + 30))
        self.step_left = 220
        for burst in (0, 1):
            label = f"{self.mode}-Lite{burst}"
            source = self.root / f"C-Lite{burst}"
            rows = (corpus.trace(f"Lite{burst}", 1) if self.mode == "C"
                    else [json.loads(line) for line in (source / "trace.jsonl").read_text().splitlines()])
            require(sum(bool(r.get("_burst")) for r in rows) == 40 * burst, "Нарушена подача 40 договоров.")
            self.require(self.step_left)
            result = self.point(label, rows, 35, 60)
            if self.mode == "P":
                ref = json.loads((source / "summary.json").read_text())
                require(result["trace_id"] == ref["trace_id"], "Списки C и P различаются.")
            if not options._usable(result) or result["delivery"]["matched"] != len(rows):
                self.note(f"{label} · подача или ответы неполны. Сравнение остановлено.")
                return
            if not burst and not result["ok"]:
                self.note(f"{label} · фон не проходит по срокам. Пачку не отправляем.")
                return
            if burst and "Chat" not in result["overlap"]:
                self.note("Нет пересечения чата с пачкой. Сравнение остановлено.")
                return
            if not self.demo:
                if self.mode == "P":
                    r = {k: v.get("delta") for k, v in result["metrics"].items() if k.startswith("retract/")}
                    if not any(k.startswith("retract/w1/") for k in r) or any(v != 0 for v in r.values()):
                        self.note("Возвраты в очередь или неполные счётчики decode. Не рекомендовать P.")
                        return
                else:
                    counts = options.replica_counts(self.root / label, URLS)
                    require(all(any(g.get(w) for g in counts.values()) for w in ("w0", "w1")),
                            "Не подтверждена работа обеих копий C.")
        self.pd_control = self.mode == "C"

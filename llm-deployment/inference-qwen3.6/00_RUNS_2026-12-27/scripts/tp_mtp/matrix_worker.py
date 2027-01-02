"""Две изолированные ветви одного TP2-сеанса с явной командой на каждое окно."""

import json
import os
import secrets
import sys
import time
from collections import Counter
from pathlib import Path

import options
import owner
import traffic
from matrix_checks import check_point, read, remaining, require, rows_for
from mix_worker import observe
from runner import Runner
from servers import Servers, URLS, _check_flags
from stages import Rejected

SEED = 312817968


class Diagnostics(Servers):
    """Зафиксировать общий seed и наблюдать каждый проход на обоих режимах."""

    def _plan(self, mode: str, policy: str, kv_events: bool, worker_args: tuple, router_args: tuple) -> dict:
        """Проверить все флаги образа, оставив одинаковые базовые условия."""
        plan = super()._plan(mode, policy, kv_events, worker_args, router_args)
        if mode != "B":
            return plan
        plan["w0"] += ("--enable-forward-pass-metrics", "--random-seed", str(SEED))
        _check_flags(plan["w0"], self._server_help)
        return plan

    def _activate(self, mode: str, deadline: float, plan: dict) -> None:
        """Разрешать загрузку только TP2 после штатной проверки команд без запуска."""
        require(mode == "B", "Нужна только B для загрузки.")
        super()._activate(mode, deadline, plan)

    def reset(self, deadline: float) -> None:
        """Отметить каждую успешную очистку после подтверждения от сервера."""
        super().reset(deadline)
        traffic.journal(self._folder / "flushes.jsonl", dict(at=time.time(), w0=self._procs["w0"].pid, status="ok"))

    def idle(self, deadline: float) -> dict:
        """Подтвердить пустые очереди и доступность обеих сторон после полной перегрузки."""
        stop = min(deadline,time.monotonic()+15)
        self._http("router","/readiness",stop)
        self._http("w0","/health",stop)
        while time.monotonic() < stop:
            lines = self._http("w0","/metrics",stop).decode().splitlines()
            result = {}
            for key in ("num_running_reqs","num_queue_reqs"):
                values = [float(line.rsplit(" ",1)[1]) for line in lines if line.startswith("sglang:"+key+"{")]
                require(values, "Нет подтверждения активности и очереди.")
                result[key] = values
            if all(v == 0 for values in result.values() for v in values):
                return dict(server_idle=True, at=time.time(), counters=result, completed=0, status="overload_all_timeout")
            time.sleep(.25)
        raise RuntimeError("Воркеры не освободились после таймаутов.")


class Matrix(Runner):
    """Сохранить штатную нагрузку, передавать владельцу только одну согласованную точку."""

    def __init__(self, plan: dict, root: Path, pause_check=None) -> None:
        """Рассчитать отдельный срок и начать без запуска GPU."""
        super().__init__(plan, root)
        self.deadline = time.monotonic() + remaining(plan)
        self.program = plan["steps"]
        self.index = 0
        self.windows = []
        self.token = ""
        self.overload = ""
        self.capacity = {}
        self.servers = Diagnostics(root,self.settings["model_dir"])

    def state(self) -> dict:
        """Вернуть ближайшее допустимое действие и явную отметку полной перегрузки."""
        pair = list(self.program.items())[self.index:self.index+1]
        choices = {k:v["budget"] + 30 for k,v in pair}
        return dict(mode=self.mode, group="TP2", windows=self.windows, token=self.token,
                    choices=choices, deadline=self.deadline, capacity=self.capacity, overload=self.overload)

    def identity(self, name: str) -> None:
        """Проверить журнал и PID роутера и TP2-воркера до и после точки."""
        if self.demo:
            return
        self.servers._live()
        folder = self.servers._folder
        records = {}
        for key, proc in self.servers._procs.items():
            log = folder / f"{key}.log"
            require(log.samefile(f"/proc/{proc.pid}/fd/1") and proc.pid == int((folder / f"{key}.pid").read_text()),
                    "Процесс или журнал отличается.")
            records[key] = dict(pid=proc.pid, inode=log.stat().st_ino, url=URLS[key], size=log.stat().st_size)
        require(set(records) == {"w0","router"}, "Не все процессы B.")
        traffic.dump(folder / (name + "-processes.json"), records)

    def config(self, arm: str) -> dict:
        """Прочитать фактические параметры TP2 и эффективную ёмкость, не подменять номиналом."""
        info = options._state(self)
        keys = ("tp_size", "ep_size", "attn_dp_size", "dp_size", "context_length", "random_seed",
                "max_running_requests", "effective_max_running_requests_per_dp", "max_mamba_cache_size",
                "max_total_num_tokens","mem_fraction_static","chunked_prefill_size","enable_forward_pass_metrics",
                "speculative_algorithm","speculative_num_steps","speculative_eagle_topk","speculative_num_draft_tokens",
                "speculative_adaptive","linear_attn_verify_backend")
        observed = {k:info.get(k) for k in keys}
        expected = dict(tp_size=2,ep_size=1,attn_dp_size=1,dp_size=1,context_length=32768,random_seed=SEED,
                        enable_forward_pass_metrics=True)
        require(all(observed[k] == v for k,v in expected.items()), "Не подтверждены настройки TP2.")
        require(observed["effective_max_running_requests_per_dp"] > 0, "Не подтверждён лимит.")
        if arm == "ON":
            require(info["speculative_algorithm"] in ("NEXTN","EAGLE") and info["speculative_num_steps"] == 3
                    and info["speculative_eagle_topk"] == 1 and info["speculative_num_draft_tokens"] == 4
                    and info["speculative_adaptive"] is False and info["linear_attn_verify_backend"] == "triton",
                    "Не подтверждено включение MTP 3/1/4.")
        else:
            require(info.get("speculative_algorithm") in (None,"NONE"), "MTP неожиданно включено.")
        return observed

    def prepare(self, target: str, step: dict) -> None:
        """Загрузить только одну ветвь с проверенным исходным прогревом."""
        if not self.mode:
            with self.timer.interval("Проверка стенда TP2"):
                self.servers.preflight()
        deadline = self.deadline
        flags = options.mtp_flags(self) if step["arm"] == "ON" else ()
        self.switch("B", worker_args=flags)
        self.deadline = deadline
        if not self.demo:
            config = self.config(step["arm"])
            self.capacity[step["arm"]] = config["effective_max_running_requests_per_dp"]
            traffic.dump(self.servers._folder / "confirmed.json",config)
            if flags:
                off = read(self.servers.logs / "001-B/commands.json")
                on = read(self.servers.logs / "002-B/commands.json")
                start = on["w0"].index("--speculative-algorithm")
                require(on["w0"][start:start+len(flags)] == list(flags), "Другие флаги MTP.")
                del on["w0"][start:start+len(flags)]
                require(off == on, "Помимо аргументов MTP изменились другие параметры.")
        self.identity(target)

    def measured(self, target: str, step: dict, rows: list) -> None:
        """Сохранить реальный состав каждого прохода, статистику принятия и записи об отказах."""
        folder = self.root / target
        runtime = self.config(step["arm"])
        log = self.servers._folder / "w0.log"
        offset = log.stat().st_size
        overloaded = False
        with observe(log,folder):
            try:
                result = self.point(target, rows, step["timeout"], step["duration"],
                                    concurrency=step["concurrency"], mtp_arm=step["arm"])
            except RuntimeError as exc:
                if str(exc) != "Не прошёл ни один запрос. Остановка серии":
                    raise
                result = read(folder / "summary.json")
                calls = read(folder / "calls.json")
                require(len(calls) == len(rows) == result["delivery"]["received"]
                        and all(c["error"] == "timeout" for c in calls), "Технический срыв подачи.")
                overloaded = True
        traffic.dump(folder / "runtime.json", runtime)
        with log.open("rb") as source:
            source.seek(offset)
            (folder / "decode.log").write_bytes(source.read())
        frames = read(folder / "forward-passes.json")
        sizes = Counter(f["decode"] for f in frames if f["decode"] > 0)
        telemetry = dict(ceiling=runtime["effective_max_running_requests_per_dp"],
                         arrivals=result["count"], client_peak=result["peak_client"],
                         running_peak=result["peak_running"], decode_steps_by_size=dict(sizes),
                         peak_decode=max(sizes, default=0), saturation=result["saturation"],
                         accepted=result["mtp"]["acceptance"])
        traffic.dump(folder / "batch-counts.json",telemetry)
        if overloaded:
            traffic.dump(folder / "overload.json",self.servers.idle(self.deadline))
            self.overload = target

    def sample(self, target: str, step: dict) -> None:
        """Изолировать один замер от всех остальных, сверить копию с предыдущей ветвью."""
        rows = rows_for(target,step)
        folder = self.root / target
        if step["arm"] == "ON":
            off = self.root / target.replace("B-ON-","B-OFF-")
            require((off / "trace.jsonl").read_bytes() == Path(target + ".jsonl").read_bytes(),
                    "У пары различаются фактические входы.")
        self.identity(target + "-before")
        if self.demo:
            self.point(target,rows,step["timeout"],step["duration"],concurrency=step["concurrency"],mtp_arm=step["arm"])
        else:
            self.measured(target,step,rows)
        self.identity(target + "-after")
        with self.timer.interval("Сверка " + target):
            result = check_point(folder, step)
            traffic.dump(folder / "integrity.json", result)
            if self.overload:
                require(result.get("status") == "overload_all_timeout", "Не подтверждена полная перегрузка.")
                self.note("Перегрузка. Все входы доставлены, ноль завершённых ответов. Только после отдельного решения.")
                self.fatal = False
        self.windows.append(target)

    def series(self, command: dict) -> None:
        """Допускать только один явно согласованный шаг с актуальной меткой."""
        target = command["target"]
        allowed = self.state()["choices"]
        if target not in allowed or command["monitor_ok"] != self.token:
            raise Rejected("Нужны очередной шаг и актуальный ОК.")
        step = self.program[target]
        if command["action"] != step["action"] or not self.can_spend(allowed[target]):
            raise Rejected("Неверная команда или мало времени. Выполните finish.")
        with self.timer.interval("Этап " + target):
            if self.overload and not self.demo:
                self.servers.idle(self.deadline)
            self.overload = ""
            if step["action"] == "prepare":
                self.prepare(target,step)
            else:
                self.sample(target,step)
        self.index += 1
        self.token = secrets.token_hex(4)


def main() -> None:
    """Изолировать владельца от основной сессии и не допускать повторной подачи."""
    os.umask(0o077)
    if sys.argv[1:] == ["serve"]:
        owner.Stages = Matrix
        owner.serve()
        return
    request = json.loads(sys.stdin.readline())
    command = request["command"]
    action = command["action"]
    if action in ("prepare", "run"):
        task = dict(action="run", mode=command)
        if command["target"] == read(Path("plan.json"))["group"]:
            with owner.locked():
                if owner.STATE.exists():
                    raise Rejected("Уже запущено, выполните watch.")
                owner.publish(status="busy", command=task)
                owner.launch()
        else:
            owner.submit(task)
    elif action == "finish":
        owner.submit(command)
    elif action not in ("watch", "status", "fetch"):
        raise Rejected("Неизвестная команда.")
    elif not owner.STATE.exists() and not owner.PROGRESS.exists() and not owner.alive():
        print(traffic.line(dict(event="state", status="unstarted", remaining=0)), end="")
        return
    owner.stream(request["offset"], action not in ("status", "fetch"))

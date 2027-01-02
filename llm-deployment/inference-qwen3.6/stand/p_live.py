"""Дополнительные измерения на работающей P без смены сервера."""

import fcntl
import json
import os
import re
import time
from pathlib import Path

import load
import traffic
from runner import Runner
from stages import Rejected, Stages
from servers import Servers, URLS


def check(ok: bool, why: str) -> None:
    """Прервать опыт при утрате контроля."""
    if not ok:
        raise RuntimeError(why)


class Attached(Servers):
    """Только сбор метрик и штатная очистка двух исполнителей."""

    @property
    def metrics(self) -> dict[str, str]:
        """Наблюдать обе роли и роутер."""
        return {key: url + "/metrics" for key, url in URLS.items()}

    def reset(self, deadline: float) -> None:
        """Сверить роли и очистить оба адреса перед точкой."""
        for key, role in (("w0", "prefill"), ("w1", "decode")):
            info = json.loads(self._http(key, "/server_info", deadline))
            check(info["disaggregation_mode"] == role and info["disaggregation_transfer_backend"] == "nixl",
                  "Изменилась роль P или транспорт.")
        self._http("router", "/readiness", deadline)
        for key in ("w0", "w1"):
            self._http(key, "/flush_cache", deadline, post=True)


def audit(folder: Path, dest: Path) -> None:
    """Сверить непрерывный журнал decode с процессом и проверить предупреждения."""
    file = folder / "w1.log"
    text = file.read_text(errors="replace")
    pid = int((folder / "w1.pid").read_text())
    workers = set(re.findall(r"PID(\d+)\] Decode batch", text))
    check(len(workers) == 1, "Не подтверждён один постоянный планировщик decode.")
    worker = int(next(iter(workers)))
    check(os.getpgid(worker) == pid and file.samefile(f"/proc/{worker}/fd/2"), "Сменился процесс или журнал.")
    check("Init parallel begin" in text and "Decode batch" in text, "Не подтверждена полнота журнала.")
    warnings = [s for s in text.splitlines() if "Retract requests" in s or "Testing retraction" in s]
    counts = [int(n) for s in warnings for n in re.findall(r"#retracted_reqs:\s*(\d+)", s)]
    traffic.dump(dest, dict(pid=worker, inode=file.stat().st_ino, warnings=len(warnings),
                            returned=sum(counts), bytes=file.stat().st_size))
    check(len(warnings) == len(counts) and not sum(counts), "Возвраты или неполный журнал decode.")


class Rates(Runner):
    """Проверять доступность обеих ролей и журнал до следующей точки."""

    folder: Path

    def point(self, label: str, rows: list[dict], timeout: int, duration: float) -> dict:
        """Сохранить штатную точку и остановиться при потере наблюдения."""
        cost = duration + load.TAILS[label.split("-")[1]] + 15
        check(self.can_spend(cost), "Исчерпан бюджет точки.")
        audit(self.folder, self.root / f"{label}-before.json")
        result = super().point(label, rows, timeout, duration)
        audit(self.folder, self.root / f"{label}-after.json")
        check(load._workers("C", result["metrics"], duration), "Недостаточно данных двух ролей P.")
        return result


def concurrency(r: Runner, folder: Path) -> None:
    """Сверять нижнюю ступень и журнал перед каждым повышением N."""
    for n in (1, 8, 16, 32):
        label = f"P-N{n}"
        if n > 1:
            try:
                Stages.check_growth(r, "N", n)
            except Rejected as error:
                r.note(str(error))
                break
        check(r.can_spend(75), "Недостаточно времени на следующую точку N.")
        audit(folder, r.root / f"{label}-before.json")
        load.concurrency(r, [n])
        audit(folder, r.root / f"{label}-after.json")
        result = json.loads((r.root / label / "summary.json").read_text())
        if not result["ok"] or not load._reliable(r, label, result):
            break


def main() -> None:
    """Отработать одну команду под блокировкой штатного finish владельца 05b."""
    plan = json.loads(Path("plan.json").read_text())
    kind, parent = plan["options"]["kind"], Path("..") / plan["options"]["pd"]
    src = parent / "results"
    root = Path("results").resolve()
    root.mkdir(mode=0o700)
    traffic.dump(root / "manifest.json", plan)
    with (parent / "state.lock").open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = json.loads((parent / "state.json").read_text())
        check(state["status"] == "ready" and state["mode"] == "P", "Требуется готовая P.")
        folder = src / "servers/002-P"
        r = Rates(plan, root) if kind == "rates" else Runner(plan, root)
        r.mode = "P"
        r.servers = Attached(root, r.settings["model_dir"])
        r.deadline = min(r.deadline, state["deadline"]) - 1600 - 602
        if kind == "N":
            r.deadline -= 300 + 684
        r.note("Проверяем журнал decode. Накопительный счётчик недоступен, рекомендация P исключена.")
        audit(folder, root / "before.json")
        check(r.can_spend({"Lite1": 110, "rates": 1300, "N": 300}[kind]), "Недостаточно времени до резерва F и 07.")
        try:
            if kind == "Lite1":
                zero = json.loads((src / "P-Lite0/summary.json").read_text())
                check(zero["ok"] and not zero["errors"] and zero["count"] == 60, "Контроль P не пройден.")
                trace = (src / "C-Lite1/trace.jsonl").read_bytes()
                rows = [json.loads(s) for s in trace.splitlines()]
                check(len(rows) == 100 and sum(bool(row.get("_burst")) for row in rows) == 40
                      and "".join(map(traffic.line, rows)).encode() == trace, "Неверная трасса C.")
                result = r.point("P-Lite1", rows, 35, 60)
                check((root / "P-Lite1/trace.jsonl").read_bytes() == trace, "Нарушена идентичность C/P.")
                check(result["count"] == 100 and not result["errors"] and result["lag"] <= .1
                      and "Chat" in result["overlap"], "Проверьте подачу и пересечение Chat с пачкой.")
            elif kind == "N":
                concurrency(r, folder)
            elif kind == "rates":
                r.folder = folder
                r.reserve = 1300
                for profile, cost in (("D", 140), ("G", 300), ("Chat", 290), ("X", 570)):
                    r.reserve -= cost
                    load.rates(r, profile, refine=profile in {"D", "G"})
            else:
                raise ValueError("Неизвестный этап.")
        finally:
            audit(folder, root / "after.json")
        r.note("Измерения завершены. P остаётся в работе до отдельного finish.")


if __name__ == "__main__":
    main()

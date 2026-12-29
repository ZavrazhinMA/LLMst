"""Выполнять один участок штатного маршрута all или один дополнительный замер."""

import json
import math
import time
from collections.abc import Callable
from pathlib import Path

import corpus
import load
import options
import traffic
from runner import Runner
from schedule import (EFFORTS, MTP_BUDGET, MTP_LEVELS, MTP_POINT, MTP_SWITCH, MTP_TIMEOUT, MTP_WINDOW,
                      REASON_BUDGET, REASON_POINT, REASON_TIMEOUT, REASON_WINDOW, basic_cost)


class Rejected(ValueError):
    """Отклонить команду до отправки нагрузки, сохранив текущую схему."""


class Stages(Runner):
    """Один владелец процессов и общий бюджет на все четыре схемы."""

    def __init__(self, plan: dict, root: Path, pause_check: Callable | None = None) -> None:
        """Получить порядок и резервы из того же расписания, что у автоматической программы."""
        super().__init__(plan, root)
        self.index = 0
        self.last = ""
        self.mtp_arm = None
        self.pause_check = pause_check
        self.step_left = 0
        self.reserve = sum(basic_cost(step, self.route) for step in self.steps)

    def state(self) -> dict:
        """Показать клиенту срок остановки и запас после обязательных этапов."""
        return dict(mode=self.mode, mtp_arm=self.mtp_arm, last=self.last, points=self.order, reserve=self.reserve,
                    next=self.steps[self.index][3] if self.index < len(self.steps) else None,
                    deadline=self.deadline)

    def checkpoint(self, before: str, cost: int) -> None:
        """Разрешить паузу перед отправкой новых запросов или сменой конфигурации."""
        if self.pause_check:
            self.pause_check(self, before, cost)

    def point(self, label: str, rows: list[dict], timeout: int, duration: float, *, pending: int = 0, **kwargs) -> dict:
        """Запомнить последний завершённый замер для точного повтора."""
        tail = max((timeout + row["delay"] / 1000 for row in rows if "delay" in row), default=0)
        cost = math.ceil(duration + timeout + tail + 15)
        self.checkpoint(label, max(cost, self.step_left, pending))
        result = super().point(label, rows, timeout, duration, **kwargs)
        self.step_left = max(0, self.step_left - cost)
        self.last = label
        return result

    def require(self, cost: int) -> None:
        """Проверить, что действие оставляет время на обязательные этапы и закрытие."""
        if not self.can_spend(cost):
            spare = int(self.deadline - time.monotonic() - self.reserve)
            raise Rejected(f"Нужно ещё {cost} с, запас сверх основной программы {spare} с. Проверьте бюджет.")

    def series(self, mode: str) -> None:
        """Дойти до следующего переключения, сохранив работающий SGLang."""
        if self.mtp_arm:
            raise Rejected("Основные серии закончены. После MTP выполните finish.")
        expected = self.state()["next"]
        if mode != expected:
            raise Rejected(f"Сейчас {self.mode or 'старт'}. Следующая команда: "
                           + (f"run {expected}" if expected else "finish") + ". Для дозагрузки используйте add.")
        self.require(0)
        if not self.mode:
            with self.timer.interval("Проверка стенда", self.route):
                self.servers.preflight()
        while self.index < len(self.steps):
            step = self.steps[self.index]
            name, cost, action, arg = step
            if action == "switch" and arg != mode:
                break
            if action == "switch":
                self.checkpoint(name, 0)
            if not self.can_spend(0):
                raise TimeoutError("Не осталось времени на обязательные этапы. Сохраняем измеренное.")
            self.step_left = basic_cost(step, self.route)
            self.reserve -= self.step_left
            with self.timer.interval("Этап " + name, f"резерв этапа {cost} с"):
                self.execute(action, arg)
            self.step_left = 0
            self.index += 1
        self.note(f"{mode} завершена. Схема остаётся загруженной до команды или предела времени.")

    def reasoning(self) -> None:
        """Сравнить задержки на прогретой E, сохраняя время на MTP и при выходе из паузы."""
        if self.mode != "E" or self.mtp_arm or self.index != len(self.steps):
            raise Rejected("Рассуждения доступны после завершения E и до перехода к MTP.")
        pending = REASON_BUDGET + MTP_BUDGET
        self.require(pending)
        attempt = 1
        while (self.root / f"E-reason-{attempt}-off").exists():
            attempt += 1
        for effort in EFFORTS:
            if not self.can_spend(pending):
                self.note("Остановка сравнения рассуждений. Сохраняем время на MTP.")
                return
            label = f"E-reason-{attempt}-{effort}"
            rows = corpus.reasoning(effort)
            result = self.point(label, rows, REASON_TIMEOUT, REASON_WINDOW, concurrency=1, pending=pending)
            pending -= REASON_POINT
            if not options._usable(result) or result["delivery"]["matched"] != len(rows):
                self.note(f"{label} · неполная подача. Проверьте ответы перед продолжением работы на E.")
                return
        self.note("Сравнение OFF и ON завершено. E остаётся загруженной.")

    def mtp(self) -> None:
        """После E один раз сравнить две конфигурации A на одних и тех же списках."""
        if self.mtp_arm or self.mode != "E" or self.index != len(self.steps):
            raise Rejected("MTP доступен один раз после завершения E и до finish.")
        self.require(MTP_BUDGET)
        if not self.demo:
            try:
                self.servers._plan("A", "round_robin", False, options.mtp_flags(self), ())
            except (RuntimeError, ValueError) as exc:
                raise Rejected(f"Проверка флагов MTP не прошла. Сохраняем E. {exc}") from exc
        pending = MTP_BUDGET
        for arm, prefix in (("OFF", "base"), ("ON", "mtp")):
            self.checkpoint(f"запуск A · MTP {arm}", pending)
            if not self.can_spend(pending):
                self.note("Не хватает времени на оставшуюся часть MTP. Выполните finish.")
                return
            with self.timer.interval(f"Этап A · MTP {arm}, запуск и прогрев", f"резерв этапа {MTP_SWITCH} с"):
                if arm == "OFF":
                    self.switch("A")
                    options.check_mtp_off(self)
                else:
                    options.start_mtp(self)
            self.mtp_arm = arm
            pending -= MTP_SWITCH
            for n, per_class in MTP_LEVELS:
                if not self.can_spend(pending):
                    self.note("Не хватает времени на оставшуюся часть MTP. Выполните finish.")
                    return
                label = f"A-{prefix}-mix-N{n}"
                control = self.root / f"A-base-mix-N{n}" / "trace.jsonl"
                rows = corpus.mtp_mix(per_class) if arm == "OFF" else corpus.read_trace(control)
                result = self.point(label, rows, MTP_TIMEOUT, MTP_WINDOW, concurrency=n, mtp_arm=arm, pending=pending)
                pending -= MTP_POINT
                if not options._usable(result) or result["delivery"]["matched"] != len(rows):
                    self.note(f"{label} · сбой подачи. Дальнейшая нагрузка остановлена. Выполните finish.")
                    return
        self.note("Серия MTP завершена. Проверьте три пары OFF и ON, затем выполните finish.")

    def check_growth(self, profile: str, level: float) -> None:
        """Не повышать нагрузку после потерь, срыва сроков или неподтверждённой подачи."""
        prefix = f"{self.mode}-{profile}" + ("" if profile == "N" else "-")
        observed = {}
        for file in self.root.glob(prefix + "*/summary.json"):
            value = float(file.parent.name.removeprefix(prefix).split("-")[0])
            result = json.loads(file.read_text())
            if value not in observed or result["order"] > observed[value]["order"]:
                observed[value] = result
        if not observed:
            raise Rejected(f"Нет исходного замера {profile} на {self.mode}.")
        if level in observed or level < min(observed):
            return
        lower = observed[max(value for value in observed if value < level)]
        audit = lower["delivery"]
        issue = (not lower["ok"] or lower["errors"] or lower["rising"] or audit["missing_usage"]
                 or audit["matched"] != lower["expected"]
                 or (not self.demo and audit["received"] != lower["count"]))
        if profile == "N" and lower["concurrency"] > 1 and not lower["saturation"]["held"]:
            self.note(f"{lower['label']}: N не удержан. Сравните фактический пик и длительность нагрузки.")
        if profile != "N":
            issue |= not lower["worker_coverage"] or bool(load._quality(profile, lower["groups"]))
        if issue:
            raise Rejected(f"Сначала проверьте {lower['label']}. Доступны повтор или меньшая нагрузка.")

    def extra(self, command: dict) -> None:
        """Повторить последний набор либо задать параллельность, частоту и объём заново."""
        if self.mtp_arm:
            raise Rejected("После перехода к MTP команды add и repeat недоступны. Выполните finish.")
        if not self.last or command["mode"] != self.mode:
            raise Rejected(f"Активна {self.mode or 'ни одна схема'}. Команда не меняет конфигурацию.")
        if command["action"] == "repeat":
            if self.last.startswith("E-reason-"):
                raise Rejected("Для повтора обоих режимов выполните reasoning.")
            folder = self.root / self.last
            old = json.loads((folder / "summary.json").read_text())
            base = self.last.split("-r")[0]
            profile = "N" if old["concurrency"] else base.split("-")[1]
            seconds, n = old["duration"], old["concurrency"]
            rows = [json.loads(line) for line in (folder / "trace.jsonl").read_text().splitlines()]
        else:
            profile, level = command["profile"], command["level"]
            count, seconds = command.get("count"), command.get("seconds")
            if profile not in ("N", *load.RATES) or (self.mode == "A" and profile != "N"):
                raise Rejected(f"Нагрузка {profile} не предусмотрена на {self.mode}.")
            if not math.isfinite(level) or level <= 0 or (seconds is not None and seconds <= 0):
                raise Rejected("Нужны положительные уровень и длительность.")
            n = 0
            if profile == "N":
                if not float(level).is_integer() or level > traffic.MAX_IN_FLIGHT:
                    raise Rejected(f"N должно быть целым от 1 до {traffic.MAX_IN_FLIGHT}.")
                n = int(level)
                seconds = seconds or 45
                if count is not None and not n <= count <= 100000:
                    raise Rejected("Список должен содержать от N до 100000 вопросов.")
                base = f"{self.mode}-N{n}"
            else:
                if count is not None:
                    raise Rejected("Для потока задайте --seconds. Число вопросов --count применимо только к N.")
                try:
                    seconds = seconds or load._window(profile, level)
                except (ValueError, OverflowError) as exc:
                    raise Rejected(str(exc)) from exc
                total = level * seconds
                unit = {"X": 12, "G": 2}.get(profile, 1)
                if (not unit <= total <= 10000 or not math.isclose(total / unit, round(total / unit),
                                                                    rel_tol=0, abs_tol=1e-8)):
                    raise Rejected(f"Для {profile} темп × секунды должен быть кратен {unit} и не превышать 10000.")
                base = f"{self.mode}-{profile}-{level:g}"
            self.check_growth(profile, level)
            self.require(seconds + load.TAILS.get(profile, 15) + 15)
            try:
                rows = corpus.trace(profile, level, count=count, seconds=None if n else seconds)
            except (ValueError, OverflowError) as exc:
                raise Rejected(str(exc)) from exc
        label = base
        i = 1
        while (self.root / label).exists():
            i += 1
            label = f"{base}-r{i}"
        self.require(seconds + load.TAILS.get(profile, 15) + 15)
        self.note(f"Дополнительный замер {label}, {len(rows)} вызовов, окно {seconds} с.")
        self.point(label, rows, load.TIMEOUTS.get(profile, 15), seconds, concurrency=n)

"""Опыт 08b с одним длинным входом и шестнадцатью активными ответами."""

import re
import time
from pathlib import Path
from statistics import median

import corpus
import options
import owner
import traffic
from measure import percentile
from schedule import remaining
from servers import Servers, _check_flags
from stages import Rejected, Stages

TARGET = 8000
COUNT = 16
SIZES = {"before": 8192, "after": 2048}


def check(ok: bool, message: str) -> None:
    """Завершить проверку при неподтверждённых условиях сравнения."""
    if not ok:
        raise RuntimeError(message)


def inputs(model: Path | None, delay: int) -> list[dict]:
    """Подогнать приложение к договору по реальному числу токенов вместе с шаблоном."""
    texts = [corpus.trace("Text", 1, repeat=i)[0] for i in range(COUNT)]
    doc = corpus.trace("Chunk1", 1)[-1]
    doc.update(timestamp=delay, _target_input=TARGET)
    if model is not None:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(model, local_files_only=True, trust_remote_code=False)
        contract, question = doc["messages"][0]["content"].rsplit("\n\n", 1)

        def length(appendix: str) -> int:
            """Проверить итоговый вход тем же шаблоном без рассуждений."""
            doc["messages"][0]["content"] = "\n\n".join((contract, appendix, question))
            formatted = tok.apply_chat_template(doc["messages"], tokenize=False, add_generation_prompt=True,
                                                 **doc["extra"]["chat_template_kwargs"])
            return len(tok.encode(formatted, add_special_tokens=False))

        lines = [f"Depot {i}. The receiving clerk must check all seals and record every damaged package."
                 for i in range(1, 161)]
        left, right = 0, len(lines)
        while left < right:
            mid = (left + right + 1) // 2
            if length("\n".join(lines[:mid])) <= TARGET - 28:
                left = mid
            else:
                right = mid - 1
        appendix = "\n".join(lines[:left]) + "\nInspection grades by lot in order of receipt:"
        needed = TARGET - length(appendix)
        for _ in range(5):
            check(0 < needed < 256, "Не рассчитана длина приложения к договору.")
            actual = length(appendix + (" A B C B" * 64)[:2 * needed] + ".")
            if actual == TARGET:
                break
            needed += TARGET - actual
        check(actual == TARGET, "Не удалось подготовить ровно 8000 токенов с шаблоном.")
    return [*texts, doc]


class MixedServers(Servers):
    """Задать одинаковые параметры смешивания только внутри пакета 08b."""

    def _plan(self, mode: str, policy: str, kv_events: bool, worker_args: tuple, router_args: tuple) -> dict:
        """Добавить штатные флаги обоим запускам A и проверить их поддержку."""
        check(mode == "A", "08b работает только на A.")
        plan = super()._plan(mode, policy, kv_events, worker_args, router_args)
        plan["w0"] += ("--enable-mixed-chunk", "--prefill-decode-interval", "0", "--enable-forward-pass-metrics")
        _check_flags(plan["w0"], self._server_help)
        return plan


def read_batches(path: Path) -> list[dict]:
    """Выделить последние шаги prefill договора после очистки перед измерением."""
    lines = path.read_text(errors="replace").splitlines()
    start = max((i for i, line in enumerate(lines) if "POST /flush_cache " in line), default=-1)
    batches = []
    for i, line in enumerate(lines[start + 1:], start + 2):
        if "Prefill batch" not in line:
            continue
        found = dict(re.findall(r"#([a-z-]+): (\d+)", line))
        if not {"new-seq", "new-token", "cached-token", "running-req", "pending-token"} <= found.keys():
            continue
        batches.append(dict(line=i, prefill=int(found["new-token"]), running=int(found["running-req"]),
                            cached=int(found["cached-token"]), pending=int(found["pending-token"]),
                            requests=int(found["new-seq"])))
    for i, batch in enumerate(batches):
        if batch["prefill"] + batch["pending"] == TARGET and sum(b["prefill"] for b in batches[i:]) == TARGET:
            return batches[i:]
    return []


def forward_passes(sock, folder: Path) -> list[dict]:
    """Сохранить локальные метрики планировщика и выбрать последние шаги чтения договора."""
    import msgspec
    import zmq

    frames = []
    while len(frames) < 20000 and sock.poll(25, zmq.POLLIN):
        _, seq, payload = sock.recv_multipart()
        msg = msgspec.msgpack.decode(payload)
        scheduled = msg["scheduled_requests"]
        frames.append(dict(sequence=int.from_bytes(seq, "big"), counter=msg["counter_id"], dp=msg["dp_rank"],
                           wall_time=msg["wall_time"], requests=scheduled["num_prefill_requests"],
                           prefill=scheduled["sum_prefill_tokens"], decode=scheduled["num_decode_requests"]))
    traffic.dump(folder / "forward-passes.json", frames)
    parts = [i for i, row in enumerate(frames) if row["prefill"] > 0]
    total = 0
    for i in reversed(parts):
        total += frames[i]["prefill"]
        if total == TARGET:
            return frames[i:parts[-1] + 1]
        if total > TARGET:
            break
    return []


def observe(folder: Path, size: int, batches: list[dict], passes: list[dict]) -> dict:
    """Сравнить паузы и видимые фрагменты каждого ответа до первого текста договора."""
    events = options._events(folder)
    doc = next(e for e in events if e["group"] == "D")
    check(bool(doc["times"]), "Не получен первый видимый фрагмент договора.")
    t0, t1 = doc["start"], doc["times"][0]
    data = {}
    for e in events:
        if e["group"] != "text":
            continue
        times = e["times"]
        active = bool(times and times[0] < t0 and times[-1] > t1 and not e["error"])
        gaps = [1000 * (b - a) for a, b in zip(times, times[1:]) if b >= t0 and a < t1]
        data[e["id"]] = dict(active=active, fragments=sum(t0 <= t < t1 for t in times),
                             max_gap_ms=round(max(gaps), 3) if gaps else None,
                             p95_gap_ms=percentile(gaps), finish=e["finish"])
    traffic.dump(folder / "visible-gaps.json", data)
    active = [x for x in data.values() if x["active"]]
    gaps = [x["max_gap_ms"] for x in active]
    usage = doc["usage"]
    expected = [8000] if size == 8192 else [2032, 2032, 2032, 1904]
    observed = [b["prefill"] for b in batches]
    valid = observed == expected and all(b["running"] == COUNT and b["requests"] == 1 and not b["cached"]
                                          and b["pending"] == TARGET - sum(expected[:i + 1])
                                          for i, b in enumerate(batches))
    combined = [p["prefill"] for p in passes] == expected and all(
        p["requests"] == 1 and p["decode"] == COUNT and p["dp"] == 0
        and p["sequence"] == passes[0]["sequence"] + i and p["counter"] == passes[0]["counter"] + i
        for i, p in enumerate(passes))
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    confirmed = valid and len(active) == COUNT and usage.get("prompt_tokens") == TARGET and cached == 0
    return dict(prompt=usage.get("prompt_tokens"), cached=cached, start_s=round(t0, 6),
                ttft_ms=round(1000 * (t1 - t0), 3), active=len(active), prefill_log=batches,
                confirmed_inputs=confirmed, mixed_passes=passes, confirmed_mixed=confirmed and combined,
                median_max_gap_ms=round(median(gaps), 3) if gaps else None,
                worst_gap_ms=max(gaps, default=None), visible_fragments=[e["fragments"] for e in active])


class Mixed(Stages):
    """Проверить оба размера на одной A с одинаковыми входами и общим сроком аренды."""

    def __init__(self, plan: dict, root: Path, pause_check) -> None:
        """Оставить только две загрузки и два окна измерений."""
        super().__init__(plan, root, pause_check)
        self.deadline = time.monotonic() + remaining(self.settings, "all")
        self.steps = []
        for arm, size in SIZES.items():
            self.steps.extend([(f"A · смешанный режим {size} и прогрев", 240, "switch", "A"),
                               (f"A · 16 ответов и договор при {size}", 51, "sample", arm)])
        self.reserve = sum(step[1] for step in self.steps)
        check(self.reserve == self.options["budget"] and self.options["doc_ms"] == 550, "Неверные параметры 08b.")
        model = None if self.demo else Path(self.settings["model_dir"])
        if model:
            self.servers = MixedServers(root, str(model))
        self.rows = inputs(model, self.options["doc_ms"])
        self.results = {}

    def monitored(self, label: str) -> tuple[dict, list[dict]]:
        """Подключиться к штатному IPC одной A до подачи и прочитать сообщения после завершения."""
        import zmq

        log = (self.servers._folder / "w0.log").read_text(errors="replace")
        endpoint = re.search(r"FPM: ZMQ PUB bound on (ipc://\S+) \(dp_rank=0\)", log)
        check(bool(endpoint), "Не подтверждён локальный IPC метрик forward pass.")
        with zmq.Context.instance().socket(zmq.SUB) as sock:
            sock.setsockopt(zmq.LINGER, 0)
            sock.setsockopt(zmq.RCVHWM, 20000)
            sock.setsockopt(zmq.SUBSCRIBE, b"")
            sock.connect(endpoint.group(1))
            time.sleep(.4)
            stats = self.point(label, self.rows, 35, 1)
            try:
                passes = forward_passes(sock, self.root / label)
            except (KeyError, TypeError, ValueError, RuntimeError) as error:
                self.note(f"Метрики forward pass не подтверждены. {error}")
                passes = []
        return stats, passes

    def execute(self, action: str, arg: str) -> None:
        """Сверить фактический режим, снять измерение и записать диагностику каждого размера."""
        self.require(self.step_left)
        if action == "switch":
            size = 2048 if self.mode else 8192
            fraction = self.options["fraction"]
            deadline = self.deadline
            self.switch("A", worker_args=("--mem-fraction-static", str(fraction), "--chunked-prefill-size", str(size)))
            self.deadline = deadline
            if not self.demo:
                expected = dict(chunked_prefill_size=size, mem_fraction_static=fraction, enable_mixed_chunk=True,
                                prefill_decode_interval=0, dcp_size=1, page_size=1, enable_unified_memory=False,
                                enable_forward_pass_metrics=True,
                                mamba_radix_cache_strategy="extra_buffer", mamba_track_interval=256,
                                max_prefill_tokens=16384, enable_dynamic_chunking=False, speculative_algorithm=None)
                state = options._state(self)
                check(all(k in state and state[k] == v for k, v in expected.items()), "Настройки 08b не подтверждены.")
            return
        size = SIZES[arg]
        label = f"A-chunk-{arg}-1"
        stats, passes = (self.point(label, self.rows, 35, 1), []) if self.demo else self.monitored(label)
        check(options._usable(stats) and stats["count"] == COUNT + 1, "Не подтверждены все 17 запросов.")
        batches = [] if self.demo else read_batches(self.servers._folder / "w0.log")
        info = observe(self.root / label, size, batches, passes)
        self.results[str(size)] = info
        options._save(self, "A-mixed", self.results)
        self.note(f"{size} · активны {info['active']}/16, TTFT договора {info['ttft_ms']} мс, "
                  f"порции {[b['prefill'] for b in batches]}, медиана максимальной паузы {info['median_max_gap_ms']} мс.")
        self.note(f"Шаги (prefill, decode) {[(p['prefill'], p['decode']) for p in passes]}.")
        if not info["confirmed_mixed"]:
            self.note("Условия схемы не подтверждены полностью. Нужна проверка архива.")

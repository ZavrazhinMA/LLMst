"""Подача по расписанию и при фиксированной параллельности через локальный роутер."""

import http.client
import json
import re
import socket
import subprocess
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

MODEL = "Qwen/Qwen3.6-35B-A3B-FP8"
HOST = "127.0.0.1"
PORT = 30000
CLOCK = time.monotonic
MAX_IN_FLIGHT = 384


def dump(path: Path, data: object) -> None:
    """Сохранить единый JSON с атомарной заменой."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2))
    tmp.replace(path)


def line(data: object) -> str:
    """Сериализовать одну запись журнала."""
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"


def journal(path: Path, data: object) -> None:
    """Дописать событие, доступное при прерывании запуска."""
    with path.open("a", encoding="utf-8") as log:
        log.write(line(data))


def read_stream(response: http.client.HTTPResponse, event: dict, origin: float) -> None:
    """Сохранить время каждой порции SSE, видимый текст, usage и окончание потока."""
    if response.status != 200:
        raise RuntimeError(f"HTTP {response.status}: {response.read(500).decode(errors='replace')}")
    for raw in response:
        if not raw.startswith(b"data:"):
            continue
        at = CLOCK() - origin
        data = raw[5:].strip()
        if data == b"[DONE]":
            event["done"] = True
            return
        payload = json.loads(data)
        if "error" in payload:
            raise RuntimeError(str(payload["error"])[:500])
        if payload.get("usage"):
            event["usage"] = payload["usage"]
        choice = next(iter(payload.get("choices") or []), {})
        chunk = choice.get("delta") or {}
        content = chunk.get("content") or ""
        if chunk.get("reasoning_content") or chunk.get("reasoning"):
            event["reasoning"] = True
        event["text"] += content
        if content.strip():
            event["times"].append(at)
        if choice.get("finish_reason"):
            event["finish"] = choice["finish_reason"]
        # Сохраняем также нестандартные поля SGLang и служебные события.
        event["sse"].append([at, payload])
    raise RuntimeError("Обрыв SSE до [DONE]")


def call(row: dict, messages: list[dict], origin: float, planned: float, timeout: int, deadline: float) -> dict:
    """Выполнить один потоковый запрос без повторов с общим предельным временем."""
    body = dict(row["extra"], model=MODEL, messages=messages, stream=True, max_tokens=row["output_length"])
    payload = line(body).encode()
    start = CLOCK()
    event = dict(id=row["session_id"], group=row["_class"], turn=2 if "delay" in row else 1,
                 request_id=uuid.uuid4().hex, scheduled="timestamp" in row or "delay" in row, planned=planned, start=start - origin, text="", times=[], sse=[], usage={}, finish=None,
                 error=None, burst=row.get("_burst", False), expected=row.get("_expected"))
    stop = min(deadline, start + timeout)
    conn = http.client.HTTPConnection(HOST, PORT, timeout=max(.01, stop - start))
    timer = None
    try:
        if start >= stop:
            raise TimeoutError("Исчерпан бюджет")
        conn.connect()
        sock = conn.sock

        def cancel() -> None:
            """Ограничить весь стрим, включая непрерывную выдачу мелких фрагментов."""
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

        timer = threading.Timer(max(0., stop - CLOCK()), cancel)
        timer.start()
        conn.request("POST", "/v1/chat/completions", payload, {"Content-Type": "application/json", "X-Request-ID": event["request_id"]})
        with conn.getresponse() as response:
            event["status"] = response.status
            event["headers"] = {k: v for k, v in response.getheaders() if k.lower() in (
                "x-request-id", "x-worker-id", "x-worker-url", "x-sglang-worker-url")}
            read_stream(response, event, origin)
    except (OSError, RuntimeError, http.client.HTTPException, ValueError, TypeError) as exc:
        event["error"] = str(exc)[:600] or type(exc).__name__
    finally:
        event["end"] = CLOCK() - origin
        if timer is not None:
            timer.cancel()
        conn.close()
    if event["end"] + origin >= stop:
        event["error"] = "timeout"
    truncated = row.get("_reason_case") and event["finish"] == "length"
    if not event["error"] and (not event.get("finish") or (not event["times"] and not truncated)):
        event["error"] = "Пустой ответ или нет finish_reason"
    return event


def sample(url: str) -> dict:
    """Сохранить выбранные ряды Prometheus со всеми исходными метками."""
    with urlopen(url, timeout=.75) as response:
        lines = response.read().decode().splitlines()
    result = {}
    for value in lines:
        if value.startswith("#") or not re.search(
            r"^(sglang|sgl_router|smg|router)[:_].*(queue|num_running|num_wait|num_decode_|num_prefill_|transfer|worker|load|token_usage|cache_hit|cache_usage|"
            r"dp_attention_|num_retract|prefill|prompt_tokens_total|realtime_tokens_total|mamba_|kv_available_tokens|kv_used_tokens|"
            r"spec_num_steps|spec_num_draft|max_running|generation_tokens|spec_accept|evict|requests_total|responses_total|"
            r"stream_outcome_total|inflight|kv_transf|kv_event|kv_tree)", value
        ):
            continue
        match = re.match(r'^(\S+?(?:\{.*\})?)\s+([-+.eE0-9]+)(?:\s|$)', value)
        if match and "_bucket{" not in value:
            result[match[1]] = float(match[2])
    return result


def monitor(folder: Path, endpoints: dict, start: float, done: threading.Event,
            initial: threading.Event) -> None:
    """Опросить все процессы параллельно раз в секунду и не заполнять пропуски."""
    with ThreadPoolExecutor(max_workers=len(endpoints)) as pool:
        while True:
            final = done.is_set()
            t = CLOCK()
            futures = {name: pool.submit(sample, url) for name, url in endpoints.items()}
            for name, future in futures.items():
                try:
                    record = {"values": future.result()}
                except Exception as exc:
                    record = {"error": str(exc)}
                journal(folder / "metrics.jsonl", dict(at=t - start, source=name, read=CLOCK() - t, final=final, **record))
            initial.set()
            if final:
                break
            done.wait(max(0, t + 1 - CLOCK()))


def play(folder: Path, rows: list[dict], timeout: int, duration: float, concurrency: int,
         deadline: float, endpoints: dict) -> None:
    """Выполнить расписание, сохранив пропущенные вызовы в исходном плане."""
    sessions = {}
    for row in rows:
        sessions.setdefault(row["session_id"], []).append(row)
    starts = sorted(sessions.values(), key=lambda pair: pair[0].get("timestamp", 0))
    if not starts or any(len(pair) > 2 or "delay" in pair[0] for pair in starts):
        raise ValueError("Неверная группировка сессий")
    if concurrency and any(len(pair) != 1 for pair in starts):
        raise ValueError("Для N нужны независимые одиночные запросы")
    origin = CLOCK()
    lock = threading.Lock()
    finish = threading.Event()
    fatal = threading.Event()
    initial = threading.Event()
    sampler = threading.Thread(target=monitor, args=(folder, endpoints, origin, finish, initial), daemon=True)
    gpu_file = (folder / "gpu.csv").open("w")
    gpu = None

    def wait_until(planned: float) -> bool:
        """Не допустить новых стартов после исчерпания общего бюджета."""
        delay = min(origin + planned, deadline) - CLOCK()
        if delay > 0:
            fatal.wait(delay)
        return not fatal.is_set() and CLOCK() < deadline

    def session(pair: list[dict]) -> None:
        """Второй ход продолжает фактический ответ с паузой после его завершения."""
        planned = CLOCK() - origin if concurrency else pair[0]["timestamp"] / 1000
        if fatal.is_set() or concurrency and planned >= duration:
            return
        history = []
        for row in pair:
            if fatal.is_set():
                return
            history.extend(row["messages"])
            event = call(row, history, origin, planned, timeout, deadline)
            if event["error"] and re.search(
                r"out of memory|\boom\b|cuda error|connection refused|connection reset|remote end closed|HTTP 50[0234]",
                event["error"], re.IGNORECASE
            ):
                fatal.set()
            with lock:
                journal(folder / "events.jsonl", event)
            if event["error"] or len(pair) == 1 or row is pair[-1]:
                return
            history.append({"role": "assistant", "content": event["text"]})
            planned = event["end"] + pair[1]["delay"] / 1000
            if not wait_until(planned):
                return

    try:
        try:
            gpu = subprocess.Popen(
                ["nvidia-smi", "--query-gpu=timestamp,uuid,utilization.gpu,memory.used,memory.free,temperature.gpu,power.draw",
                 "--format=csv,nounits", "-l", "1"], stdout=gpu_file, stderr=subprocess.STDOUT)
        except OSError as exc:
            gpu_file.write(str(exc))
        sampler.start()
        if not initial.wait(2):
            raise RuntimeError("Начальный снимок метрик не получен")
        baseline = origin
        origin = CLOCK()
        dump(folder / "clock.json", {"monotonic": origin, "utc_epoch": time.time(), "baseline": baseline})
        with ThreadPoolExecutor(max_workers=concurrency or min(MAX_IN_FLIGHT, len(starts))) as pool:
            try:
                jobs = []
                for pair in starts:
                    if not wait_until(0 if concurrency else pair[0]["timestamp"] / 1000):
                        break
                    jobs.append(pool.submit(session, pair))
                for job in jobs:
                    job.result()
                if fatal.is_set():
                    raise RuntimeError("Ошибка GPU или транспорта. Дальнейшая подача остановлена, проверьте events.jsonl")
                if not concurrency:
                    wait_until(duration)
            except BaseException:
                # До ожидания потоков в __exit__ остановить очередь N и ожидание второго хода.
                fatal.set()
                raise
    finally:
        finish.set()
        if sampler.ident is not None:
            sampler.join(3)
        if gpu is not None:
            gpu.terminate()
            try:
                gpu.wait(2)
            except subprocess.TimeoutExpired:
                gpu.kill()
                gpu.wait()
        gpu_file.close()

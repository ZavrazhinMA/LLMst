"""Синтетические события для проверки маршрута без сети, ожидания и GPU."""

import json
from pathlib import Path

from traffic import journal, line


class Simulator:
    """Подменяет только ответы стенда, не расчёты и не логику принятия решений."""

    def __init__(self) -> None:
        """Подготовить состояние виртуального сервера."""
        self.state = {}
        self.mode = ""

    def switch(self, mode: str, deadline: float, worker_args: tuple = (), **config) -> None:
        """Воспроизвести важные для управления параметры."""
        flags = dict(zip(worker_args[::2], worker_args[1::2]))
        self.mode = mode
        fraction = float(flags.get("--mem-fraction-static", .85))
        self.state = dict(max_running_requests_cap=None, effective_max_running_requests_per_dp=64,
                          chunked_prefill_size=int(flags.get("--chunked-prefill-size", 8192)),
                          mem_fraction_static=fraction, max_total_tokens=None,
                          memory_usage={"token_capacity": round(fraction * 60000)},
                          speculative_algorithm=flags.get("--speculative-algorithm"),
                          speculative_adaptive=False, linear_attn_verify_backend=flags.get("--linear-attn-verify-backend"),
                          speculative_num_steps=3, speculative_eagle_topk=1, speculative_num_draft_tokens=4)

    def simulate(self, folder: Path, rows: list[dict], duration: float, concurrency: int) -> None:
        """Проиграть условный успех и срыв, чтобы проверить обработку обоих исходов."""
        delays = {}
        busy = len(rows) / max(1, duration) >= 8 and not concurrency
        workers = 2 if self.mode in {"C", "P"} else 1
        tail = 0.
        with (folder / "events.jsonl").open("w") as log:
            for i, row in enumerate(rows):
                group, sid = row["_class"], row["session_id"]
                mix = row.get("_mtp_mix")
                if "delay" in row:
                    start = delays[sid] + row["delay"] / 1000
                elif concurrency:
                    start = (i // concurrency) * .8 + (i % concurrency) * .0001
                else:
                    start = row["timestamp"] / 1000
                first = start + .06 + (i % 5) * .015 + (i / len(rows) * 12 if busy else 0)
                generation = group in {"code", "text"}
                end = start + .799 if mix else first + (9 if generation else .55)
                tokens = 60 if mix else (900 if generation else 20)
                simulated = {}
                if mix and self.state.get("speculative_algorithm"):
                    details = dict(spec_num_correct_drafts=30, spec_num_proposed_drafts=90, spec_verify_ct=30)
                    simulated["sse"] = [[end, {"sglext": {"spec_tokens_details": [details]}}]]
                delays[sid] = end
                tail = max(tail, end)
                text = json.dumps(row["_expected"]) if row.get("_expected") else "ИМИТАЦИЯ"
                if row.get("_reason_case"):
                    enabled = row["extra"]["chat_template_kwargs"]["enable_thinking"]
                    delay = .35 if enabled and i % 4 else 0
                    first += delay
                    end = first + .2
                    simulated["reasoning"] = bool(delay)
                log.write(line(dict(id=sid, group=group, turn=2 if "delay" in row else 1,
                                    expected=row.get("_expected"), error=None, finish="stop", text=text,
                                    burst=row.get("_burst", False), times=[first, end - .02],
                                    usage=dict(prompt_tokens=row.get("_target_input", 110), completion_tokens=tokens),
                                    start=start, end=end, planned=start, simulated=True, **simulated)))
        for t in range(int(max(tail, 0 if concurrency else duration)) + 1):
            for worker in range(workers):
                queue = max(0, min(t, duration) - 5 - 4 * max(0, t - duration)) if busy else 0
                active = min(self.state.get("max_running_requests_cap") or 12, concurrency or 4 + t % 4)
                journal(folder / "metrics.jsonl", dict(at=t, source=f"w{worker}", simulated=True,
                                                       values={"sglang:num_queue_reqs": queue,
                                                               "sglang:num_running_reqs": active,
                                                               "sglang:token_usage": .1 + queue * .02}))

    def preflight(self) -> None:
        """В имитации нет удалённой системы."""

    def reset(self, deadline: float) -> None:
        """В имитации нет кэша."""

    def pd_probe(self, deadline: float) -> None:
        """Никакая имитация не подтверждает транспорт между фазами."""

    def close(self) -> None:
        """Завершить имитацию без системных команд."""

"""Подписи, общие оси и сопоставимые графики без подключения к Grafana."""

import json
import math
from html import escape
from pathlib import Path
from statistics import median

COLORS = ("#00665c", "#b74723", "#4361ba", "#915192", "#936808", "#344155")
STYLE = """
<style>
.sgr{font:14px/1.5 system-ui,sans-serif;color:#142e39;background:#fff;padding:16px;max-width:1200px;margin:auto}
.sgr h2,.sgr h3{margin:12px 0 6px;color:#143942}.sgr p{margin:8px 0}.sgr table{font:13px system-ui;
border-collapse:collapse;display:block;overflow:auto;color:#142e39;background:#fff;text-align:right}
.sgr th,.sgr td{padding:7px;border-bottom:1px solid #d5e0e0;white-space:nowrap;color:#142e39;background:#fff}
.sgr th{background:#e8f4f3}.sgr svg{width:100%;height:auto}.sgr .warn{color:#993910}
.sgr .pair{display:flex;flex-wrap:wrap;gap:12px}.sgr .pane{flex:1;min-width:315px}
.sgr .demo{font-weight:bold;color:#8e3916;border:1px solid #c66336;padding:6px}
</style>
"""


def show_num(value: float | None) -> str:
    """Различать ноль и отсутствие наблюдения."""
    return "—" if value is None else f"{value:.3g}"


def reasoning_values(point: dict, base: dict | None) -> list[str]:
    """Сравнить время по совпадающим вопросам, исключив обрывы и незавершённые ответы."""
    data = point["reasoning"]
    cases = [c for c in data["cases"] if c["complete"]]
    fields = ("ttft", "e2e")
    values = [show_num(median(c[k] for c in cases)) if cases else "—" for k in fields]
    ratios = ["—", "—"]
    count = "—"
    if base and data["effort"] != "off":
        mismatch = data["input_id"] != base["reasoning"]["input_id"]
        issue = "разные входы" if mismatch else check_delivery(point) or check_delivery(base)
        if issue:
            count = issue
        else:
            off = {c["id"]: c for c in base["reasoning"]["cases"] if c["complete"] and c["ttft"] and c["e2e"]}
            pairs = [(off[c["id"]], c) for c in cases if c["id"] in off]
            count = str(len(pairs))
            if pairs:
                ratios = [f'{median(after[k] / before[k] for before, after in pairs):.2f}×' for k in fields]
    return [data["effort"].upper(), f'{len(cases)}/{point["expected"]}', str(point["delivery"]["reasoning"]),
            *values, *ratios, count, str(point["delivery"]["length"]), str(point["errors"])]


def reasoning_table(points: list[dict]) -> str:
    """Показать задержки и парные отношения к OFF отдельно для каждой попытки."""
    attempts = {}
    for p in points:
        attempts.setdefault(p["label"].rsplit("-", 1)[0], {})[p["reasoning"]["effort"]] = p
    html = []
    for name, arms in attempts.items():
        rows, details = [], []
        for p in arms.values():
            cells = reasoning_values(p, arms.get("off"))
            rows.append("<tr>" + "".join(f"<td>{escape(v)}</td>" for v in cells) + "</tr>")
            for case in p["reasoning"]["cases"]:
                status = case["error"] or case["finish"] or "нет вызова"
                if not case["complete"] and not case["error"]:
                    status += " · неполный"
                row = [cells[0], case["id"], case["question"], show_num(case["ttft"]), show_num(case["e2e"]),
                       "да" if case["reasoning"] else "нет", status]
                details.append("<tr>" + "".join(f"<td>{escape(v)}</td>" for v in row) + "</tr>")
        mode = name.partition("-")[0]
        html.append(f"<h2>Время ответа на {escape(mode)} · {escape(name)}</h2>"
                    "<table><tr><th>Режим</th><th>Полных</th><th>С рассуждением</th><th>До текста, с</th>"
                    "<th>До конца, с</th><th>Старт / OFF</th><th>Конец / OFF</th><th>Пар</th>"
                    "<th>Лимит токенов</th><th>Ошибки</th></tr>" + "".join(rows) + "</table>"
                    "<p>Медианы по полным ответам от отправки запроса. Старт — первый видимый текст. "
                    "Множитель — медиана отношений ON/OFF для одних и тех же вопросов. "
                    "С рассуждением — сколько потоков фактически содержали рассуждение.</p>"
                    "<details><summary>Время по каждому вопросу</summary><table><tr><th>Режим</th><th>ID</th>"
                    "<th>Вопрос</th><th>До текста, с</th><th>До конца, с</th><th>Рассуждение</th>"
                    "<th>Исход</th></tr>" + "".join(details) + "</table></details>")
    return "".join(html)


def table(points: list[dict]) -> str:
    """Не объединять классы или вызовы с заданиями."""
    trials = [p for p in points if "reasoning" in p]
    if trials:
        rest = [p for p in points if "reasoning" not in p]
        return reasoning_table(trials) + (table(rest) if rest else "")
    rows = []
    for p in points:
        for name, g in p["groups"].items():
            proof = f'{g["verified"]}/{g["tasks"]}' if g["judged"] else "—"
            cells = [p["label"], name, f'{g["timely"]}/{g["tasks"]}', proof,
                     f'{g["errors"]}/{g["sent"]}', g["per_min"], show_num(g["verified_per_min"])]
            cells += [show_num(g[key]) for key in ("ttft", "wire_first", "gap", "tpot_ms", "e2e", "wire_e2e", "lag", "prompt", "tokens")]
            cells += [p["output_tps"], p["peak_client"]]
            rows.append("<tr>" + "".join(f"<td>{escape(str(x))}</td>" for x in cells) + "</tr>")
    heads = ("Режим", "Класс", "В срок", "Из них верны / план", "Ошибки / вызовы", "В срок/мин",
             "Верны в срок/мин", "Старт, с", "От HTTP, с", "Пауза, с", "TPOT≈, мс", "E2E, с", "От HTTP, с", "Дрейф, с", "Вход", "Выход", "Всего ток/с", "Пик N")
    return ("<table><thead><tr>" + "".join(f"<th>{x}</th>" for x in heads) + "</tr></thead><tbody>"
            + "".join(rows) + "</tbody></table><p>Задержки и длины — p95 по наблюдениям. "
            "Пик N и ток/с относятся ко всей точке. Прочерк означает отсутствие оценки.</p>")


def series(point: dict) -> list:
    """Отобрать одинаковые группы графиков для обеих сторон."""
    flow = {key: [(row[0], row[i]) for row in point["timeline"]]
            for i, key in enumerate(("t", "старты", "исходы", "в работе")) if i}
    if not point["concurrency"]:
        flow["план"] = [(row[0], row[4]) for row in point["timeline"]]
    metrics = point["metrics"]
    data = point["panels"]

    def group(key: str) -> dict:
        """Сохранить разделение источников, метки доступны в summary.json."""
        return {name.split("/", 1)[1]: row["data"] for name, row in metrics.items() if name.startswith(key + "/")}

    classes = set(point["groups"])
    first_limit = 2 if classes <= {"Chat", "N"} else 3 if classes <= {"text", "code"} else None
    end_limit = 10 if classes == {"D"} else 30 if classes <= {"Chat", "N"} else 90 if classes <= {"text", "code"} else None
    return [
        ("Подача и исходы за секунду", {k: v for k, v in flow.items() if k != "в работе"}, None),
        ("Открытые вызовы на конец секунды", {"клиент": flow["в работе"]}, None),
        ("Очередь, запросы", group("queue"), None), ("Активные запросы", group("active"), point.get("cap")),
        ("Первый текст, с", data.get("ttft", {}), first_limit),
        ("Макс. пауза, с", data.get("gap", {}), 1 if first_limit == 2 else None),
        ("Весь ответ, с", data.get("e2e", {}), end_limit),
        ("До текста от отправки, с", data.get("wire_first", {}), None),
        ("E2E от отправки, с", data.get("wire_e2e", {}), None),
        ("Дрейф клиента, с", data.get("lag", {}), 0.1),
        ("Среднее после старта, мс/токен (оценка)", data.get("tpot_ms", {}), 50 if end_limit == 90 else None),
        ("Вход, токены", data.get("prompt", {}), None), ("Выход, токены", data.get("tokens", {}), None),
        ("Из кэша, токены", data.get("cached", {}), None),
        ("Пул состояний, доля", group("mamba"), None), ("Возвраты, счётчик", group("retract"), None),
        ("Занятость пула, доля", group("kv"), None), ("Попадания в кэш, доля", group("hits"), None),
        ("GPU, % · шаг nvidia-smi ≈ 1 с", group("gpu"), None),
        ("Свободная VRAM, МиБ", group("vram_free"), None),
        ("Доступные токены KV", group("kv_free"), None), ("Доступные слоты GDN", group("gdn_free"), None),
        ("P · согласование", group("bootstrap"), None), ("P · в пути", group("inflight"), None),
        ("P · до выделения", group("prealloc"), None), ("P · передача", group("transfer"), None),
        ("P · приём в RAM", group("receive"), None),
    ]


def charts(points: list[dict]) -> str:
    """Нарисовать общую шкалу для каждой строки пары, не соединять пропуски опроса."""
    panels = [series(p) for p in points]
    end = max(1, math.ceil(max(p["seconds"] for p in points)))
    blocks = []
    for index, (title, _, _) in enumerate(panels[0]):
        curves = [panel[index][1] for panel in panels]
        values = [y for family in curves for data in family.values() for _, y in data]
        if index >= 7 and not values:
            continue
        limits = [panel[index][2] or 0 for panel in panels]
        top = max(max(values, default=0), *limits) or 1
        for_side = []
        for point, family, limit in zip(points, curves, limits):
            pic = ['<svg viewBox="0 0 460 124" xmlns="http://www.w3.org/2000/svg" font-size="11" fill="#264653">',
                   '<path d="M47 22 H444 M47 60 H444 M47 98 H444" stroke="#d4dfe3" fill="none"/>',
                   f'<text x="0" y="26">{show_num(top)}</text><text x="30" y="99">0</text>',
                   f'<text x="45" y="116">0</text><text x="444" y="116" text-anchor="end">{end} с</text>']
            if limit:
                pos = 98 - limit * 76 / top
                pic.append(f'<path d="M47 {pos} H444" stroke="#b42538" stroke-dasharray="4 4"/>')
            if point["label"].endswith(("Lite1", "X1")):
                pic.append(f'<rect x="{47+397*20/end}" width="{397*20/end}" y="22" height="76" fill="#ffb02e" opacity=".18"/>')
            if not any(family.values()):
                pic.append('<text x="140" y="54">Нет наблюдений</text>')
            for i, (name, data) in enumerate(family.items()):
                color = COLORS[i % len(COLORS)]
                pic.append(f'<text x="{47 + i * 87}" y="13" fill="{color}">{escape(name)}</text>')
                coords, last = [], -10
                for t, value in data:
                    x, y = 47 + 397 * t / end, 98 - value * 76 / top
                    if 4 <= index <= 13 or len(data) == 1:
                        pic.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="2" fill="{color}" opacity=".72"/>')
                    else:
                        cmd = "M" if t - last > 1.65 else "L"
                        coords.append(f"{cmd}{x:.2f} {y:.2f}")
                    last = t
                pic.append(f'<path d="{" ".join(coords)}" fill="none" stroke="{color}" stroke-width="1.8"/>')
            label = escape(point["label"])
            for_side.append(f'<div class="pane"><b>{label}</b>' + "".join(pic) + "</svg></div>")
        blocks.append(f'<h3>{title}</h3><div class="pair">' + "".join(for_side) + "</div>")
    return ("".join(blocks[:5]) + '<details><summary>Паузы, длины, время выдачи, память и GPU</summary>' + "".join(blocks[5:]) + "</details>")


def diagnosis(p: dict) -> str:
    """Сформулировать только выводы уровня одиночной точки."""
    if "reasoning" in p:
        return '<p class="warn">' + escape(" · ".join(p["notes"])) + "</p>"
    goal = f'Параллельность N = {p["concurrency"]}.' if p["concurrency"] else "Подача по расписанию."
    if "mtp" in p:
        goal = f'Одна H100 · MTP {p["mtp"]["arm"]} · N = {p["concurrency"]}.'
    result = "Проверка сроков и ошибок пройдена" if p["ok"] else "Есть нарушения или неполные данные"
    messages = " · ".join(p["notes"])
    return (f'<p><b>{escape(p["label"])}</b> · {goal} <b>{result}</b>. Вызовов {p["count"]}/{p["expected"]}. '
            f'Выпуск {p["output_tps"]} ток/с.</p><p class="warn">{escape(messages)}</p>')


def block(points: list[dict], title: str, *, figures: bool = True) -> str:
    """Собрать переносимый HTML без внешних ресурсов."""
    warning = '<p class="demo">ИМИТАЦИЯ · условные данные для проверки запуска</p>' if points[0]["demo"] else ""
    section = ("".join(map(diagnosis, points)) + verdict(points)) if figures else ""
    return (STYLE + '<section class="sgr">' + warning + f'<h2>{escape(title)}</h2>' + section + table(points)
            + (extra(points) + charts(points) if figures else "") + "</section>")


def pairs(points: list[dict]) -> list[tuple]:
    """Связать контроль с изменением, не подменять отсутствие контроля другой нагрузкой."""
    found = {p["label"]: p for p in points}
    levels, comparisons, previous = {}, [], {}
    for p in points:
        name = p["label"]
        if "reasoning" in p:
            continue
        if "-" not in name:
            continue
        mode, suffix = name.split("-", 1)
        prefix = suffix.split("-")[0]
        if prefix in {"cap", "mem", "chunk", "routing", "mtp", "base"}:
            prior = name.replace("-after", "-before").replace("-mtp-", "-base-").replace("cache_aware", "round_robin")
            if prior != name and prior in found and found[prior]["trace_id"] == p["trace_id"]:
                comparisons.append((found[prior], p, "Контроль и изменение"))
            if prefix == "chunk" and name.endswith("-1") and name[:-1] + "0" in found:
                comparisons.append((found[name[:-1] + "0"], p, "Те же чаты с добавкой D"))
            if prefix in {"base", "mtp"} and name.endswith("-G1") and name[:-1] + "0" in found:
                comparisons.append((found[name[:-1] + "0"], p, "Две частоты длинной выдачи"))
            continue
        base, _, attempt = name.rpartition("-r")
        repeated = attempt.isdigit() and base in found
        key = base.split("-", 1)[1] if repeated else suffix
        sample = (key, p["trace_id"], p.get("duration"))
        for other in {"C": ["A"], "B": ["A", "C"], "E": ["B"], "F": ["E"], "P": ["C"]}.get(mode, []):
            prior = previous.get((other, sample))
            if prior:
                comparisons.append((prior, p, "Одинаковые входы"))
        prior = previous.get((mode, sample))
        previous[mode, sample] = p
        if repeated:
            comparisons.append((prior or found[base], p, "Повтор" if prior else "Изменён объём или окно подачи"))
            continue
        if prefix.startswith("N"):
            kind, level = "N", suffix[1:]
        elif "-" in suffix:
            kind, level = suffix.split("-", 1)
        else:
            kind, level = suffix[:-1], suffix[-1]
        try:
            number = float(level)
        except ValueError:
            if name.endswith("-burst") and name[:-5] + "base" in found:
                comparisons.append((found[name[:-5] + "base"], p, "Контроль и пик"))
            continue
        levels.setdefault((mode, kind), []).append((number, p))
    for group in levels.values():
        ordered = [point for _, point in sorted(group, key=lambda x: x[0])]
        for a, b in zip(ordered, ordered[1:]):
            comparisons.append((a, b, "Соседние уровни"))
    return comparisons


def save_report(directory: Path, points: list[dict]) -> None:
    """Оставить открываемый после отключения VM отчёт с одиночными и парными панелями."""
    if not points:
        return
    path = directory / "report.html"
    with path.open("w", encoding="utf-8") as file:
        file.write('<!doctype html><meta charset="utf-8"><title>SGLang · замеры</title>')
        file.write('<section class="sgr"><h2>Журнал SGLang · ' + escape(directory.name) + '</h2></section>')
        file.write(block(points, "Измеренные точки", figures=False))
        file.write('<section class="sgr"><p>По горизонтали — секунды от начала подачи. Задержки привязаны к старту запроса. '
                   'Пунктир — порог показателя, жёлтая полоса — всплеск запросов с документами. '
                   'w0/0 — источник и номер ряда.</p></section>')
        file.write(overview(points))
        for a, b, title in pairs(points):
            text = f'{title} · {a["label"]} → {b["label"]}'
            file.write(f'<details class="sgr"><summary>{escape(text)}</summary>' + block([a, b], title) + "</details>")
        for p in points:
            file.write(f'<details class="sgr"><summary>{escape(p["label"])}</summary>' + block([p], "Замер") + "</details>")
        timing = directory / "experiments.log"
        if timing.exists():
            file.write('<details class="sgr"><summary>Журнал UTC</summary><pre>' + escape(timing.read_text()) + '</pre></details>')
        diagnostics = directory / "diagnostics.json"
        if diagnostics.exists():
            data = json.dumps(json.loads(diagnostics.read_text()), ensure_ascii=False, indent=2)
            file.write(f'<section class="sgr"><h2>Диагностика</h2><pre>{escape(data)}</pre></section>')

def extra(points: list[dict]) -> str:
    """Показать метки времени, паузы на общих чатах и доступные дельты по процессам."""
    rows = []
    for p in points:
        details = ""
        if p.get("start"):
            details += f'<p>{escape(p["start"])} — {escape(p["end"])} UTC · {escape(p["label"])}</p>'
        if p["concurrency"]:
            s = p["saturation"]
            details += (f'<p>Удержание ≥80% уровня N в {s["fraction"]:.0%} интервала '
                        f'от достижения N до последнего старта. Завершений на нём {s["exits"]}.</p>')
        if p["cap"] is None:
            details += "<p>Общий лимит активности не подтверждён. См. состояния отдельных планировщиков.</p>"
        if p["tracks"]:
            dots = []
            scale = max(q["seconds"] for q in points)
            for i, times in enumerate(p["tracks"].values()):
                dots.extend(f'<circle cx="{50+t*530/scale:.2f}" cy="{15+i*20}" r="1.7" fill="#00665c"/>' for t in times)
                dots.append(f'<text x="0" y="{18+i*20}" font-size="11">Чат {i+1}</text>')
            details += (f'<p>Фрагменты SSE · 0–{scale:g} с. Вертикальная линия — конец окна подачи (1 с).</p>'
                        f'<svg viewBox="0 0 600 76"><path d="M{50+530/scale} 0v75" stroke="#b42538"/>'
                        + "".join(dots) + '</svg>')
        counters = {v["key"] + " · " + k: v["delta"] for k, v in p["metrics"].items() if "delta" in v}
        if counters:
            details += '<details><summary>Прирост счётчиков за окно</summary><pre>' + escape(
                json.dumps(counters, ensure_ascii=False, indent=2)) + "</pre></details>"
        if p["burst_stats"]:
            for name, stats in p["burst_stats"].items():
                details += (f'<p>{name} · верны в срок {stats["accepted"]}/{stats["plan"]}, '
                            f'p95 E2E {show_num(stats["e2e_p95"])} с</p>')
        if p["peak_gaps"]:
            details += (f'<details><summary>Паузы на [20, 40) с · p95 {show_num(p["peak_gap"])} с. '
                        f'Выдавали на границе 20 с — {len(p["crossing"])}</summary><pre>'
                        + escape("\n".join(f"{key} · {a:.3f}–{b:.3f} · {gap:.3f} с" for key, a, b, gap in p["peak_gaps"]))
                        + '</pre></details>')
        rows.append(f'<div class="pane">{details}</div>')
    return '<div class="pair">' + "".join(rows) + '</div>'


def check_delivery(point: dict) -> str:
    """Проверить полноту подачи до интерпретации времени обслуживания."""
    audit = point.get("delivery", {})
    if point["count"] != point["expected"] or audit.get("matched") != point["expected"]:
        return "не подтверждены все ходы"
    if point["lag"] is None or point["lag"] > .1:
        return "опоздал клиент"
    if not point["demo"]:
        if audit.get("received") is None:
            return "нет сверки роутера"
        if audit["received"] != point["count"]:
            return "расходится вход роутера"
    allowed = point.get("reasoning", {}).get("effort") in ("on", "low", "high")
    if point["errors"] or audit.get("missing_usage") or (audit.get("reasoning") and not allowed):
        return "проверить ошибки и usage"
    if not point["concurrency"] and not point.get("worker_coverage"):
        return "неполные метрики"
    return ""


def delivery_table(points: list[dict]) -> str:
    """Отделить расписание, попытки клиента, реальный вход роутера и служебное окончание."""
    rows, replicas = [], []
    for p in points:
        audit = p.get("delivery", {})
        for key, counts in sorted(audit.get("replicas", {}).items()):
            split = " / ".join(str(counts.get(slot, 0)) for slot in ("w0", "w1", "unknown"))
            replicas.append(f'<tr><td>{escape(p["label"])}</td><td>{escape(key)}</td><td>{split}</td></tr>')
        values = [p["label"], p["expected"], audit.get("matched"), p["count"], audit.get("received"),
                  None if p["concurrency"] else show_num(audit.get("max_lag")), audit.get("missing_usage"),
                  audit.get("outside"), audit.get("length"), audit.get("reasoning")]
        rows.append("<tr>" + "".join(f'<td>{escape(str(v)) if v is not None else "—"}</td>' for v in values) + "</tr>")
    distribution = ("<h3>Две копии · фактические вызовы по классам</h3>"
                    "<p>По идентификатору запроса в журнале роутера. У диалога учитываются оба хода. "
                    "Запросы без привязки к реплике учтены отдельно.</p>"
                    "<table><tr><th>Точка</th><th>Класс</th><th>w0 / w1 / неизвестно</th></tr>"
                    + "".join(replicas) + "</table>") if replicas else ""
    return ("<details><summary>Проверка подачи · план, клиент и вход роутера</summary>"
            "<p>Сверка по ID, классу и номеру хода. Прирост счётчика POST /v1/chat/completions на роутере "
            "подтверждает только число вызовов. Прочерк — нет оценки. В симуляторе нет роутера. "
            "Для N время старта запросов не фиксировано.</p>"
            "<table><tr><th>Точка</th><th>План</th><th>Совпали</th><th>Попытки</th><th>Роутер</th>"
            "<th>Макс. дрейф, с</th><th>Без длин</th><th>D вне ±10%</th><th>По лимиту</th><th>Рассуждения</th>"
            "</tr>" + "".join(rows) + "</table>" + distribution + "</details>")


def profile_comparison(points: list[dict]) -> str:
    """Сопоставить результаты трёх схем по видам работы на каждом одинаковом наборе заданий."""
    titles = {"D": "Договоры", "text": "Генерация текста", "code": "Генерация кода", "Chat": "Диалоги"}
    profiles = {"D": ("договоров/с", ["D"]), "G": ("заданий/с", ["text", "code"]),
                "Chat": ("диалогов/с", ["Chat"]), "X": ("× общего потока", list(titles))}
    rows = []
    for profile, (unit, classes) in profiles.items():
        levels = {}
        for point in points:
            fields = point["label"].split("-")
            if len(fields) == 3 and fields[0] in ("C", "B", "E") and fields[1] == profile:
                levels.setdefault(float(fields[2]), {})[fields[0]] = point
        for rate, modes in sorted(levels.items()):
            identical = len({p["trace_id"] for p in modes.values()}) == 1
            shared = set("CBE")
            for key in classes:
                cells, passed = [], []
                for i, mode in enumerate("CBE"):
                    point = modes.get(mode)
                    group = point and point["groups"].get(key)
                    if not group or not group["tasks"]:
                        cells.append("<td>нет замера</td>")
                        continue
                    n = group["tasks"]
                    good = group["verified"] if key == "D" else group["timely"]
                    fraction = good / n
                    issue = check_delivery(point)
                    if not identical:
                        issue = "разные входы"
                    elif key == "D" and point.get("delivery", {}).get("outside"):
                        issue = "иная длина D"
                    elif key == "D" and group["judged"] != n:
                        issue = "нет полной сверки"
                    elif group["errors"]:
                        issue = "есть ошибки"
                    elif fraction < .95:
                        issue = "ниже 95%"
                    elif point["rising"]:
                        issue = "растёт очередь"
                    elif key in ("text", "code") and (group["median_tokens"] or 0) < 768:
                        issue = "короткие ответы"
                    elif good - group.get("sensitive", 0) < .95 * n:
                        issue = "влияет закрытие"
                    if not issue:
                        passed.append(mode)
                    cells.append(f'<td>{good}/{n} · {fraction:.1%}<div style="width:125px;background:#dfe8ea">'
                                 f'<div style="width:{fraction:.3%};height:7px;background:{COLORS[i]}"></div></div>'
                                 f'<small class="warn">{issue}</small></td>')
                result = ", ".join(passed) or "нет"
                shared.intersection_update(passed)
                if len(modes) < 3 or not identical:
                    result = "нет общей тройки"
                work = ("X · " if profile == "X" else "") + titles[key]
                rows.append(f"<tr><td>{work}</td><td>{rate:g} {unit}</td>" + "".join(cells) + f"<td>{result}</td></tr>")
            if profile == "X":
                accepted = ", ".join(m for m in "CBE" if m in shared) or "нет"
                if len(modes) < 3 or not identical:
                    accepted = "нет общей тройки"
                rows.append(f'<tr><th>Смешанный поток X</th><th>{rate:g}×</th><th colspan="3">Все четыре класса одновременно</th>'
                            f'<th>{accepted}</th></tr>')
    if not rows:
        return ""
    return ("<h3>Доля заданий в срок по типам нагрузки</h3>"
            "<p>Для договоров учитывается также точность. Для диалога оба ответа должны уложиться в срок. "
            "В потоке X порог проверяется по каждому классу.</p>" + delivery_table(points) +
            "<table><thead><tr><th>Профиль</th><th>Нагрузка</th><th>C · две реплики</th>"
            "<th>B · Tensor Parallelism</th><th>E · Tensor Parallelism и Expert Parallelism</th><th>К проверке</th></tr></thead><tbody>"
            + "".join(rows) + "</tbody></table><p>Отбор для дальнейшей проверки — от 95% без отмеченных нарушений. "
            "Влияние закрытия фиксируется, если учёт времени закрытия потока снижает долю ниже 95%. "
            "Качество генерации и воспроизводимость требуют отдельной проверки.</p>")


def mtp_acceptance(stats: dict | None) -> str:
    """Показать отношение сумм и покрытие потоков, сохранив отличие нуля от пропуска."""
    if not stats:
        return "—"
    coverage = f'SSE {stats["measured"]}/{stats["planned"]}'
    if stats["fraction"] is None:
        return f"нет оценки · {coverage}"
    return f'{stats["accepted"]}/{stats["proposed"]} ({stats["fraction"]:.1%}) · {coverage}'


def mtp_issue(off: dict | None, on: dict | None) -> str:
    """Ограничить вывод о скорости сопоставимыми парами с подтверждённой нагрузкой."""
    if not off or not on:
        return "нет пары"
    if off["trace_id"] != on["trace_id"]:
        return "разные входы"
    for p in (off, on):
        if reason := check_delivery(p):
            return reason
        if p["mtp"]["complete"] != p["expected"]:
            return "не все ответы завершены"
        if not p["saturation"]["held"] or p["peak_client"] != p["concurrency"]:
            return "N не удержан"
    return ""


def mtp_comparison(points: list[dict]) -> str:
    """Сравнить общую выдачу смеси и медианы скорости ответов внутри каждого класса."""
    levels = {}
    for p in points:
        levels.setdefault(p["concurrency"], {})[p["mtp"]["arm"]] = p
    rows = []
    for n, arms in sorted(levels.items()):
        off, on = arms.get("OFF"), arms.get("ON")
        issue = mtp_issue(off, on)
        for key, title in (("", "Вся смесь"), ("code", "Код"), ("text", "Документы"), ("Chat", "Диалоги")):
            values, sizes, counts = [], [], []
            for p in (off, on):
                if not key:
                    values.append(p["output_tps"] if p else None)
                    continue
                speed = p["mtp"]["speed"][key] if p else {}
                values.append(speed.get("median_tps"))
                sizes.append(show_num(p["groups"][key]["median_tokens"]) if p else "—")
                counts.append(speed.get("n"))
            a, b = values
            valid = not issue and (not key or counts == [off["groups"][key]["tasks"], on["groups"][key]["tasks"]])
            delta = f"{100 * (b / a - 1):+.1f}%" if valid and a and b else issue or "мало данных о скорости"
            accepted = mtp_acceptance(on["mtp"]["acceptance"].get(key)) if on and key else "—"
            cells = [n, title, show_num(a), show_num(b), delta, " → ".join(sizes) or "—", accepted]
            rows.append("<tr>" + "".join(f"<td>{escape(str(x))}</td>" for x in cells) + "</tr>")
    return ("<h2>MTP на одной H100 · OFF → ON</h2>"
            "<p>N — одновременные запросы ко всей смеси. Вся смесь — общий выпуск от старта до последнего ответа. "
            "Внутри класса — медиана скорости выдачи после первого фрагмента по завершённым ответам. "
            "Скорость зависит от длины ответа.</p>"
            "<table><tr><th>N</th><th>Нагрузка</th><th>OFF, ток/с</th><th>ON, ток/с</th>"
            "<th>Изменение скорости</th><th>Медиана токенов</th><th>Принято / предложено при ON</th></tr>"
            + "".join(rows) + "</table><p>SSE — число ответов со счётчиками из запланированных. "
            "При неполном покрытии процент относится только к измеренной части.</p>")


def overview(points: list[dict]) -> str:
    """Сравнить режимы по фактически проверенным уровням, исключив интерполяцию."""
    points = [p for p in points if "reasoning" not in p]
    if not points:
        return ""
    mtp = [p for p in points if "mtp" in p]
    comparison = ""
    if mtp:
        warning = '<p class="demo">ИМИТАЦИЯ · условные данные</p>' if mtp[0]["demo"] else ""
        comparison = STYLE + '<section class="sgr">' + warning + mtp_comparison(mtp) + "</section>"
        points = [p for p in points if "mtp" not in p]
        if not points:
            return comparison
    body = []
    observed = {p["label"]: p for p in points}
    for profile in ("N", "D", "G", "Chat", "X"):
        modes = {}
        for p in points:
            if "-" not in p["label"]:
                continue
            mode, suffix = p["label"].split("-", 1)
            if profile == "N" and p["concurrency"]:
                level = p["concurrency"]
            elif suffix.startswith(profile + "-"):
                try:
                    level = float(suffix.split("-")[1])
                except ValueError:
                    continue
            else:
                continue
            modes.setdefault(mode, {}).setdefault(level, p)
        if not modes:
            continue
        if not body:
            body.append("<p>На графиках — первый замер каждого уровня. Повторы приведены в таблице.</p>")
        levels = sorted({level for values in modes.values() for level in values})
        axis = {"N": "N", "D": "документов/с", "G": "заданий/с", "Chat": "сессий/с", "X": "× фона"}[profile]
        body.append(f"<h3>{profile} · {axis}</h3>")
        for metric, title in (("tps", "Общая выдача, ток/с"), ("latency", "Наибольший p95 старта среди классов, с")):
            data = {}
            for mode, values in modes.items():
                for x, p in values.items():
                    lead = [g["ttft"] for g in p["groups"].values() if g["ttft"] is not None]
                    value = p["output_tps"] if metric == "tps" else max(lead, default=None)
                    if value is not None:
                        data[mode, x] = value
            xmax = max(levels) or 1
            ymax = max(data.values(), default=0) or 1
            chart = [f'<div class="pane"><b>{title}</b><svg viewBox="0 0 510 210" font-size="12" fill="#223f49">',
                     f'<path d="M48 30H485 M48 103H485 M48 176H485" fill="none" stroke="#c3d7da"/>'
                     f'<text x="1" y="34">{show_num(ymax)}</text><text x="25" y="177">0</text>']
            for i, x in enumerate(levels):
                chart.append(f'<text x="{48+430*x/xmax}" y="{191+12*(i%2)}" text-anchor="middle">{x:g}</text>')
            for i, mode in enumerate(modes):
                color = COLORS[i % len(COLORS)]
                chart.append(f'<text x="{50+i*74}" y="14" fill="{color}">● {escape(mode)}</text>')
                coords = []
                for x in levels:
                    if (mode, x) not in data:
                        coords.append(None)
                        continue
                    v = data[mode, x]
                    a, b = 48 + 430 * x / xmax, 176 - 146 * v / ymax
                    if coords and coords[-1]:
                        chart.append(f'<path d="M{coords[-1]}L{a} {b}" stroke="{color}" fill="none"/>')
                    coords.append(f"{a} {b}")
                    chart.append(f'<circle cx="{a}" cy="{b}" r="{5.4-.7*i}" fill="{color}"><title>{mode} · {x:g} · {v:g}</title></circle>')
            body.append("".join(chart) + "</svg></div>")
        body[-2:] = ['<div class="pair">' + "".join(body[-2:]) + "</div>"]
    for test in ("X", "Lite"):
        labels = [m + "-" + test + n for m in "CP" for n in "01"]
        if not all(name in observed for name in labels):
            continue
        four = [observed[name] for name in labels]
        gaps = [p["peak_gap"] for p in four]
        body.append("<h3>Влияние пачки на паузы чата</h3>")
        body.append("<p>" + " · ".join(f"{name} {show_num(gap)} с" for name, gap in zip(labels, gaps)) + "</p>")
        comparable = all(p["count"] == p["expected"] and not p["errors"] and p["lag"] is not None and
                         p["lag"] <= .1 and "Chat" in p["overlap"] and
                         (test == "Lite" or {"text", "code"}.intersection(p["overlap"])) for p in four)
        comparable = comparable and four[0]["ok"] and four[2]["ok"]
        if comparable and None not in gaps and all(four[i]["trace_id"] == four[i+2]["trace_id"] for i in range(2)):
            dc, dp = gaps[1] - gaps[0], gaps[3] - gaps[2]
            body.append(f"<p>Прирост p95 C {dc:+.3f} с, P {dp:+.3f} с. Разность P−C {dp-dc:+.3f} с. "
                        "Отрицательная разность согласуется с меньшей помехой. Сверить сроки остальных классов.</p>")
        else:
            body.append("<p>Не хватает сопоставимых интервалов реальной выдачи.</p>")
        body.append("<p>Без проверки свежести очередей восстановление остаётся неподтверждённым. "
                    "До проверки возвратов и корректности состояния рекомендовать P нельзя.</p>")
    if not body:
        return comparison
    return (comparison + STYLE + '<section class="sgr"><h2>Сравнение размещений</h2>'
            + ("<strong>ИМИТАЦИЯ</strong>" if points[0]["demo"] else "")
            + (profile_comparison(points) if any(p.get("route") == "all" for p in points) else "")
            + "".join(body) + "</section>")

def verdict(points: list[dict]) -> str:
    """Сопоставить два замера с учётом полноты данных и состава нагрузки."""
    if len(points) != 2:
        return ""
    a, b = points
    if "mtp" in a and "mtp" in b:
        return mtp_comparison(points)
    paired = a["trace_id"] == b["trace_id"]
    text = ""
    problems = [f'{p["label"]} · {check_delivery(p)}' for p in points if p.get("route") == "all" and check_delivery(p)]
    if problems:
        text = "Сравнение требует проверки. " + ". ".join(problems) + "."
    elif any(p["errors"] or p["count"] != p["expected"] or p["lag"] is None or p["lag"] > .1 for p in points):
        text = "Неполное сравнение из-за ошибок, пропусков или отклонения от расписания."
    elif a["concurrency"] and b["concurrency"] > a["concurrency"]:
        if not b["saturation"]["held"]:
            text = "Заданная параллельность N не удержана."
        else:
            change = b["output_tps"] - a["output_tps"]
            text = f"Изменение пропускной способности {change:+.2f} ток/с."
            if not b["ok"]:
                text += " На новом уровне уже нарушены сроки."
    elif any(g["judged"] and g["verified"] < .95 * g["tasks"] and g["verified"] < g["timely"]
             for p in points for g in p["groups"].values()):
        text = "Доля верных ответов по договорам в срок ниже 95%."
    elif not paired:
        if a["ok"] and not b["ok"] and b["rising"]:
            text = "Сроки нарушены, очередь растёт."
        elif not b["ok"]:
            text = "Есть нарушения. Одного окна недостаточно для определения причины."
        elif not b["rising"] and b["ok"] and a["ok"]:
            text = "На обоих уровнях пороги выдержаны. Предел нагрузки не установлен."
        else:
            text = "Устойчивость нагрузки отдельно не проверялась."
    else:
        changes = []
        for name in sorted(a["groups"].keys() & b["groups"].keys()):
            before, after = a["groups"][name], b["groups"][name]
            changes.append(f'{name} в срок {before["timely"]} → {after["timely"]} из {before["tasks"]}')
        text = ". ".join(changes) + ". "
        text += "Сравнение одной пары. Механизм изменения и воспроизводимость по ней не доказаны."
    if any(group["judged"] and group["verified"] < group["timely"] for p in points for group in p["groups"].values()):
        text += " Часть своевременных ответов расходится с эталоном."
    details = class_changes(a, b) if a.get("route") == "all" else ""
    return '<p style="border-left:3px solid #00665c;padding:8px 12px;background:#eef7f6">' + escape(text) + "</p>" + details


def class_changes(a: dict, b: dict) -> str:
    """Сравнить каждый класс с тем же классом, включая соседние ступени одной схемы."""
    rows = []
    for name in sorted(a["groups"].keys() & b["groups"].keys()):
        x, y = a["groups"][name], b["groups"][name]
        key = "verified" if name == "D" else "timely"
        shares = [g[key] / g["tasks"] for g in (x, y)]
        change = 100 * (shares[1] - shares[0])
        values = [name, *(f'{g[key]}/{g["tasks"]}' for g in (x, y)), f"{change:+.1f} п.п."]
        for field in ("ttft", "e2e", "median_tokens"):
            values.append(f"{show_num(x.get(field))} → {show_num(y.get(field))}")
        values.append(f'{x.get("sensitive", "—")} → {y.get("sensitive", "—")}' if name in {"text", "code"} else "—")
        rows.append("<tr>" + "".join(f"<td>{escape(v)}</td>" for v in values) + "</tr>")
    return ("<table><tr><th>Класс</th><th>" + escape(a["label"]) + "</th><th>" + escape(b["label"]) +
            "</th><th>Доля в срок</th><th>Старт p95, с</th><th>Конец p95, с</th>"
            "<th>Медиана выхода, ток.</th><th>Влияет закрытие</th></tr>" + "".join(rows) +
            "</table><p>Для D учитываем только верные ответы в срок. Последняя колонка показывает число заданий G, "
            "которые перестали бы проходить 50 мс/токен при учёте времени до закрытия.</p>")

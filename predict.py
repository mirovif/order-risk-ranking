"""Оценка риска срыва заказа по снимку на момент принятия решения."""

import argparse
import csv
import json
import math
import os
import sys
import tempfile
from functools import lru_cache
from pathlib import Path

FIELDS = [
    "order_id",
    "chain",
    "region",
    "order_hour",
    "basket_items",
    "promised_duration_min",
    "current_status",
    "minutes_in_status",
    "minutes_since_last_event",
    "courier_assigned",
    "assignments_count",
    "ready_for_pickup",
    "courier_wait_min",
    "support_contacts_count",
    "current_delay_min",
]
OPTIONAL = {"basket_items", "minutes_since_last_event", "courier_wait_min"}
SCALE = {
    "assembling": 14,
    "courier_assigned": 10,
    "created": 3,
    "in_delivery": 26,
    "searching_courier": 4.7,
}
MODEL = Path(__file__).with_name("model.json")


def check_fields(keys):
    for name in FIELDS:
        if name not in keys:
            raise ValueError(f"Нет обязательной колонки {name}")


def parse(row, line):
    check_fields(row)
    data = {}
    for field in FIELDS:
        raw = row[field]
        s = "" if raw is None else str(raw).strip()
        missing = s.lower() in ("", "nan", "<na>", "null", "none")
        if missing and field in OPTIONAL:
            data[field] = None
            continue
        if missing:
            raise ValueError(f"Пустое поле {field}, строка {line}")
        if field in ("order_id", "chain", "region", "current_status"):
            data[field] = s
            continue
        try:
            val = float(s)
            if not math.isfinite(val):
                raise ValueError
        except ValueError:
            raise ValueError(
                f"В поле {field} ожидается число, строка {line}, "
                f"индекс {line - 2}, заказ {row['order_id']}, получено {s}"
            ) from None
        if val < 0:
            raise ValueError(
                f"Отрицательное значение {field} у заказа {row['order_id']}, строка {line}"
            )
        data[field] = val
    if data["current_status"] not in SCALE:
        raise ValueError(
            f"Неизвестный статус current_status {data['current_status']}, строка {line}"
        )
    return data


def features(x):
    s = x["current_status"]
    m = x["minutes_in_status"]
    missing = x["minutes_since_last_event"] is None
    e = 0.57 * m if missing else x["minutes_since_last_event"]
    d = x["current_delay_min"]
    a = max(0, min(4, x["assignments_count"] - 1))
    w = x["courier_wait_min"] or 0
    h = x["order_hour"]
    p = x["promised_duration_min"] / 60
    c = x["support_contacts_count"]
    ready = x["ready_for_pickup"]
    peak = 17 <= h <= 21
    f = {
        "delay": d / 10,
        "pos": d > 0,
        "reassign": a,
        "contacts": c,
        "wait": w / 10,
        "peak": peak,
        "promise": p,
        "idle": e / 10,
    }
    # У каждого этапа своя скорость и свой наклон после точки перегиба.
    for name, scale in SCALE.items():
        duration = m / scale if name == s else 0
        f[name] = duration
        f[name + "_sat"] = max(0, duration - 2.2)
    f.update(
        done=min(d, 5) / 5,
        late=max(0, d - 12) / 10,
        wait_sent=w * (s == "in_delivery") / 5,
        wait_zero=(w == 0) * x["courier_assigned"],
        peak2=17 <= h <= 20,
        after_peak=h >= 21,
        stale=min(14, e) / 10,
        new=s == "created",
        multi=a >= 1,
        pos_time=(d > 0) * m / 20,
        relative=m * (p - 1) / 20,
        delay_time=d * m / 300,
        ready_change=(s == "courier_assigned") * ready * a,
        wait_ready=w * ready / 10,
        peak_ass=(s == "assembling") * peak,
        idle_delay=e * (d > 0) / 10,
        late_wait=d * w / 100,
        late_mult=a * d / 10,
        late_sup=c * d / 10,
        promised_trip=p * (s == "in_delivery"),
        idle_ratio=e / max(1, m) * (p - 1),
        missing=missing,
        missing_time=m * missing / 10,
        # При опоздании обещанный срок плюс задержка дают прошедшее время.
        # До опоздания это лишь верхняя граница длительности прошлых этапов.
        prior_pressure=max(0, d - m + x["promised_duration_min"] - 40)
        / 20
        * (s == "in_delivery"),
    )
    return f


def reason(x):
    """Сравниваем только наблюдаемые сигналы, пороги задаются в минутах."""
    s = x["current_status"]
    m, d = x["minutes_in_status"], x["current_delay_min"]
    a, c = x["assignments_count"], x["support_contacts_count"]
    w = x["courier_wait_min"] or 0
    signals = {}
    if d > 0:
        signals["already_delayed"] = 0.60 + 0.125 * d
    if a >= 2 and x["courier_assigned"]:
        signals["courier_reassigned"] = 1.15 * (a - 1)
    if c > 0:
        signals["support_contacted"] = 1.1 * c
    if s == "courier_assigned" and w >= 12:
        signals["courier_waiting"] = 0.098 * w
    if s == "searching_courier" and not x["courier_assigned"] and m >= 12:
        signals["courier_not_assigned"] = 0.16 * (m - 5)
    if s == "assembling" and m >= 28:
        signals["slow_assembly"] = 0.072 * (m - 15)
    threshold = {"created": 8, "courier_assigned": 20, "in_delivery": 45}.get(s)
    if threshold is not None and m >= threshold:
        signals["long_in_status"] = (m - threshold / 2) / SCALE[s]
    return max(signals, key=signals.get, default="")


@lru_cache(maxsize=1)
def load_model():
    return json.loads(MODEL.read_text(encoding="utf-8"))


def predict(x):
    model = load_model()
    f = features(x)
    z = model["intercept"] + math.fsum(b * f[k] for k, b in model["weights"].items())
    risk = 1 / (1 + math.exp(-max(-35, min(z, 35))))
    return {"risk_score": round(risk, 9), "main_reason": reason(x)}


def predict_one(order):
    return predict(parse(order, 2))


def process(source, target):
    if source.resolve() == target.resolve():
        raise ValueError("Входной и выходной файлы должны различаться")
    seen = set()
    tmp = None
    try:
        with source.open(encoding="utf-8-sig", newline="") as src:
            rows = csv.DictReader(src, strict=True)
            if not rows.fieldnames:
                raise ValueError("Пустой файл, заказов нет")
            check_fields(rows.fieldnames)
            if len(set(rows.fieldnames)) != len(rows.fieldnames):
                raise ValueError("Повторяются имена колонок")
            with tempfile.NamedTemporaryFile(
                "w", dir=target.parent, delete=False, encoding="utf-8", newline=""
            ) as out:
                tmp = Path(out.name)
                writer = csv.DictWriter(
                    out, fieldnames=["order_id", "risk_score", "main_reason"]
                )
                writer.writeheader()
                for row in rows:
                    if None in row:
                        raise ValueError(f"Лишнее поле, строка {rows.line_num}")
                    x = parse(row, rows.line_num)
                    oid = x["order_id"]
                    if oid in seen:
                        raise ValueError(
                            f"Повторяется order_id {oid}, строка {rows.line_num}"
                        )
                    seen.add(oid)
                    writer.writerow({"order_id": oid, **predict(x)})
                if not seen:
                    raise ValueError("Нет заказов, в файле только заголовок")
        os.replace(tmp, target)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        process(args.input, args.output)
    except (OSError, ValueError, csv.Error, ArithmeticError, KeyError) as error:
        print(f"Ошибка ввода или расчёта. {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

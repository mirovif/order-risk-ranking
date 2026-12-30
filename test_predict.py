"""Проверки на искусственных заказах без доступа к исходной выборке."""

import csv
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import predict

ORDER = {
    "order_id": "DEMO-1",
    "chain": "shop",
    "region": "north",
    "order_hour": 18,
    "basket_items": 5,
    "promised_duration_min": 60,
    "current_status": "searching_courier",
    "minutes_in_status": 22,
    "minutes_since_last_event": 12,
    "courier_assigned": 0,
    "assignments_count": 0,
    "ready_for_pickup": 1,
    "courier_wait_min": None,
    "support_contacts_count": 0,
    "current_delay_min": 0,
}


class Tests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.src = Path(folder.name) / "input.csv"
        self.dst = Path(folder.name) / "out.csv"

    def cli(self, rows):
        with self.src.open("w", encoding="utf-8-sig", newline="") as fp:
            if rows:
                writer = csv.DictWriter(fp, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
        return subprocess.run(
            [
                sys.executable,
                "-X",
                "utf8",
                str(Path(predict.__file__).resolve()),
                "--input",
                str(self.src),
                "--output",
                str(self.dst),
            ],
            check=False,
            capture_output=True,
            encoding="utf-8",
            cwd=self.src.parent,
            timeout=10,
        )

    def rejected(self, rows, *words):
        run = self.cli(rows)
        self.assertEqual(run.returncode, 1)
        self.assertNotIn("Traceback", run.stderr)
        self.assertFalse(self.dst.exists())
        for word in words:
            self.assertIn(word, run.stderr)

    def test_empty(self):
        self.rejected([], "заказов нет")

    def test_missing(self):
        bad = ORDER.copy()
        del bad["minutes_in_status"]
        self.rejected([bad], "minutes_in_status")
        with self.assertRaisesRegex(ValueError, "minutes_in_status"):
            predict.predict_one(bad)

    def test_duplicate(self):
        self.rejected([ORDER, ORDER], "order_id", "DEMO-1")

    def test_status(self):
        self.rejected([dict(ORDER, current_status="unknown")], "unknown")

    def test_text(self):
        self.rejected(
            [ORDER, dict(ORDER, order_id="DEMO-2", basket_items="abc")],
            "basket_items",
            "строка 3",
        )

    def test_negative(self):
        for name in (
            "minutes_in_status",
            "minutes_since_last_event",
            "courier_wait_min",
            "current_delay_min",
            "promised_duration_min",
        ):
            with self.subTest(field=name):
                self.rejected([{**ORDER, name: -1}], name, "DEMO-1")

    def test_missing_values(self):
        blank = {**ORDER, **dict.fromkeys(predict.OPTIONAL, None)}
        nan = {**ORDER, **dict.fromkeys(predict.OPTIONAL, float("nan"))}
        self.assertEqual(predict.predict_one(blank), predict.predict_one(nan))

    def test_consistency(self):
        rows = [ORDER, dict(ORDER, order_id="DEMO-2", current_delay_min=25)]
        self.assertEqual(self.cli(rows).returncode, 0)
        data = self.dst.read_bytes()
        self.assertEqual(self.cli(rows).returncode, 0)
        self.assertEqual(data, self.dst.read_bytes())
        with self.dst.open(encoding="utf-8", newline="") as fp:
            results = list(csv.DictReader(fp))
        for order, result in zip(rows, results, strict=True):
            self.assertEqual(order["order_id"], result.pop("order_id"))
            result["risk_score"] = float(result["risk_score"])
            self.assertTrue(0 <= result["risk_score"] <= 1)
            self.assertEqual(result, predict.predict_one(order))
        self.assertEqual(results[0]["main_reason"], "courier_not_assigned")
        self.assertEqual(results[1]["main_reason"], "already_delayed")

    def test_no_target_leakage(self):
        self.assertEqual(
            predict.predict_one(dict(ORDER, is_problem_order=0)),
            predict.predict_one(dict(ORDER, is_problem_order=1)),
        )


if __name__ == "__main__":
    unittest.main()

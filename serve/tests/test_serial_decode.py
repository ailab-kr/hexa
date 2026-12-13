import hashlib
import unittest

from tools.compare_serial_decode import SEGMENTS, canonical, compare
from tools.evaluate_exact import add_decode_times, evaluate, fixtures, request_options


def run(ms, wall):
    reports = []
    for offset, count, code_only in SEGMENTS:
        cases = [c for c in fixtures(offset, count) if not code_only or c[1] == "code"]
        options = request_options("qwen4-code", "low", 1024, True)
        answers = iter(c[4] for c in cases)
        report = evaluate(cases, lambda _: (next(answers), None))
        report.update(code_form="slice", options=options, offset=offset, count=count, wall_seconds=wall,
                      suite=hashlib.sha256(canonical([cases, options]).encode()).hexdigest())
        reports.append(add_decode_times(report, [dict(predicted_n=20, predicted_ms=ms)] * len(cases)))
    return reports


class SerialDecodeTests(unittest.TestCase):
    def test_both_orders_must_pass(self):
        runs = [run(110, 10), run(100, 11), run(100, 12), run(110, 13)]
        self.assertTrue(compare(runs)["passed"])
        runs[2] = run(101, 12)
        self.assertFalse(compare(runs)["passed"])
        runs[2] = runs[1]
        with self.assertRaises(ValueError):
            compare(runs)

    def test_rejects_changed_answers_clocks_or_suite(self):
        runs = [run(120, 10), run(100, 11), run(100, 12), run(120, 13)]
        for field, value in (("actual", "wrong!"), ("predicted_n", True), ("predicted_ms", 0)):
            runs[1] = run(100, 11)
            runs[1][2]["rows"][0][field] = value
            with self.assertRaises(ValueError):
                compare(runs)
        runs[1] = run(100, 11)[::-1]
        with self.assertRaises(ValueError):
            compare(runs)

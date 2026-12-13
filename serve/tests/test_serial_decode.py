import hashlib
import unittest

from tools.compare_serial_decode import SEGMENTS, canonical, compare, compare_controls
from tools.evaluate_exact import add_decode_times, evaluate, fixtures, request_options


def run(ms, wall, start=0, misses=()):
    reports = []
    for offset, count, code_only in SEGMENTS:
        offset += start
        cases = [c for c in fixtures(offset, count) if not code_only or c[1] == "code"]
        options = request_options("qwen4-code", "low", 1024, True)
        answers = iter("wrong" if c[:3] in misses else c[4] for c in cases)
        report = evaluate(cases, lambda _: (next(answers), None))
        report.update(code_form="slice", options=options, offset=offset, count=count, wall_seconds=wall,
                      suite=hashlib.sha256(canonical([cases, options]).encode()).hexdigest())
        reports.append(add_decode_times(report, [dict(predicted_n=20, predicted_ms=ms)] * len(cases)))
    return reports


class SerialDecodeTests(unittest.TestCase):
    def test_client_times_are_separate_from_engine_time(self):
        runs = [run(40, wall) for wall in range(10, 14)]
        for report in runs[0]:
            for row in report["rows"]:
                row["request_seconds"] = 0.1
        for row in runs[0][-1]["rows"][:8]:
            row["request_seconds"] = 0.2
        result = compare(runs)["abba"]
        self.assertEqual(result[0]["request_p95_ms"], 100)
        self.assertEqual(result[0]["request_max_ms"], 200)
        self.assertEqual(result[0]["tokens_per_second"], 500)
        self.assertNotIn("request_p95_ms", result[1])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            compare(runs[:3] + [run(40, 10)])
        part = runs[0][0]
        runs[0][0] = run(40, 10)[0]
        with self.assertRaisesRegex(ValueError, "incomplete"):
            compare(runs)
        runs[0][0] = part
        first = runs[0][0]["rows"][0]
        for bad in [0.039, True, None, 11]:
            first["request_seconds"] = bad
            with self.assertRaises(ValueError):
                compare(runs)
        del first["request_seconds"]
        with self.assertRaisesRegex(ValueError, "request timing"):
            compare(runs)

    def test_control_rebuilds_known_misses_and_rejects_swapped_errors(self):
        miss = [(12054, "code", "ja")]
        runs = [run(40, wall, 12000, miss) for wall in range(10, 14)]
        result = compare_controls(runs, 12000)
        self.assertTrue(result["passed"])
        self.assertEqual(result["exact"], [167] * 4)
        for i in (1, 2):
            runs[i] = run(40, 10 + i, 12000, [(12054, "code", "ko")])
        result = compare_controls(runs, 12000)
        self.assertFalse(result["passed"])
        self.assertEqual((result["fixes"], result["regressions"]), (1, 1))
        runs[1] = run(40, 11, 12000)
        self.assertEqual(compare_controls(runs, 12000)["unstable"], 1)
        runs[2] = run(40, 12, 12000)
        self.assertTrue(compare_controls(runs, 12000)["passed"])

    def test_control_rejects_shifted_range_duplicates_and_false_grade(self):
        runs = [run(40, wall, 12000) for wall in range(10, 14)]
        for offset in (0, True, 12001):
            with self.assertRaises(ValueError):
                compare_controls(runs, offset)
        for bad in (runs[:3], runs[:3] + runs[:1]):
            with self.assertRaises(ValueError):
                compare_controls(bad, 12000)
        runs[0][1] = run(40, 10, 12170)[1]
        with self.assertRaisesRegex(ValueError, "12012"):
            compare_controls(runs, 12000)
        runs[0] = run(40, 10, 12000)
        runs[0][0]["rows"][0]["actual"] = "wrong"
        with self.assertRaises(ValueError):
            compare_controls(runs, 12000)

    def test_control_length_gate(self):
        runs = [run(40, wall, 12000) for wall in range(10, 14)]
        report = runs[2][1]
        report["rows"][0]["predicted_n"] += 1
        add_decode_times(report, report["rows"])
        self.assertTrue(compare_controls(runs, 12000)["passed"])
        result = compare_controls(runs, 12000, require_same_lengths=True)
        self.assertEqual(result["length_mismatches"], 1)
        self.assertFalse(result["passed"])

    def test_wall_time_must_fall_in_both_pairs_when_requested(self):
        runs = [run(46, 11), run(39, 12), run(39, 10), run(46, 14)]
        for target in (None, 500):
            self.assertTrue(compare(runs, target)["passed"])
            result = compare(runs, target, require_faster_wall=True)
            self.assertEqual(result["faster_wall"], [False, True])
            self.assertFalse(result["passed"])
        runs[0] = run(46, 13)
        self.assertTrue(compare(runs, 500, require_faster_wall=True)["passed"])
        self.assertFalse(compare(runs, 520, require_faster_wall=True)["passed"])
        runs[3] = run(46, 10)
        self.assertFalse(compare(runs, 500, require_faster_wall=True)["passed"])

    def test_length_gate_catches_equal_totals_and_restart_drift(self):
        runs = [run(46, 13), run(39, 12), run(39, 10), run(46, 14)]
        for target in (None, 500):
            result = compare(runs, target, require_same_lengths=True, require_faster_wall=True)
            self.assertTrue(result["passed"])
            self.assertEqual(result["length_mismatches"], 0)
        # Keep both pairwise comparisons identical. Only the second restart changes two lengths.
        for arm in runs[2:]:
            rows = arm[2]["rows"]
            rows[0]["predicted_n"] += 1
            rows[-1]["predicted_n"] -= 1
        for target in (None, 500):
            self.assertTrue(compare(runs, target)["passed"])
            result = compare(runs, target, require_same_lengths=True, require_faster_wall=True)
            self.assertEqual(result["length_mismatches"], 2)
            self.assertFalse(result["passed"])

    def test_length_gate_blocks_a_rate_gain_from_extra_tokens(self):
        runs = [run(46, 13), run(46, 12), run(46, 10), run(46, 14)]
        for arm in runs[1:3]:
            for report in arm:
                add_decode_times(report, [dict(predicted_n=24, predicted_ms=46)] * len(report["rows"]))
        self.assertTrue(compare(runs, 500)["passed"])
        result = compare(runs, 500, require_same_lengths=True)
        self.assertEqual(result["length_mismatches"], 168)
        self.assertFalse(result["passed"])

    def test_both_orders_must_pass(self):
        runs = [run(110, 10), run(100, 11), run(100, 12), run(110, 13)]
        self.assertTrue(compare(runs)["passed"])
        runs[2] = run(101, 12)
        self.assertFalse(compare(runs)["passed"])
        runs[2] = runs[1]
        with self.assertRaises(ValueError):
            compare(runs)

    def test_absolute_target_requires_both_rates_and_wins(self):
        runs = [run(43, 10), run(40, 11), run(40, 12), run(43, 13)]
        self.assertFalse(compare(runs)["passed"])
        self.assertTrue(compare(runs, 480)["passed"])
        self.assertFalse(compare(runs, 500)["passed"])
        runs[2] = run(42, 12)
        self.assertFalse(compare(runs, 480)["passed"])
        runs[2] = run(40, 12)
        runs[3] = run(39, 13)
        self.assertFalse(compare(runs, 480)["passed"])
        for bad in (True, 0, -1, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                compare(runs, bad)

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

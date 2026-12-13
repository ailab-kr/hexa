"""Cross-check generated reference answers using independent computations."""
import ast
import json
import re
import tempfile
import unittest
from pathlib import Path
from threading import Event
from unittest.mock import patch

from tools.evaluate_exact import PROMPTS, evaluate, fixtures, main, measure, measure_decode, problems, request_options


class ExactTests(unittest.TestCase):
    def test_effort_changes_only_reasoning(self):
        off = request_options("qwen4", "none", 1024, True)
        low = request_options("qwen4", "low", 1024, True)
        default = request_options("qwen4", "default", 1024, True)
        self.assertEqual(off, dict(default, reasoning={"effort": "none"}))
        self.assertEqual(low, dict(default, reasoning={"effort": "low"}))
        self.assertNotIn("reasoning", default)
        self.assertEqual(default["max_output_tokens"], 1024)
        self.assertNotIn("instructions", request_options("qwen4", "none", 32, False))

    def test_timed_workers_preserve_order_and_errors(self):
        cases = list(fixtures(0, 1))[:4]
        released = Event()
        responses = {c[3]: (c[4], None) for c in cases}
        responses[cases[1][3]] = (None, "transport")
        responses[cases[2][3]] = ("wrong", None)

        def ask(prompt):
            if prompt == cases[0][3]:
                self.assertTrue(released.wait(5))
            elif prompt == cases[1][3]:
                released.set()
            return responses[prompt]

        report = measure(cases, ask, 2)
        self.assertEqual(report["workers"], 2)
        self.assertEqual(report["total"], {"exact": 2, "wrong": 1, "error": 1})
        self.assertEqual(report["exact_per_second"], 2 / report["wall_seconds"])
        latencies = [row.pop("request_seconds") for row in report["rows"]]
        self.assertEqual(report["p95_seconds"], max(latencies))
        expected = evaluate(cases, responses.__getitem__)
        for key, value in expected.items():
            self.assertEqual(report[key], value)

    def test_legacy_serial_and_invalid_counts(self):
        cases = list(fixtures(0, 1))
        answers = {c[3]: (c[4], None) for c in cases}
        legacy = measure(cases, answers.__getitem__)
        self.assertGreater(legacy.pop("wall_seconds"), 0)
        self.assertEqual(legacy, evaluate(cases, answers.__getitem__))
        for workers in (0, -1):
            with self.assertRaises(ValueError):
                measure(cases, answers.__getitem__, workers)

    def test_worker_count_is_part_of_suite_identity(self):
        cases = list(fixtures(0, 1))
        expected = {c[3]: c[4] for c in cases}

        def respond(port, body):
            return expected[body["input"]], None

        suites = set()
        with tempfile.TemporaryDirectory() as directory, patch("tools.evaluate_exact.probe", respond):
            for workers in (None, 1, 4):
                path = Path(directory) / f"{workers}.json"
                argv = ["exact", "--model", "qwen4-code", "--port", "8080", "--count", "1", "--report", str(path)]
                if workers is not None:
                    argv.extend(["--workers", str(workers)])
                with patch("sys.argv", argv), patch("builtins.print"):
                    self.assertEqual(main(), 0)
                r = json.loads(path.read_text(encoding="utf8"))
                self.assertEqual(r.get("workers"), workers)
                self.assertEqual(r["total"]["exact"], len(cases))
                suites.add(r["suite"])
        self.assertEqual(len(suites), 3)

    def test_serial_decode_uses_token_weighted_engine_clock(self):
        cases = list(fixtures(0, 1))[:2]
        expected = {c[3]: c[4] for c in cases}

        def run(last):
            clocks = iter([dict(predicted_n=10, predicted_ms=100, prompt_ms=600), last])

            def respond(port, body, *, timings):
                timings.update(next(clocks))
                return expected[body["input"]], None

            with patch("tools.evaluate_exact.probe", respond), patch(
                    "tools.evaluate_exact.time.perf_counter", side_effect=[0, 1, 2, 3, 5, 6]):
                return measure_decode(cases, 8080, {})

        report = run(dict(predicted_n=60, predicted_ms=250))
        self.assertEqual(report["decode"]["tokens_per_second"], 200)
        self.assertEqual(report["rows"][1]["predicted_n"], 60)
        self.assertEqual([row["request_seconds"] for row in report["rows"]], [1, 2])
        self.assertEqual(report["wall_seconds"], 6)
        for bad in ({}, dict(predicted_n=True, predicted_ms=1), dict(predicted_n=50, predicted_ms=0),
                    dict(predicted_n=50, predicted_ms=float("nan"))):
            report = run(bad)
            self.assertEqual(report["decode"]["missing"], 1)
            self.assertIsNone(report["decode"]["tokens_per_second"])
            self.assertEqual(report["total"]["exact"], 2)

    def test_references(self):
        for i in range(256):
            math, field, code = problems(i)
            a, b, c = map(int, re.findall(r"\d+", math[1]))
            self.assertEqual(math[2], str(a * c + b * c))
            table = dict(line.split("=") for line in field[1].splitlines())
            self.assertEqual(len(set(table.values())), 3)
            key = ("K001", "K010", "K100")[i % 3]
            self.assertEqual(table[key], field[2])
            nums = ast.literal_eval(code[1].splitlines()[0].split(" = ")[1])
            self.assertEqual(code[1].splitlines()[1], "print(sum(xs[1::2]))")
            self.assertEqual(code[2], str(sum(nums[1::2])))
            other = list(problems(i, "indices"))[-1]
            self.assertEqual(other[1], f"xs = {nums}\nprint(xs[1] + xs[3])")
            self.assertEqual(other[2], code[2])

    def test_language_pairs(self):
        for i in range(6):
            cases = list(fixtures(i, 1))
            self.assertEqual(len(cases), 12)
            for j, (_, data, expected) in enumerate(problems(i)):
                group = cases[4 * j:4 * j + 4]
                self.assertEqual({r[2] for r in group}, set(PROMPTS))
                self.assertEqual({r[4] for r in group}, {expected})
                for _, family, _, prompt, _ in group:
                    self.assertTrue(prompt.endswith("\n" + data))
                    if family == "field":
                        key = next(line.split("=")[0] for line in data.splitlines() if line.endswith(expected))
                        self.assertIn(key, prompt.splitlines()[0])

    def test_mutations(self):
        cases = list(fixtures(0, 3))
        for transform in (lambda x: x + ".", lambda x: "**" + x + "**", lambda x: x + "0",
                          lambda x: x + "\u200b", lambda x: "Answer: " + x):
            replies = iter((transform(case[-1]), None) for case in cases)
            result = evaluate(cases, lambda _: next(replies))
            self.assertEqual(result["total"], {"exact": 0, "wrong": 36, "error": 0})
            self.assertEqual(result["paired_exact"], 0)
        replies = [(case[-1], None) for case in cases]
        replies[1] = (None, "incomplete")
        replies[5] = ("wrong", None)
        result = evaluate(cases, lambda _: replies.pop(0))
        self.assertEqual(result["total"], {"exact": 34, "wrong": 1, "error": 1})
        self.assertEqual((result["paired_exact"], result["paired_total"]), (7, 9))

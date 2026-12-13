"""Synthetic stream and fixture checks without a running model."""
import json
import unittest
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch
from io import BytesIO

from tools.evaluate_load import case, read_stream, run, summarize


def event(kind, **fields):
    return b"data: " + json.dumps(dict(type=kind, **fields)).encode()


class LoadTests(unittest.TestCase):
    def test_fixture_pair(self):
        for i, position in enumerate((0, 2, 4)):
            prompt, value = case(i, 5)
            explicit, other = case(i, 5, True)
            example, target = case(i, 5, example=True)
            self.assertEqual(value, target)
            self.assertIn(prompt.rsplit("\n", 1)[0], example)
            self.assertEqual(value, other)
            self.assertEqual(prompt.splitlines()[position], f"R{position:04d}={value}")
            self.assertIn(prompt.rsplit("\n", 1)[0], explicit)
            self.assertEqual(prompt.count(value), 1)

    def test_stream(self):
        lines = [b"event: response.output_text.delta", event("response.output_text.delta", delta="a"),
                 event("response.output_text.delta", delta="b"),
                 event("response.completed", response=dict(status="completed", usage=dict(input_tokens=99)))]
        answer, first, tokens = read_stream(lines, perf_counter())
        self.assertEqual((answer, tokens), ("ab", 99))
        self.assertGreaterEqual(first, 0)
        for broken in (lines[:-1], lines[-1:], [*lines[:-1], event("response.incomplete")],
                       [*lines[:-1], b"data: [DONE]"], [b"data: {"]):
            with self.assertRaises(ValueError):
                read_stream(broken, perf_counter())

    def test_strict_scoring_and_truncation(self):
        args = SimpleNamespace(model="fixture", port=8080, explicit=True, example=False, rows=400)
        _, value = case(3, 5)
        end = event("response.completed", response=dict(status="completed", usage=dict(input_tokens=100)))
        for text, terminal, expected in ((value, end, "ok"), ("R0000=" + value, end, "wrong"),
                                         (value, event("response.incomplete"), "response.incomplete"),
                                         (value, b"data: [DONE]", "missing completion")):
            stream = BytesIO(event("response.output_text.delta", delta=text) + b"\n" + terminal)
            with patch("tools.evaluate_load.urlopen", return_value=stream):
                result = run(args, 3)
            self.assertEqual(result["status"], expected)
            if expected == "wrong":
                self.assertTrue(result["contains_expected"])

    def test_failed_requests_stay_in_denominator(self):
        report = summarize([dict(status="ok", first_s=1, elapsed_s=2), dict(status="error", elapsed_s=30)])
        self.assertEqual((report["passed"], report["total"]), (1, 2))
        self.assertEqual(report["elapsed_s"]["p95"], 30)
        self.assertEqual(report["first_s"]["p95"], 1)

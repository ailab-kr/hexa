"""Exercise the speed gate with complete reports and damaged evidence."""
import hashlib
import json
import unittest

from tools.compare_exact_speed import compare
from tools.evaluate_exact import evaluate, fixtures, request_options


def report(seconds, effort="low", miss=False):
    cases = [c for c in fixtures(0, 12) if c[1] == "code"]
    answers = {c[3]: c[4] for c in cases}
    if miss:
        answers[cases[0][3]] = "wrong"
    options = request_options("qwen4-code", effort, 1024, True)
    scored = evaluate(cases, lambda p: (answers[p], None))
    scored.update(wall_seconds=seconds, code_form="slice", offset=0, count=12, options=options,
                  suite=hashlib.sha256(json.dumps([cases, options], sort_keys=True).encode()).hexdigest())
    return scored


def runs():
    return [[report(15), report(10, "none", True), report(11)],
            [report(16), report(9, "none", True), report(8)]]


class SpeedGate(unittest.TestCase):
    def test_every_round_must_pass(self):
        self.assertTrue(compare(runs())["passed"])
        for candidate in (report(11.01), report(7, miss=True)):
            pairs = runs()
            pairs[0][2] = candidate
            self.assertFalse(compare(pairs)["passed"])
        pairs = runs()
        pairs[0][0] = report(10.9)
        self.assertFalse(compare(pairs)["passed"])

    def test_invalid_evidence(self):
        for key, value in (("suite", "changed"), ("count", 11), ("workers", 4), ("rows", []),
                           ("wall_seconds", float("nan")), ("wall_seconds", -1)):
            pairs = runs()
            pairs[0][1][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                compare(pairs)
        for key, value in (("error", "transport"), ("expected", "x"), ("actual", "x"), ("index", 9)):
            pairs = runs()
            pairs[0][2]["rows"][0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                compare(pairs)

    def test_independent_reports(self):
        pairs = runs()
        for invalid in (pairs[:1], pairs[::-1] + pairs, [pairs[0], [pairs[1][1], pairs[1][0], pairs[1][2]]]):
            with self.assertRaises(ValueError):
                compare(invalid)

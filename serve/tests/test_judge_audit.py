"""Judge quality tests with no GPU or model dependency."""
import json
import unittest
from collections import Counter

from serve.tests.test_semantic import CONTROLS, FACTS, evaluate
from tools.judge_audit import CASES, audit, metrics


class AuditTests(unittest.TestCase):
    def test_balance_and_separation(self):
        self.assertEqual(set(CASES), set(FACTS))
        texts = {text for _, text, _ in CONTROLS}
        for cases in CASES.values():
            self.assertEqual(Counter(label for _, label, _ in cases), dict.fromkeys(("00", "01", "10", "11"), 2))
            self.assertEqual(len(set(kind for kind, _, _ in cases)), len(cases))
            for _, _, text in cases:
                self.assertNotIn(text, texts)
                texts.add(text)

    def test_abstention_is_never_a_correct_rejection(self):
        rows = [dict(expected=a, observed=b) for a, b in
                [("11", "01"), ("01", "11"), ("00", "invalid"), ("11", "unstable"), ("10", "01")]]
        self.assertEqual(metrics(rows), dict(total=5, exact=0, positives=2, negatives=3,
                                             true_accept=0, true_reject=1, false_accept=1, false_reject=1,
                                             invalid=1, unstable=1))

    def test_perfect_controls_cannot_hide_one_false_accept(self):
        oracle = {text: (key, label) for key, text, label in CONTROLS}
        oracle.update({text: (key, label) for key, cases in CASES.items() for _, label, text in cases})
        result = audit(lambda key, text: oracle[text][1])
        self.assertTrue(result["passed"])
        self.assertEqual(result["total"]["exact"], 32)
        oracle[CASES["ko"][2][2]] = ("ko", "11")

        def ask(data):
            fields = json.loads(data)
            self.assertEqual(set(fields), {"criterion", "answer"})
            key, label = oracle[fields["answer"]]
            return label[FACTS[key].index(fields["criterion"])]

        result = evaluate({}, ask)
        self.assertEqual(result["controls"], [label for _, _, label in CONTROLS])
        self.assertEqual(result["audit"]["total"]["false_accept"], 1)
        self.assertEqual(result["grades"], {})
        self.assertEqual(result["status"], "uncalibrated")

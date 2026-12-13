"""Judge quality tests with no GPU or model dependency."""
import json
import unittest
from collections import Counter

from serve.tests.test_semantic import CONTROLS, FACTS, evaluate
from tools.judge_audit import CASES, audit, metrics
from tools.evaluate_judge import assess
from tools.judge_validation import VALIDATION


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

        self.assertEqual(set(VALIDATION), set(FACTS))
        for cases in VALIDATION.values():
            self.assertCountEqual([label for _, label, _ in cases], ["00", "01", "10", "11"])
            for _, _, text in cases:
                self.assertNotIn(text, texts)
                texts.add(text)

    def test_abstention_is_never_a_correct_rejection(self):
        rows = [dict(expected=a, observed=b) for a, b in
                [("11", "01"), ("01", "11"), ("00", "invalid"), ("11", "unstable"), ("10", "01")]]
        self.assertEqual(metrics(rows), dict(total=5, exact=0, positives=2, negatives=3,
                                             true_accept=0, true_reject=1, false_accept=1, false_reject=1,
                                             invalid=1, unstable=1))

    def test_batch_isolation(self):
        oracle = {text: (key, label) for key, text, label in CONTROLS}
        oracle.update({text: (key, label) for panel in (CASES, VALIDATION)
                       for key, cases in panel.items() for _, label, text in cases})
        batches = []

        def generate(prompts):
            batches.append(len(prompts))
            replies = []
            for prompt in prompts:
                fields = json.loads(prompt)
                key, label = oracle[fields["answer"]]
                replies.append(label[FACTS[key].index(fields["criterion"])])
            return replies

        # Identical text in both phases must still get a fresh prediction.
        answers = {key: cases[0][2] for key, cases in CASES.items()}
        parallel = assess(answers, generate, 17)
        self.assertEqual(batches, [17] * 8 + [8] + [17] * 3 + [13, 16])
        self.assertEqual(parallel, assess(answers, generate, 1))
        self.assertEqual(parallel["status"], "pass")
        answers["ko"] = CASES["ko"][2][2]
        self.assertEqual(assess(answers, generate, 8)["status"], "missing_facts")
        answers["ko"] = "unrecognized"
        oracle[answers["ko"]] = ("ko", "xx")
        self.assertEqual(assess(answers, generate, 8)["status"], "inconclusive")
        self.assertEqual(assess({}, lambda prompts: ["1"] * len(prompts), 8)["grades"], {})
        with self.assertRaises(ValueError):
            assess(answers, lambda prompts: [], 8)

    def test_perfect_controls_cannot_hide_one_false_accept(self):
        oracle = {text: (key, label) for key, text, label in CONTROLS}
        oracle.update({text: (key, label) for panel in (CASES, VALIDATION)
                       for key, cases in panel.items() for _, label, text in cases})
        result = audit(lambda key, text: oracle[text][1])
        self.assertTrue(result["passed"])
        self.assertEqual(result["total"]["exact"], 32)
        validation_text = VALIDATION["ko"][0][2]
        key, correct = oracle[validation_text]
        oracle[validation_text] = (key, "11")

        def ask(data):
            fields = json.loads(data)
            self.assertEqual(set(fields), {"criterion", "answer"})
            key, label = oracle[fields["answer"]]
            return label[FACTS[key].index(fields["criterion"])]

        held_out = evaluate({}, ask)
        self.assertTrue(held_out["audit"]["passed"])
        self.assertEqual(held_out["validation"]["total"]["false_accept"], 1)
        self.assertEqual(held_out["status"], "uncalibrated")
        self.assertEqual(held_out["grades"], {})
        oracle[validation_text] = (key, correct)
        oracle[CASES["ko"][2][2]] = ("ko", "11")
        result = evaluate({}, ask)
        self.assertEqual(result["controls"], [label for _, _, label in CONTROLS])
        self.assertEqual(result["audit"]["total"]["false_accept"], 1)
        self.assertEqual(result["grades"], {})
        self.assertEqual(result["status"], "uncalibrated")

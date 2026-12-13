import copy
import unittest

from tools.compare_bench_tokens import compare


class BenchTokens(unittest.TestCase):
    def setUp(self):
        self.a = {"seed": str(2**64 - 1), "repetitions": 2, "results": [
            {"test": "tg conv", "repetition": i, "tokens": 2, "token_ids": [0, i], "finish": "stop"}
            for i in (1, 2)]}
        self.b = copy.deepcopy(self.a)

    def test_same_sequence_despite_different_speed(self):
        self.b["results"][0]["tok_s"] = 1000
        self.assertEqual(compare(self.a, self.b), dict(passed=True, rows=2, reference_tokens=4, differences=[]))

    def test_equal_length_changes_do_not_cancel(self):
        self.b["results"][0]["token_ids"] = [0, 2]
        self.b["results"][1]["token_ids"] = [0, 1]
        result = compare(self.a, self.b)
        self.assertFalse(result["passed"])
        self.assertEqual([d["first_token_index"] for d in result["differences"]], [1, 1])

    def test_prefix_and_finish(self):
        self.b["results"][0].update(token_ids=[0], tokens=1)
        self.b["results"][1]["finish"] = "length"
        changes = compare(self.a, self.b)["differences"]
        self.assertEqual([d["first_token_index"] for d in changes], [1, None])
        self.assertTrue(changes[1]["finish_changed"])

    def test_reject_incomplete_or_incomparable_inputs(self):
        for rows in ([], self.a["results"][:1], self.a["results"][::-1], [self.a["results"][0]] * 2):
            with self.assertRaises(ValueError):
                compare(self.a, dict(self.b, results=rows))
        for seed in ("42", None, 0, "0", str(2**64)):
            with self.assertRaises(ValueError):
                compare(self.a, dict(self.b, seed=seed))
        for ids in ([0], [1, True], [1, -1], [1, 2**31], [0, 1.0], "01"):
            self.b["results"][0]["token_ids"] = ids
            with self.assertRaises(ValueError):
                compare(self.a, self.b)

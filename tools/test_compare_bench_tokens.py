import copy
import json
import unittest
from unittest.mock import Mock

from tools.compare_bench_tokens import check_struct, compare, grade_struct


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

    def test_work_is_optional_and_ignores_timing(self):
        for row in self.a["results"]:
            row.update(hits=3, lookups=4, windows=1, drafted=2, accepted=1, draft_windows={
                "windows_without_drafts": 0,
                "suffix": dict(windows=0, drafted=0, accepted=0),
                "non_suffix": dict(windows=1, drafted=2, accepted=1)})
        b = copy.deepcopy(self.a)
        b["results"][0]["decode_ms"] = 123
        self.assertTrue(compare(self.a, b, check_work=True)["passed"])
        b["results"][0]["hits"] -= 1
        split = b["results"][1]["draft_windows"]
        split["suffix"], split["non_suffix"] = split["non_suffix"], split["suffix"]
        self.assertTrue(compare(self.a, b)["passed"])
        result = compare(self.a, b, check_work=True)
        self.assertFalse(result["passed"])
        first, second = result["differences"]
        self.assertIsNone(first["first_token_index"])
        self.assertEqual(first["work_changes"], {"hits": [3, 2]})
        self.assertEqual(second["work_changes"]["suffix.accepted"], [0, 1])

    def test_cpu_check_requires_complete_work_and_compares_grouping(self):
        empty = dict(windows=0, drafted=0, accepted=0)
        for row in self.a["results"]:
            row.update(hits=0, lookups=3, windows=2, drafted=0, accepted=0,
                       draft_windows=dict(windows_without_drafts=2, suffix=empty, non_suffix=empty),
                       cpu_experts=dict(jobs=2, routed_entries=3, logical_blob_bytes=100))
        b = copy.deepcopy(self.a)
        self.assertTrue(compare(self.a, b, check_cpu=True)["passed"])
        row = b["results"][1]
        row["cpu_experts"].update(jobs=3, logical_blob_bytes=150)
        self.assertTrue(compare(self.a, b, check_work=True)["passed"])
        diff, = compare(self.a, b, check_cpu=True)["differences"]
        self.assertEqual(diff["work_changes"], {"cpu_experts.jobs": [2, 3], "cpu_experts.logical_blob_bytes": [100, 150]})
        for cpu in (None, {}, dict(jobs=4, routed_entries=3, logical_blob_bytes=100),
                    dict(jobs=True, routed_entries=3, logical_blob_bytes=100)):
            row["cpu_experts"] = cpu
            with self.subTest(cpu=cpu), self.assertRaises(ValueError):
                compare(b, b, check_cpu=True)

    def test_work_requires_valid_counts_even_when_equal(self):
        row = self.a["results"][0]
        self.a["results"] = [row]
        self.a["repetitions"] = 1
        row.update(hits=0, lookups=1, windows=2, drafted=0, accepted=0)
        with self.assertRaises(ValueError):
            compare(self.a, self.a, check_work=True)
        empty = dict(windows=0, drafted=0, accepted=0)
        row.update(draft_windows=dict(windows_without_drafts=2, suffix=empty, non_suffix=empty))
        self.assertTrue(compare(self.a, self.a, check_work=True)["passed"])
        for key, value in (("windows", 1), ("hits", True), ("hits", 2), ("accepted", -1), ("drafted", 1)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                compare(self.a, dict(self.a, results=[dict(row, **{key: value})]), check_work=True)


class StructuredAnswers(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(id=i, name="item_" + str(i), category=["delta", "alpha", "beta", "gamma"][i % 4],
                          value=7 * i, active=not i % 2, tags=["t1", "t2"]) for i in range(1, 201)]
        self.text = json.dumps(self.rows)

    def test_all_ordered_objects_and_exact_types(self):
        self.assertEqual(grade_struct(self.text), dict(passed=True, objects=200, correct=200, first_wrong=None))
        for change in (dict(id=True), dict(active=0), dict(value=7.0), dict(extra=""),
                       dict(name="item_2"), dict(category="delta"), dict(tags=["t2", "t1"])):
            row = {**self.rows[0], **change}
            with self.subTest(change=change):
                self.assertEqual(grade_struct(json.dumps([row, *self.rows[1:]])),
                                 dict(passed=False, objects=200, correct=199, first_wrong=1))
        last = dict(reversed(list(self.rows[-1].items())))
        self.assertEqual(grade_struct(json.dumps([*self.rows[:-1], last]))["first_wrong"], 200)

    def test_reject_wrong_length_ambiguous_or_wrapped_json(self):
        for text in ("{}", self.text[:-1], "prefix " + self.text, self.text + " extra",
                     self.text.replace('"id": 1,', '"id": 1, "id": 1,', 1),
                     json.dumps(self.rows[:-1]), json.dumps(self.rows + self.rows[:1])):
            self.assertFalse(grade_struct(text)["passed"])

    def test_check_every_repetition_including_terminal_token(self):
        tokenizer = Mock()
        tokenizer.token_to_id.return_value = 9
        tokenizer.decode.return_value = self.text
        row = dict(test="tg struct", token_ids=[1, 9], repetition=1, finish="stop")
        report = dict(results=[row, dict(row, repetition=2, finish="length"), dict(row, repetition=3, token_ids=[1])])
        self.assertEqual([g["passed"] for g in check_struct(report, tokenizer)], [True, False, False])
        tokenizer.decode.assert_called_once_with([1], skip_special_tokens=False)
        with self.assertRaises(ValueError):
            check_struct(dict(results=[]), tokenizer)
        tokenizer.id_to_token.return_value = None
        with self.assertRaises(ValueError):
            check_struct(report, tokenizer)

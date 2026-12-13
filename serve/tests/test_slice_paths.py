"""Teacher-forced scores are valid only for the exact prefix and complete target path."""
import unittest

from tools.quality_suite.slice_paths import EOS, compare


class SlicePaths(unittest.TestCase):
    def setUp(self):
        self.row = dict(ids=[42, 43], answer=[17, 19], language="ko", index=6, form="slice")
        self.ref = dict(self.row, scores=[
            dict(target=token, lp=-0.5, top=[token]) for token in (17, 19, EOS)])
        self.lines = ["1 17 -0.5 0 17:-0.5", "2 19 -1.4 0 19:-1.4 18:-0.4", f"3 {EOS} -0.1 0 {EOS}:-0.1"]

    def test_correct_first_digit_does_not_pass(self):
        report = compare([self.row], [self.ref], self.lines)
        self.assertEqual(report["summary"]["slice"], dict(total=1, bf16=1, hexa=0, both_wrong=0, both_correct=0))
        self.assertEqual(report["rows"][0]["positions"][1]["hexa"], 18)

    def test_end_token_required(self):
        self.lines[1] = "2 19 -0.2 0 19:-0.2"
        self.assertTrue(compare([self.row], [self.ref], self.lines)["rows"][0]["hexa"])
        self.lines[2] = f"3 {EOS} -1.2 0 13:-0.5"
        self.assertFalse(compare([self.row], [self.ref], self.lines)["rows"][0]["hexa"])

    def test_reject_mismatched_evidence(self):
        for data in (self.lines[:-1], self.lines * 2, self.lines[::-1],
                     ["1 18 -1 0 18:-1", *self.lines[1:]], ["1 17 nan 0 17:-1", *self.lines[1:]]):
            with self.assertRaises(ValueError):
                compare([self.row], [self.ref], data)
        for reference in ([], [self.ref, self.ref], [dict(self.ref, ids=[41, 43])],
                          [dict(self.ref, scores=self.ref["scores"][:-1])]):
            with self.assertRaises(ValueError):
                compare([self.row], reference, self.lines)

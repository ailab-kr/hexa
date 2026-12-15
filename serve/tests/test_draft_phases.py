import unittest

from tools.draft_phases import draft_phases


class DraftPhaseTests(unittest.TestCase):
    log = """R temp=0 S=8
W 3 2 0 0 1 2
W 3 1 0 0 3 4
W 4 2 0 0 4 5
K 5 1 8
W 2 1 1 0 5 1
W 3 0 0 0 1 2
C 5 5 7 100
"""
    times = dict(draft_n=8, draft_n_accepted=4, predicted_n=9, decode_windows=5)

    def row(self, n=4, **overrides):
        return dict(reasoning_tokens=n, timings={**self.times, **overrides})

    def test_boundary_terminal_and_initial_prompt_rows(self):
        m = draft_phases([self.row()], self.log.splitlines())
        self.assertEqual((m["reasoning"]["windows"], m["reasoning"]["emitted"]), (2, 3))
        self.assertEqual((m["reasoning"]["mean_window_ms"], m["reasoning"]["offered"]), (5, 2))
        self.assertEqual((m["boundary"]["accepted"], m["boundary"]["offered"]), (2, 3))
        self.assertEqual(m["answer"]["lookup_or_grammar_windows"], 1)
        self.assertEqual(m["answer"]["acceptance"], 1)
        self.assertEqual(m["terminal"]["acceptance"], 0)
        self.assertEqual(m["all"]["tokens_per_window"], 1.8)
        self.assertEqual(m["all"]["acceptance"], 0.5)

    def test_exact_boundary_and_no_thinking(self):
        m = draft_phases([self.row(3), self.row(0)], (self.log * 2).splitlines())
        self.assertEqual(m["all"]["windows"], 10)
        self.assertEqual(m["answer"]["emitted"], 13)
        self.assertEqual(m["boundary"]["windows"], 0)
        self.assertIsNone(m["boundary"]["mean_window_ms"])
        self.assertIsNone(m["boundary"]["acceptance"])

    def test_mismatch_or_incomplete_log_rejected(self):
        for row in [self.row(9), self.row(None), self.row(True), self.row(draft_n=7),
                    self.row(predicted_n=8), self.row(draft_n_accepted=3), self.row(decode_windows=6)]:
            with self.assertRaises(ValueError):
                draft_phases([row], self.log.splitlines())
        for log in ("", self.log * 2, self.log + "R\n", "W 1 0 0 0 0 0", "R\n", "R\nW 1",
                    self.log.replace("3 2 0", "3 1 0"), self.log.replace("1 2\n", "nan 2\n"),
                    self.log.replace("4 2 0", "4 4 0"), self.log.replace("3 0 0", "3 0 7")):
            with self.assertRaises(ValueError):
                draft_phases([self.row()], log.splitlines())

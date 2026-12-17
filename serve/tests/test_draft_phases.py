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
        self.assertIsNone(m["answer"]["neural_acceptance"])
        self.assertEqual(m["all"]["neural_acceptance"], 3 / 7)
        self.assertEqual(m["terminal"]["acceptance"], 0)
        self.assertEqual(m["all"]["tokens_per_window"], 1.8)
        self.assertEqual(m["all"]["acceptance"], 0.5)
        self.assertEqual(m["all"]["prefix"]["eligible_windows"], 2)
        self.assertEqual(m["answer"]["prefix"]["accepted_one_or_more"], 1)
        self.assertEqual(m["answer"]["prefix"]["second_not_offered_after_first"], 1)
        self.assertIsNone(m["answer"]["prefix"]["second_acceptance_when_checked"])
        self.assertIsNone(m["boundary"]["prefix"]["two_token_acceptance_fraction"])
        self.assertIsNone(m["terminal"]["prefix"]["single_token_fraction"])
        self.assertIsNone(m["boundary"]["prefix"]["single_token_time_fraction"])

    def test_verification_share_weights_time_across_requests(self):
        log = "R\nW 1 0 0 1 2 3\nW 1 0 0 2 6 2\nR\nW 1 0 0 0 1 0"
        rows = [self.row(0, predicted_n=n, decode_windows=n, draft_n=0, draft_n_accepted=0)
                for n in (2, 1)]
        m = draft_phases(rows, log.splitlines())
        self.assertEqual(m["all"]["mean_pre_verify_ms"], 1)
        self.assertEqual(m["all"]["mean_verify_ms"], 3)
        self.assertEqual(m["all"]["mean_post_verify_ms"], 5 / 3)
        self.assertEqual(m["all"]["verify_time_fraction"], 9 / 17)
        self.assertEqual(m["terminal"]["verify_time_fraction"], 7 / 11)
        self.assertEqual(m["answer"]["mean_verify_ms"], 2)
        self.assertIsNone(m["boundary"]["mean_verify_ms"])
        self.assertIsNone(m["boundary"]["verify_time_fraction"])
        zero = draft_phases(rows[1:], ["R", "W 1 0 0 0 0 0"])["all"]
        self.assertEqual(zero["mean_verify_ms"], 0)
        self.assertIsNone(zero["verify_time_fraction"])

    def test_widths_exclude_prompt_boundary_and_terminal(self):
        m = draft_phases([self.row()], self.log.splitlines())
        self.assertEqual([w["width"] for w in m["all"]["eligible_by_width"]], [2, 3])
        self.assertEqual(m["boundary"]["eligible_by_width"], [])
        self.assertEqual(m["terminal"]["eligible_by_width"], [])
        self.assertEqual(m["reasoning"]["eligible_by_width"][0]["acceptance"], 0.5)
        self.assertEqual(m["answer"]["eligible_by_width"][0]["accepted"], 1)

    def test_widths_pool_counts_and_time_over_requests(self):
        lines = ["R", "W 1 0 0 0 1 1", "W 3 1 0 2 4 1", "W 1 0 0 0 2 0",
                 "W 1 0 0 0 1 1", "R", "W 1 0 0 0 1 1", "W 3 0 0 0 6 2",
                 "W 3 2 0 1 2 0", "W 1 0 0 0 1 1"]
        rows = [self.row(0, predicted_n=5, decode_windows=4, draft_n=2, draft_n_accepted=1),
                self.row(0, predicted_n=6, decode_windows=4, draft_n=4, draft_n_accepted=2)]
        m = draft_phases(rows, lines)
        single, wide = m["answer"]["eligible_by_width"]
        self.assertEqual(single["tokens_per_window"], 1)
        self.assertIsNone(single["acceptance"])
        self.assertIsNone(single["first_acceptance"])
        self.assertEqual(wide, dict(width=3, windows=3, offered=6, accepted=3,
                                    acceptance=0.5, first_acceptance=2 / 3, tokens_per_window=2,
                                    mean_verify_ms=4, mean_window_ms=6))
        self.assertEqual(m["all"]["eligible_by_width"], [single, wide])

    def test_neural_width_cost_uses_pooled_emitted_tokens_including_misses(self):
        lines = ["R", "W 1 0 0 0 99 0", "W 3 0 0 0 2 1", "W 3 2 0 1 6 2",
                 "W 3 2 1 0 99 0", "W 1 0 0 0 0 0", "W 3 0 0 0 99 0"]
        row = self.row(0, predicted_n=10, decode_windows=6, draft_n=8, draft_n_accepted=4)
        stats = draft_phases([row], lines)
        single, wide = stats["answer"]["neural_by_width"]
        self.assertEqual(single["emitted"], 1)
        self.assertEqual(single["window_ms_per_emitted_token"], 0)
        self.assertIsNone(single["acceptance"])
        self.assertEqual((wide["width"], wide["windows"], wide["emitted"]), (3, 2, 4))
        self.assertEqual(wide["verify_ms_per_emitted_token"], 2)
        self.assertEqual(wide["window_ms_per_emitted_token"], 3)
        self.assertEqual(stats["all"]["neural_by_width"], [single, wide])
        self.assertEqual(stats["terminal"]["neural_by_width"], [])

    def test_neural_prefix_includes_skips_and_rejections_but_excludes_lookup(self):
        lines = ["R", "W 1 0 0 1 8 1", "W 1 0 0 0 2 0", "W 3 0 0 1 2 1",
                 "W 4 3 1 0 99 0", "W 4 3 0 1 1 2", "W 3 2 0 0 99 0"]
        row = self.row(0, predicted_n=14, decode_windows=6, draft_n=10, draft_n_accepted=8)
        stats = draft_phases([row], lines)
        self.assertEqual(stats["answer"]["neural_prefix"], dict(
            windows=3, window_ms=10, accepted=3, accepted_one_or_more=1, accepted_two_or_more=1,
            second_checked=1, second_not_offered_after_first=0, second_rejected_after_first=0,
            second_acceptance_when_checked=1, two_token_fraction=1 / 3,
            two_token_windows_per_second=100, accepted_tokens_per_second=300))
        self.assertEqual(stats["answer"]["prefix"]["accepted_two_or_more"], 2)
        self.assertIsNone(stats["terminal"]["neural_prefix"]["two_token_fraction"])

    def test_neural_second_only_counts_after_a_hit_and_an_offer(self):
        lines = ["R", "W 1 0 0 0 0 0", "W 2 1 0 0 0 0", "W 3 0 0 0 0 0",
                 "W 3 1 0 0 0 0", "W 4 1 1 0 0 0", "W 3 2 0 0 0 0", "W 1 0 0 0 0 0"]
        row = self.row(0, predicted_n=12, decode_windows=7, draft_n=10, draft_n_accepted=5)
        stats = draft_phases([row], lines)
        neural = stats["answer"]["neural_prefix"]
        self.assertEqual(neural["second_checked"], 2)
        self.assertEqual(neural["second_not_offered_after_first"], 1)
        self.assertEqual(neural["second_rejected_after_first"], 1)
        self.assertEqual(neural["second_acceptance_when_checked"], 0.5)
        self.assertEqual(stats["answer"]["prefix"]["second_acceptance_when_checked"], 1 / 3)
        self.assertIsNone(stats["terminal"]["neural_prefix"]["second_acceptance_when_checked"])

    def test_neural_second_missing_is_not_a_miss(self):
        lines = ["R", "W 1 0 0 0 1 0", "W 2 1 0 0 1 0", "W 1 0 0 0 1 0"]
        row = self.row(0, predicted_n=4, decode_windows=3, draft_n=1, draft_n_accepted=1)
        neural = draft_phases([row], lines)["all"]["neural_prefix"]
        self.assertEqual(neural["second_checked"], 0)
        self.assertEqual(neural["second_not_offered_after_first"], 1)
        self.assertEqual(neural["second_rejected_after_first"], 0)
        self.assertIsNone(neural["second_acceptance_when_checked"])

    def test_neural_prefix_pools_time_and_handles_zero_duration(self):
        row = self.row(0, predicted_n=5, decode_windows=3, draft_n=2, draft_n_accepted=2)
        lines = ["R", "W 1 0 0 0 1 0", "W 3 2 0 0 0 0", "W 1 0 0 0 1 0"]
        rates = draft_phases([row], lines)["all"]["neural_prefix"]
        self.assertIsNone(rates["two_token_windows_per_second"])
        self.assertIsNone(rates["accepted_tokens_per_second"])
        other = lines.copy()
        other[2] = "W 3 2 0 0 8 0"
        pooled = draft_phases([row, row], lines + other)["all"]["neural_prefix"]
        self.assertEqual(pooled["two_token_windows_per_second"], 250)
        self.assertEqual(pooled["accepted_tokens_per_second"], 500)

    def test_single_token_causes_and_time_share(self):
        log = """R
W 1 0 0 0 0 8
W 1 0 0 1 0 1
W 2 0 0 0 3 0
W 4 3 0 3 5 7
W 1 0 0 0 0 2
"""
        row = self.row(0, draft_n=4, draft_n_accepted=3, predicted_n=8, decode_window_tokens=8)
        p = draft_phases([row], log.splitlines())["answer"]["prefix"]
        self.assertEqual(p, dict(eligible_windows=3, no_offer_windows=1, first_rejected_windows=1,
                                 second_not_offered_after_first=0, second_rejected_after_first=0,
                                 second_acceptance_when_checked=1, two_token_acceptance_fraction=1 / 3,
                                 accepted_one_or_more=1, accepted_two_or_more=1, accepted_three_or_more=1,
                                 single_token_fraction=2 / 3, single_token_time_fraction=0.25))
        zero = log.replace("1 0 1", "0 0 0").replace("0 3 0", "0 0 0").replace("3 5 7", "0 0 0")
        self.assertIsNone(draft_phases([row], zero.splitlines())["all"]["prefix"]["single_token_time_fraction"])

    def test_second_proposal_requires_an_accepted_first(self):
        # A wider window that fails at the first token never reaches its second proposal.
        log = """R
W 1 0 0 0 0 1
W 4 0 0 0 0 1
W 2 1 0 0 0 1
W 3 1 0 0 0 1
W 3 2 0 0 0 1
W 3 2 0 0 0 1
"""
        row = self.row(0, predicted_n=12, draft_n=10, draft_n_accepted=6, decode_windows=6)
        p = draft_phases([row], log.splitlines())["answer"]["prefix"]
        self.assertEqual(p["eligible_windows"], 4)
        self.assertEqual(p["first_rejected_windows"], 1)
        self.assertEqual(p["second_not_offered_after_first"], 1)
        self.assertEqual(p["second_rejected_after_first"], 1)
        self.assertEqual(p["accepted_two_or_more"], 1)
        self.assertEqual(p["second_acceptance_when_checked"], 0.5)
        self.assertEqual(p["two_token_acceptance_fraction"], 0.25)

    def test_exact_boundary_and_no_thinking(self):
        m = draft_phases([self.row(3), self.row(0)], (self.log * 2).splitlines())
        self.assertEqual(m["all"]["windows"], 10)
        self.assertEqual(m["answer"]["emitted"], 13)
        self.assertEqual(m["boundary"]["windows"], 0)
        self.assertIsNone(m["boundary"]["mean_window_ms"])
        self.assertIsNone(m["boundary"]["acceptance"])

    def test_mismatch_or_incomplete_log_rejected(self):
        for row in [self.row(9), self.row(None), self.row(True), self.row(draft_n=7), self.row(decode_window_tokens=8),
                    self.row(predicted_n=8), self.row(draft_n_accepted=3), self.row(decode_windows=6)]:
            with self.assertRaises(ValueError):
                draft_phases([row], self.log.splitlines())
        for log in ("", self.log * 2, self.log + "R\n", "W 1 0 0 0 0 0", "R\n", "R\nW 1",
                    self.log.replace("3 2 0", "3 1 0"), self.log.replace("1 2\n", "nan 2\n"),
                    self.log.replace("4 2 0", "4 4 0"), self.log.replace("3 0 0", "3 0 7")):
            with self.assertRaises(ValueError):
                draft_phases([self.row()], log.splitlines())

    def test_two_pass_decode_and_server_close(self):
        log = ["R", "W 2 1 0 0 1 0", "W 2 1 0 0 2 0",
               "R", "W 3 2 0 0 3 0", "W 2 1 0 0 4 0", "W 1 0 0 0 4 0"]
        row = self.row(14, predicted_n=18, decode_pass_tokens=[3, 4], decode_window_tokens=7,
                       draft_n=2, draft_n_accepted=2)
        split = self.row(1, predicted_n=7, decode_pass_tokens=[3, 4], decode_window_tokens=7,
                         draft_n=2, draft_n_accepted=2)
        m = draft_phases([row, split], log * 2)
        self.assertEqual(m["all"]["emitted"], 14)
        self.assertEqual(m["all"]["verify_ms_per_emitted_token"], 2)
        self.assertEqual(m["terminal"]["windows"], 4)
        self.assertEqual(m["answer"]["prefix"]["eligible_windows"], 2)
        self.assertEqual(m["all"]["offered"], 4)
        self.assertIsNone(m["boundary"]["verify_ms_per_emitted_token"])
        for counts in (None, [True, 6], [3.0, 4], [0, 7], [3, 3], [3], [3, 4, 5], [4, 3], [3, 5]):
            with self.subTest(counts=counts), self.assertRaises(ValueError):
                draft_phases([dict(split, timings=dict(split["timings"], decode_pass_tokens=counts))], log)
        for bad in (log[:3], log + ["R"], log[:4] + ["W 3 1 0 0 3 0"] + log[5:]):
            with self.assertRaises(ValueError):
                draft_phases([row], bad)
        with self.assertRaises(ValueError):
            draft_phases([dict(row, reasoning_tokens=13)], log)

    def test_unoffered_first_is_separate_from_acceptance(self):
        w = "W 1 0 0 0 1 0"
        row = self.row(0, predicted_n=6, decode_windows=6, draft_n=0, draft_n_accepted=0)
        log = ["R", w, "F 1 1 0.25", w, "F 1 0 0.21", w, "F 1 1 1", w, w, "F 1 0 0", w]
        m = draft_phases([row], log)
        expected = dict(observed=3, matched=2, coverage=0.75, match_rate=2 / 3,
                        by_confidence=[dict(decile=2, observed=2, matched=1),
                                       dict(decile=9, observed=1, matched=1)])
        self.assertEqual(m["answer"]["unoffered_first"], expected)
        self.assertEqual(m["all"]["unoffered_first"], expected)
        self.assertIsNone(m["all"]["neural_acceptance"])
        self.assertEqual(m["all"]["tokens_per_window"], 1)
        baseline = draft_phases([row], ["R"] + [w] * 6)
        self.assertIsNone(baseline["all"]["unoffered_first"]["match_rate"])
        self.assertEqual(baseline["all"]["unoffered_first"]["coverage"], 0)

    def test_reject_bad_unoffered_records(self):
        row = self.row(0, predicted_n=1, decode_windows=1, draft_n=0, draft_n_accepted=0)
        probe, w = "F 1 1 0.2", "W 1 0 0 0 1 0"
        for tail in ([probe], [probe, probe, w], [probe, "K", w], [probe, "R", w],
                     [probe, "W 1 0 1 0 1 0"], [probe, "W 2 1 0 0 1 0"],
                     ["F 1 0 nan", w], ["F 1 1 -0.1", w], ["F 1 0 1.1", w],
                     ["F 1 1", w], ["F 1 2 0", w], ["F 2 1 0", w]):
            with self.subTest(tail=tail), self.assertRaises(ValueError):
                draft_phases([row], ["R"] + tail)

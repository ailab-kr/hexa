"""Metrics must include every engine pass of a single reply."""
from serve.tests.test_responses import Server
from serve.tests.test_thinking_budget import CachingThinkingEngine


class DraftEngine(CachingThinkingEngine):
    missing = False

    def generate(self, *args, **kwargs):
        try:
            yield from super().generate(*args, **kwargs)
        finally:
            first = len(self.prompts) == 1
            if not (first and self.missing):
                self.last.update(drafts_accepted=1 if first else 7, drafts_offered=6 if first else 8)
            self.last.update(hits=3 if first else 9, lookups=10, offloaded=2 if first else 3, file_reads=1)


class PassStats(Server):
    def request(self, missing=False, budget=20):
        engine = DraftEngine(self.tok)
        engine.missing = missing
        self.svc.engine = engine
        code, result = self.post(dict(model="basalt", messages=[dict(role="user", content="2+2?")],
                                      max_tokens=600, reasoning_budget_tokens=budget), "/v1/chat/completions")
        self.assertEqual(code, 200, result)
        self.assertEqual(len(engine.prompts), 2 if budget else 1)
        return result["timings"], self.svc.history[-1], self.svc.accounting.prom.snapshot()

    def test_counts_include_the_first_pass(self):
        t, h, p = self.request()
        self.assertEqual((t["draft_n"], t["draft_n_accepted"]), (14, 8))
        for stats in (h, p):
            self.assertEqual((stats["drafts_offered"], stats["drafts_accepted"]), (14, 8))
        self.assertEqual((h["hit_rate"], h["pcie_share"], h["ssd_share"]), (0.6, 0.2, 0.08))
        self.assertEqual(self.svc.engine.last["drafts_offered"], 8)

    def test_no_partial_rates_when_a_pass_has_no_draft_counters(self):
        t, h, p = self.request(missing=True)
        self.assertNotIn("draft_n", t)
        self.assertNotIn("draft_n_accepted", t)
        self.assertIsNone(h["drafts_offered"])
        self.assertEqual(p["drafts_offered"], 0)
        self.assertEqual(h["hit_rate"], 0.6)

    def test_single_pass_stays_unchanged(self):
        t, h, p = self.request(budget=0)
        self.assertEqual((t["draft_n"], t["draft_n_accepted"]), (6, 1))
        self.assertEqual(h["hit_rate"], 0.3)
        self.assertEqual(p["drafts_accepted"], 1)

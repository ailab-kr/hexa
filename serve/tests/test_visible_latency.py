import json
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from tools.measure_visible_latency import main, read_stream, serial_metrics


def event(kind, **fields):
    return b"data: " + json.dumps(dict(type="response." + kind, **fields)).encode()


class VisibleLatencyTests(unittest.TestCase):
    @patch("tools.measure_visible_latency.perf_counter", side_effect=[1.25, 1.5])
    def test_only_visible_text_starts_clock(self, clock):
        lines = [b": ping", event("created"), event("reasoning_text.delta", delta="private"),
                 event("output_text.delta", delta=" "), event("output_text.delta", delta="1"),
                 event("output_text.delta", delta="2"), event("completed", response={"status": "completed"})]
        self.assertEqual(read_stream(lines, 1), ("12", 250, 500))
        self.assertEqual(clock.call_count, 2)

    @patch("tools.measure_visible_latency.perf_counter", side_effect=[1.1, 1.2, 1.5])
    def test_visible_counts_use_original_answer_once(self, clock):
        phases = {}
        raw = " 가 "
        calls = []

        def encode(text, add_special_tokens):
            calls.append((text, add_special_tokens))
            return SimpleNamespace(ids=[1, 2, 3])

        lines = [event("reasoning_text.delta", delta="private"),
                 event("output_text.delta", delta=raw[:2]), event("output_text.delta", delta=raw[2:]),
                 event("completed", response={"status": "completed",
                                              "usage": {"output_tokens_details": {"reasoning_tokens": 7}}})]
        answer, _, elapsed = read_stream(lines, 1, phases, SimpleNamespace(encode=encode))
        self.assertEqual((answer, elapsed, calls), ("가", 500, [(raw, False)]))
        self.assertEqual((phases["visible_tokens"], phases["reasoning_tokens"]), (3, 7))
        self.assertNotIn("private", str(phases))

    def test_two_pass_metrics_exclude_inserted_tokens(self):
        phases = {}
        t = dict(predicted_n=18, predicted_ms=100, decode_window_tokens=7,
                 decode_pass_tokens=[3, 4], decode_windows=5)
        lines = [event("output_text.delta", delta="ok"),
                 event("completed", response={"status": "completed", "timings": t,
                                              "usage": {"output_tokens_details": {"reasoning_tokens": 14}}})]
        read_stream(lines, 0, phases)
        other = dict(reasoning_tokens=0, timings=dict(predicted_n=3, predicted_ms=100,
                                                     decode_windows=2, decode_window_tokens=3))
        m = serial_metrics([phases, other])
        self.assertEqual(m["tokens_per_window"], 10 / 7)
        self.assertEqual(m["decoded_tps"], 50)
        self.assertEqual(m["generated_tps"], 105)
        phases["reasoning_tokens"] = 13
        self.assertNotIn("tokens_per_window", serial_metrics([phases, other]))
        self.assertNotIn("decoded_tps", serial_metrics([phases, other]))

    def test_serial_rates_require_all_samples_and_use_totals(self):
        a = dict(visible_tokens=10, done_ms=250, reasoning_tokens=5,
                 timings=dict(predicted_n=20, predicted_ms=100, draft_n=10, draft_n_accepted=8))
        b = dict(visible_tokens=20, done_ms=750, reasoning_tokens=10,
                 timings=dict(predicted_n=30, predicted_ms=400, draft_n=30, draft_n_accepted=12))
        self.assertEqual(serial_metrics([a, b]), dict(visible_tps=30, generated_tps=100,
                                                      draft_acceptance=0.5, reasoning_fraction=0.3))
        self.assertEqual(serial_metrics([a, {}]), {})
        bad = dict(b, visible_tokens=True, reasoning_tokens=31,
                   timings=dict(b["timings"], predicted_ms=0, draft_n_accepted=31))
        self.assertEqual(serial_metrics([a, bad]), {})
        self.assertNotIn("draft_acceptance", serial_metrics([dict(timings=dict(draft_n=0, draft_n_accepted=0))]))

    def test_window_efficiency_requires_matching_integer_counters_per_request(self):
        a = dict(timings=dict(predicted_n=8, decode_window_tokens=8, decode_windows=4))
        b = dict(timings=dict(predicted_n=1, decode_window_tokens=1, decode_windows=1))
        self.assertEqual(serial_metrics([a, b]), dict(tokens_per_window=9 / 5))
        for change in (dict(decode_windows=True), dict(decode_window_tokens=True),
                       dict(decode_windows=2), dict(decode_windows=0), dict(decode_window_tokens=2)):
            self.assertNotIn("tokens_per_window", serial_metrics([a, dict(timings={**b["timings"], **change})]))
        self.assertNotIn("tokens_per_window", serial_metrics([a, dict(timings=dict(predicted_n=3))]))

    def test_rejects_missing_text_or_failed_stream(self):
        delta = event("output_text.delta", delta="ok")
        for lines in ([delta], [event("completed", response={"status": "completed"})],
                      [delta, event("failed")], [delta, event("incomplete")],
                      [delta, event("completed", response={"status": "incomplete"})]):
            with self.subTest(lines=lines), self.assertRaises(ValueError):
                read_stream(lines, 0)

    @patch("tools.measure_visible_latency.perf_counter", side_effect=[1.125, 1.25, 1.5])
    def test_first_reasoning_delta_is_separate_from_visible_answer(self, clock):
        phases = {}
        lines = [event("created"), event("reasoning_text.delta", delta=""),
                 event("reasoning_text.delta", delta="private"), event("output_text.delta", delta=" "),
                 event("output_text.delta", delta="ok"),
                 event("completed", response={"status": "completed", "timings": {"prompt_ms": 83, "other": "private"}})]
        self.assertEqual(read_stream(lines, 1, phases), ("ok", 250, 500))
        self.assertEqual(phases, {"delta_ms": 125, "kind": "response.reasoning_text.delta", "timings": {"prompt_ms": 83}})

    @patch("tools.measure_visible_latency.perf_counter", side_effect=[1.125, 1.5])
    def test_first_delta_can_be_visible_without_server_timings(self, clock):
        phases = {}
        lines = [event("output_text.delta", delta="ok"), event("completed", response={"status": "completed"})]
        self.assertEqual(read_stream(lines, 1, phases), ("ok", 125, 500))
        self.assertEqual(phases, {"delta_ms": 125, "kind": "response.output_text.delta", "timings": {}})

    @patch("tools.measure_visible_latency.perf_counter", side_effect=[1.125, 1.25, 1.5])
    def test_blank_delta_is_not_a_visible_answer(self, clock):
        phases = {}
        lines = [event("output_text.delta", delta=" "), event("output_text.delta", delta="ok"),
                 event("completed", response={"status": "completed"})]
        self.assertEqual(read_stream(lines, 1, phases), ("ok", 250, 500))
        self.assertEqual(phases["delta_ms"], 125)

    @patch("tools.measure_visible_latency.urlopen")
    @patch("builtins.print")
    def test_expanded_report_still_fails_on_wrong_answers(self, output, request):
        lines = [event("output_text.delta", delta="wrong"), event("completed", response={"status": "completed"})]
        request.side_effect = lambda *a, **kw: nullcontext(lines)
        with tempfile.TemporaryDirectory() as tmp:
            report = Path(tmp) / "result.json"
            with patch("sys.argv", ["measure", "--port", "8080", "--count", "16", "--phases", "--report", str(report)]):
                self.assertEqual(main(), 1)
            data = json.loads(report.read_text())
        self.assertEqual((data["exact"], data["count"], len(data["rows"])), (0, 192, 192))
        self.assertEqual(request.call_count, 192)
        self.assertEqual(data["rows"][-1]["index"], 3215)
        self.assertTrue(all(r["delta_ms"] == r["first_ms"] <= r["done_ms"] for r in data["rows"]))

    @patch("tools.measure_visible_latency.fixtures", return_value=[(1, "math", "ko", "q", "ok")])
    @patch("tools.measure_visible_latency.urlopen")
    @patch("builtins.print")
    def test_draft_log_read_only_this_run(self, output, request, fixtures):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "draft.log"
            report = Path(tmp) / "result.json"
            log.write_text("unrelated old data\n")
            timings = dict(predicted_n=3, draft_n=1, draft_n_accepted=0, decode_windows=3, decode_window_tokens=3)
            completed = dict(status="completed", timings=timings, usage={"output_tokens_details": {"reasoning_tokens": 1}})
            lines = [event("output_text.delta", delta="ok"), event("completed", response=completed)]

            def append_windows(*args, **kwargs):
                with log.open("a") as f:
                    f.write("R temp=0 S=8\nW 1 0 0 0 1 2\nW 2 0 0 0 3 4\nW 1 0 0 0 0 1\n")
                return nullcontext(lines)

            request.side_effect = append_windows
            argv = ["measure", "--port", "8080", "--draft-log", str(log), "--report", str(report)]
            with patch("sys.argv", argv):
                self.assertEqual(main(), 0)
                data = json.loads(report.read_text())
                self.assertEqual(data["draft_phases"]["answer"]["offered"], 1)
                self.assertEqual(data["draft_phases"]["all"]["emitted"], 3)
                self.assertEqual(data["serial"]["tokens_per_window"], 1)
                report.unlink()
                timings["decode_window_tokens"] = 2
                lines[-1] = event("completed", response=completed)
                with self.assertRaises(SystemExit):
                    main()
                self.assertFalse(report.exists())
                request.side_effect = lambda *args, **kwargs: nullcontext(lines)
                with self.assertRaises(SystemExit):
                    main()
                self.assertFalse(report.exists())
            with patch("sys.argv", argv[:-1] + [str(log)]), self.assertRaises(SystemExit):
                main()
            self.assertEqual(request.call_count, 3)

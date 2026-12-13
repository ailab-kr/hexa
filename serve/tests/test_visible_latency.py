import json
import unittest
from unittest.mock import patch

from tools.measure_visible_latency import read_stream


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

    def test_rejects_missing_text_or_failed_stream(self):
        delta = event("output_text.delta", delta="ok")
        for lines in ([delta], [event("completed", response={"status": "completed"})],
                      [delta, event("failed")], [delta, event("incomplete")],
                      [delta, event("completed", response={"status": "incomplete"})]):
            with self.subTest(lines=lines), self.assertRaises(ValueError):
                read_stream(lines, 0)

"""Verify the regression runner against a deterministic local Responses stub."""
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import tempfile
from threading import Thread
import unittest
from unittest.mock import patch

from serve.tests import test_multilingual as languages
from serve.tests import test_replay as replay
from tools import evaluate_replay


class Regression(unittest.TestCase):
    def test_service_thresholds(self):
        check = evaluate_replay.service_checks
        self.assertFalse(any(check({}).values()))
        self.assertTrue(all(check(dict(concurrent_ratio=.95, p95_ratio=1.10)).values()))
        self.assertFalse(check(dict(concurrent_ratio=148.66 / 189.92))["concurrent_throughput"])
        self.assertFalse(check(dict(concurrent_ratio=1.2, p95_ratio=1.11))["concurrent_latency"])

    def test_bundle(self):
        expected = {prompt: text or key for key, prompt, text in replay.CASES + replay.CHECKS
                    + languages.CASES + languages.EXTRA + languages.TRANSFER}

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                text = "1" if body["model"] == "biased" else expected[body["input"]]
                data = {"status": "completed", "timings": {"predicted_n": 10, "predicted_ms": 50},
                        "output": [{"type": "message", "content": [{"type": "output_text", "text": text}]}]}
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps(data).encode())

        with tempfile.TemporaryDirectory() as folder, ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            self.addCleanup(thread.join, 5)
            try:
                def check(name, *args):
                    out = Path(folder) / name
                    argv = ["evaluate_replay", "test", str(out), "--port", str(server.server_port), *args]
                    with patch("sys.argv", argv):
                        code = evaluate_replay.main()
                    summary = json.loads((out / "summary.json").read_text())
                    self.assertEqual(code, int(not summary["passed"]))
                    return summary

                first = check("first", "--save-answers")
                saved = json.loads((Path(folder) / "first" / "answers.json").read_text(encoding="utf8"))
                self.assertEqual(set(saved), {"ko", "en", "ja", "es"})
                self.assertTrue(first["passed"])
                self.assertEqual(first["workloads"]["concurrent"]["requests"], 16)
                self.assertEqual(first["workloads"]["concurrent"]["tokens"], 160)
                base = Path(folder) / "first"
                self.assertTrue(check("second", "--reference", str(base), "--baseline",
                                      str(base / "replay.json"), "--max-elapsed-ratio", "1000")["passed"])
                self.assertTrue(check("third", "--reference", str(Path(folder) / "second"))["passed"])
                for label in ("extended", "transfer"):
                    def order(name):
                        return json.loads((Path(folder) / name / f"{label}.json").read_text())["order"]
                    self.assertEqual(order("first"), order("third"))
                    self.assertEqual(order("first"), order("second")[::-1])
                # A passing solo score must not hide a concurrent slowdown.
                ref = json.loads((base / "replay.json").read_text())
                ref["workloads"]["concurrent"]["tokens_per_second"] = 1e12
                slower = base / "service.json"
                slower.write_text(json.dumps(ref))
                result = check("service", "--profile", "service", "--baseline", str(slower),
                               "--max-elapsed-ratio", "1000")
                self.assertTrue(result["checks"]["replay"])
                self.assertFalse(result["checks"]["concurrent_throughput"])
                self.assertFalse(result["passed"])
                judge = ("--quick", "--judge-model", "biased", "--judge-port", str(server.server_port))
                advisory = check("advisory", *judge)
                self.assertTrue(advisory["passed"])
                self.assertFalse(advisory["advisory_judge"])
                self.assertEqual(advisory["judge_status"], "uncalibrated")
                self.assertFalse(check("required", *judge, "--require-judge")["passed"])
                expected[replay.CASES[-1][1]] = "wrong"
                self.assertFalse(check("bad", "--quick")["passed"])
            finally:
                server.shutdown()

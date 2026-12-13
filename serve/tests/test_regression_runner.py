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
    def test_bundle(self):
        expected = {prompt: text or key for key, prompt, text in replay.CASES + replay.CHECKS
                    + languages.CASES + languages.EXTRA + languages.TRANSFER}

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                text = expected[body["input"]]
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

                self.assertTrue(check("first")["passed"])
                base = Path(folder) / "first"
                self.assertTrue(check("second", "--reference", str(base), "--baseline",
                                      str(base / "replay.json"), "--max-elapsed-ratio", "1000")["passed"])
                expected[replay.CASES[-1][1]] = "wrong"
                self.assertFalse(check("bad", "--quick")["passed"])
            finally:
                server.shutdown()

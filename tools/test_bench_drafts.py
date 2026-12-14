"""Exercise the continuous decode benchmark with synthetic window logs."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
BENCH = Path(os.environ.get("BASALT_BENCH_BIN", ROOT / "bin" / "basalt-bench")).resolve()

ENGINE = """#!/usr/bin/env python3
import sys
from pathlib import Path
log = Path(sys.argv[sys.argv.index("--draft-log") + 1])
print("INFO continuous=1 batch_slots=1")
print("READY 12288 stop", flush=True)
for line in sys.stdin:
    if line.startswith("QUIT"):
        break
    if line.startswith("BGEN 0 "):
        log.write_text(WINDOWS, encoding="utf-8")
        print("BADM 0 2")
        print("BT 0 1 2 3 4 5 6")
        print("BDONE 0 6 stop 4 3 5 3 7 11 9", flush=True)
    else:
        print("ERR unsupported", flush=True)
"""

WINDOWS = """R temp=0.6 S=8
W 1 0 0 0 1 0
W 4 2 0 0 1 0 0.99 0.98 0.97
W 3 1 1 0 1 0 0 0
K 16 7 8
"""


@unittest.skipUnless(BENCH.is_file() and os.name == "posix", "requires basalt-bench and an executable script")
class BenchDrafts(unittest.TestCase):
    def report(self, windows):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            for fixture in ("conv", "struct", "prose", "prefill"):
                (root / (fixture + ".ids")).write_text("1,2,3\n", encoding="utf-8")
            engine = root / "engine"
            engine.write_text(ENGINE.replace("WINDOWS", repr(windows)), encoding="utf-8")
            engine.chmod(0o700)
            result = subprocess.run([str(BENCH), "--engine", str(engine), "--model", "m.basalt",
                                     "--fixtures", work, "--logs", str(root / "logs"), "-t", "conv", "-o", "json",
                                     "--", "--max-context", "12288"], capture_output=True, text=True, timeout=20)
            self.assertEqual(result.returncode, 0, result.stderr)
            return json.loads(result.stdout)["results"][0]

    def test_separate_window_sources(self):
        row = self.report(WINDOWS)
        self.assertEqual(row["windows"], 3)
        self.assertEqual(row["draft_windows"], {
            "windows_without_drafts": 1,
            "non_suffix": {"windows": 1, "drafted": 3, "accepted": 2},
            "suffix": {"windows": 1, "drafted": 2, "accepted": 1},
        })

    def test_cpu_work_requires_a_single_complete_summary(self):
        summary = "C 3 2 4 6000000000\n"
        self.assertEqual(self.report(WINDOWS + summary)["cpu_experts"],
                         dict(jobs=2, routed_entries=4, logical_blob_bytes=6000000000))
        for suffix in ("", "C 2 2 4 100", "C 3 2 1 100", "C 3 2 4", "C 3 2 4 -1", "C 3 2 4 100 extra",
                       summary * 2, summary + "W 1 0 0 0 1 0"):
            with self.subTest(suffix=suffix):
                self.assertNotIn("cpu_experts", self.report(WINDOWS + suffix))

    def test_missing_or_inconsistent_counts(self):
        for windows in ("", WINDOWS.replace("4 2 0", "4 1 0"), WINDOWS.replace("3 1 1", "3 3 1")):
            with self.subTest(windows=windows):
                self.assertNotIn("draft_windows", self.report(windows))

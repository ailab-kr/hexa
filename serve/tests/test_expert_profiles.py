"""Profile ranking, validation and replay configuration contracts."""
import struct
import unittest
from pathlib import Path

from serve.config import build_parser, model_settings
from tools.merge_expert_profiles import merge, read_profile

ROOT = Path(__file__).resolve().parents[2]


def profile(order, layers=2, experts=2):
    pairs = b"".join(struct.pack("<HH", *divmod(i, experts)) for i in order)
    inverse = struct.pack("<4i", *(order.index(i) for i in range(4)))
    return struct.pack("<5I", 1, layers, experts, 4, 4) + pairs + inverse


class Profiles(unittest.TestCase):
    def test_consensus(self):
        a = profile([3, 2, 1, 0])
        b = profile([2, 3, 0, 1])
        expected = profile([2, 3, 0, 1])
        self.assertEqual(merge([a, b]), expected)
        self.assertEqual(merge([b, a]), expected)
        self.assertEqual(merge([a, a]), a)
        self.assertEqual(merge([a, a, b]), a)

    def test_invalid_profiles(self):
        a = profile([3, 2, 1, 0])
        for broken in (b"", a[:-1], a + b"x", b"\x02" + a[1:], a[:20] + a[24:28] + a[24:],
                       a[:20] + b"\xff\xff" + a[22:], a[:-4] + b"\xff" * 4):
            with self.subTest(size=len(broken)), self.assertRaises(ValueError):
                read_profile(broken)
        with self.assertRaises(ValueError):
            merge([a, profile([0, 1, 2, 3], 1, 4)])
        with self.assertRaises(ValueError):
            merge([a])

    def test_code_preset(self):
        def read(name):
            path = ROOT / f"docs/configuration/{name}.json"
            (args, _, words, _), = model_settings(build_parser(), ["--config", str(path)])
            return args, words
        normal, baseline = read("qwen4-35b")
        coding, candidate = read("qwen4-35b-code")
        self.assertIsNone(normal.reasoning_effort)
        self.assertEqual(coding.reasoning_effort, "low")
        self.assertEqual(coding.max_running, normal.max_running)
        self.assertEqual(candidate, baseline)

    def test_batch_replay(self):
        path = ROOT / "docs/configuration/qwen4-replay-batch.json"
        (args, _, words, _), = model_settings(build_parser(), ["--config", str(path)])
        self.assertEqual(args.max_running, 4)
        for flag in ("--reproducible", "--diag-tier-frozen", "--expert-cache", "--expert-profile"):
            self.assertIn(flag, words)
        self.assertNotIn("--deterministic", words)
        self.assertNotIn("--diag-fixed-experts", words)

    def test_four_slot_diagnostic(self):
        path = ROOT / "docs/configuration/qwen4-deterministic.json"
        (args, _, words, _), = model_settings(build_parser(), ["--config", str(path)])
        self.assertEqual(args.max_running, 4)
        self.assertIn("--deterministic", words)

    def test_examples(self):
        for name, switch in (("calibrate", "--expert-profile-save"), ("replay-fast", "--expert-profile")):
            path = ROOT / f"docs/configuration/qwen4-{name}.json"
            (args, _, words, _), = model_settings(build_parser(), ["--config", str(path)])
            self.assertEqual(args.max_running, 1)
            self.assertIn(switch, words)
            self.assertEqual("--reproducible" in words, name == "replay-fast")
            self.assertEqual("--adapt-swaps" in words, name == "replay-fast")
            self.assertNotIn("--diag-fixed-experts", words)

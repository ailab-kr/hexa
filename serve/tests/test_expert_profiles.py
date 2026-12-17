"""Profile ranking, validation and replay configuration contracts."""
import hashlib
import json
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

    def test_reciprocal_rank_fusion(self):
        a = profile([0, 1, 2, 3])
        b = profile([2, 1, 3, 0])
        self.assertEqual(merge([a, b]), profile([1, 2, 0, 3]))
        self.assertEqual(merge([a, b], rrf_k=0), profile([2, 0, 1, 3]))
        self.assertEqual(merge([b, a], rrf_k=0), merge([a, b], rrf_k=0))
        self.assertEqual(merge([b, b], rrf_k=1023), b)
        # Opposite rankings give symmetric ties at the ends and in the middle.
        self.assertEqual(merge([a, profile([3, 2, 1, 0])], rrf_k=1023), profile([0, 3, 1, 2]))
        for k in (-1, True, 1.5):
            with self.subTest(k=k), self.assertRaises(ValueError):
                merge([a, b], rrf_k=k)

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

    def test_fast_code_profile(self):
        from tools.evaluate_exact import fixtures

        root = ROOT / "docs/configuration"
        old = json.loads((root / "qwen4-35b-code.json").read_text())
        path = root / "qwen4-35b-code-fast.json"
        fast = json.loads(path.read_text())
        old["engine"]["expert-profile"] = "docs/configuration/qwen4-35b-code.prof"
        self.assertEqual(fast, old)
        (_, _, words, _), = model_settings(build_parser(), ["--config", str(path)])
        profile_path = words[words.index("--expert-profile") + 1]
        self.assertEqual(read_profile((ROOT / profile_path).read_bytes())[0], (40, 256))
        from serve.tests.test_replay import calibration_prompts

        prompts = calibration_prompts()["code"]
        self.assertEqual(len(prompts), 48)
        programs = {p.split("\n", 1)[1] for p in prompts}
        self.assertEqual(len(programs), 12)
        for form in ("slice", "indices"):
            self.assertTrue(programs.isdisjoint(c[3].split("\n", 1)[1] for c in fixtures(0, 41, form)))

    def test_5070ti_placement_and_drafter(self):
        root = ROOT / "docs/configuration"
        for variant, devices, mode, drafter in (("1x", "0", None, "dflash2"),
                                                ("2x-peer", "0,1", "peer", "dflash2"),
                                                ("2x-split", "0,1", "split", "mtp")):
            with self.subTest(variant=variant):
                path = root / f"qwen4-35b-5070ti-{variant}.json"
                (args, _, words, _), = model_settings(build_parser(), ["--config", str(path)])
                self.assertEqual(args.gpu, devices)
                self.assertEqual(args.gpu_mode, mode)
                self.assertEqual(args.max_running, 4)
                self.assertEqual(args.reasoning_effort, "low")
                self.assertNotIn("--vram-reserve-mib", words)
                self.assertIn("--reproducible", words)
                self.assertEqual(words[words.index("--drafter") + 1], drafter)
                self.assertEqual(words[words.index("--expert-cache") + 1], "auto")
                self.assertEqual(words[words.index("--expert-profile") + 1],
                                 "docs/configuration/qwen4-35b-code.prof")

    def test_5070ti_long_context_baseline(self):
        path = ROOT / "docs/configuration/qwen4-35b-5070ti-384k.json"
        (args, _, words, _), = model_settings(build_parser(), ["--config", str(path)])
        self.assertEqual((args.gpu, args.max_running, args.reasoning_effort), ("0", 1, "low"))
        self.assertIsNone(args.reasoning_budget_tokens)
        self.assertEqual(args.answer_loop_tokens, 0)
        self.assertIn("--reproducible", words)
        self.assertIn("--diag-tier-frozen", words)
        self.assertNotIn("--exp", words)
        for flag, value in {
            "--kv": "int8", "--max-context": "393216", "--drafter": "dflash2",
            "--expert-profile": "docs/configuration/qwen4-35b-serial-mixed.prof",
            "--adapt-swaps": "0", "--peer-adapt-swaps": "0",
            "--expert-cache": "6694", "--pool-workers": "8", "--vram-reserve-mib": "512",
        }.items():
            self.assertEqual(words[words.index(flag) + 1], value, flag)
        profile = ROOT / words[words.index("--expert-profile") + 1]
        self.assertEqual(read_profile(profile.read_bytes())[0], (40, 256))

    def test_5070ti_korean_chat(self):
        path = ROOT / "docs/configuration/qwen4-35b-5070ti-384k-chat.json"
        (args, _, words, _), = model_settings(build_parser(), ["--config", str(path)])
        self.assertEqual(Path(args.model), path.with_name("Qwen4-35B-A3B-NVFP4.basalt"))
        self.assertEqual((args.alias, args.port), ("qwen4-code", 8080))
        self.assertEqual((args.gpu, args.max_running, args.reasoning_effort), ("0", 1, "low"))
        self.assertIsNone(args.reasoning_budget_tokens)
        self.assertEqual((args.temperature, args.seed, args.answer_loop_tokens), (0, 97, 64))
        self.assertIn("--reproducible", words)
        self.assertNotIn("--diag-tier-frozen", words)
        for flag, value in {
            "--kv": "int8", "--max-context": "393216", "--drafter": "dflash2",
            "--spec": "8", "--script-filter": "auto", "--prefill": "auto:16384",
            "--ram-reserve-mib": "4096", "--prefill-cpu-share": "0", "--conversation-cache-min-tokens": "256",
            "--adapt-swaps": "64", "--adapt-every": "6", "--peer-adapt-swaps": "0",
            "--expert-cache": "6694", "--pool-workers": "12", "--vram-reserve-mib": "480",
            "--exp": "request_tiers=1,cum_scale=1.10", "--prompt-cache": "2",
        }.items():
            self.assertEqual(words[words.index(flag) + 1], value, flag)
        profile = (ROOT / words[words.index("--expert-profile") + 1]).read_bytes()
        vocab = (ROOT / words[words.index("--draft-vocab") + 1]).read_bytes()
        self.assertEqual(read_profile(profile)[0], (40, 256))
        self.assertEqual(hashlib.sha256(profile).hexdigest(),
                         "88985c0faad8a4adf9400be4f9946f7e1f7be52cfbe4298cc1aad6d6767fd940")
        ids = struct.unpack("<47039i", vocab)
        self.assertEqual(list(ids), sorted(set(ids)))
        self.assertEqual(hashlib.sha256(vocab).hexdigest(),
                         "dc2d85d9ea25339abad15810d1992e5bc6dd6c2948eba5b53fef8071d5d69f9b")

    def test_5070ti_korean_prose(self):
        directory = ROOT / "docs/configuration"
        chat = directory / "qwen4-35b-5070ti-384k-chat.json"
        prose = directory / "qwen4-35b-5070ti-384k-prose.json"
        expected = json.loads(chat.read_text(encoding="utf-8"))
        expected["models"][0]["script-filter"] = "auto-ko"
        expected["models"][0]["short-ko-budget-tokens"] = 96
        expected["engine"]["conversation-cache-min-tokens"] = 8192
        expected["engine"]["exp"] += ",kv_replay_mib=640"
        expected["engine"]["vram-reserve-mib"] = 416
        self.assertEqual(json.loads(prose.read_text(encoding="utf-8")), expected)
        (args, _, words, _), = model_settings(build_parser(), ["--config", str(prose)])
        self.assertEqual(args.reasoning_effort, "low")
        self.assertEqual(words[words.index("--script-filter") + 1], "auto-ko")
        self.assertEqual(words[words.index("--conversation-cache-min-tokens") + 1], "8192")
        self.assertEqual(words[words.index("--max-context") + 1], "393216")
        self.assertIn("--reproducible", words)

    def test_5070ti_short_chat_override(self):
        path = ROOT / "docs/configuration/qwen4-35b-5070ti-384k-prose.json"
        cfg = ["--config", str(path)]
        (base, _, words, _), = model_settings(build_parser(), cfg)
        (off, _, changed, _), = model_settings(build_parser(), cfg + ["--short-ko-budget-tokens", "0"])
        self.assertEqual(base.short_ko_budget_tokens, 96)
        self.assertEqual(off.short_ko_budget_tokens, 0)
        self.assertEqual(off.reasoning_effort, "low")
        self.assertEqual(words, changed)

    def test_general_serial(self):
        path = ROOT / "docs/configuration/qwen4-35b-5070ti-general.json"
        (args, _, words, _), = model_settings(build_parser(), ["--config", str(path)])
        self.assertEqual((args.gpu, args.max_running, args.reasoning_effort), ("0", 1, "low"))
        for flag in ("--reproducible", "--diag-tier-frozen"):
            self.assertIn(flag, words)
        for flag, value in {
            "--max-context": "12288", "--kv": "int8", "--drafter": "dflash2",
            "--expert-cache": "6694", "--pool-workers": "16",
            "--expert-profile": "docs/configuration/qwen4-35b-serial-mixed.prof",
            "--adapt-swaps": "0", "--peer-adapt-swaps": "0", "--prefill-cpu-share": "0",
            "--vram-reserve-mib": "512", "--ram-reserve-mib": "4096",
        }.items():
            self.assertEqual(words[words.index(flag) + 1], value, flag)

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

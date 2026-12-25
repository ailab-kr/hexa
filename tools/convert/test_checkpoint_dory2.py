"""tools/convert/checkpoint_dory2.py: the FP8 rounding against the nearest value of the whole code table, and a mini release
(three layers, one of each kind) converted by convert.py: the NVFP4 matrix's bytes, the loop tables and the refusals."""
from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import tempfile
import unittest

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]

import checkpoint_dory2 as D  # noqa: E402
from checkpoint_museglimmer import scale_tiles  # noqa: E402
from gguf_writer import GGUFWriter  # noqa: E402
from model_file import ModelFile  # noqa: E402
from test_checkpoint_museglimmer import write_safetensors  # noqa: E402

H, V = 256, 384


def values(c, s):
    return np.where(c & 0x80, -1, 1) * D.E4M3[c & 0x7F] * s[:, None]


def release(d: pathlib.Path):
    rng = np.random.default_rng(3)
    f = lambda *sh: rng.standard_normal(sh).astype(np.float32)
    layers = ["linear_attention", "full_attention", "mlp"]
    (d / "config.json").write_text(json.dumps({
        "model_type": "dory2", "hidden_size": H, "vocab_size": V, "intermediate_size": 2 * H, "n_input_layers": 1, "n_recurrent_layers": 1,
        "n_output_layers": 1, "layer_types": layers, "loop_conditioning_max_loops": 4, "max_position_embeddings": 4096, "num_attention_heads": 2,
        "num_key_value_heads": 1}))
    (d / "generation_config.json").write_text(json.dumps({"temperature": 1.0, "top_p": 0.95}))
    vocab = {chr(33 + i) if i < 94 else f"t{i}": i for i in range(V)}
    (d / "tokenizer.json").write_text(json.dumps({"model": {"type": "BPE", "vocab": vocab, "merges": [], "ignore_merges": True}, "added_tokens": [],
                                                  "pre_tokenizer": {"pretokenizers": [{"type": "Split", "pattern": {"Regex": D.SPLIT}}]}}))
    (d / "tokenizer_config.json").write_text("{}")
    g = {"token_embd.weight": f(V, H), "output.weight": f(V, H), "output_norm.weight": f(H), "loop_entry_norm.weight": f(H), "state_alpha.weight": f(H),
         "state_update.weight": f(H, H), "state_update.bias": f(H)}
    for n, rows in (("loop_cond_up", 512), ("loop_cond_down", 8)):
        g[n + ".weight"], g[n + ".bias"] = f(rows, 512) * 0.01, f(rows)
    for n in ("loop_entry_gamma", "loop_entry_beta", "loop_input_mix", "loop_exit_gate"):
        g[n + ".weight"], g[n + ".bias"] = f(H, 8), f(H)
    st, mats = {}, []

    def mat(gg, name, rows, K, fp4=False):
        g[gg + ".weight"] = f(rows, K)
        if fp4:
            codes, sc = rng.integers(0, 256, (rows, K // 2), np.uint8), rng.integers(8, 0x78, (rows, K // 16), np.uint8)
            st[name + ".weight"], st[name + ".weight_scale"] = ("U8", codes.shape, codes.tobytes()), ("F8_E4M3", sc.shape, sc.tobytes())
            st[name + ".weight_scale_2"] = ("F32", (), np.array([0.5], "<f4").tobytes())
            mats.append((codes, sc))
        else:
            st[name + ".weight"] = ("F8_E4M3", (rows, K), bytes(rows * K))
    m = "model.layers.%d.mixer."
    for gg, n in (("attn_q", "q_proj"), ("attn_k", "k_proj"), ("attn_v", "v_proj"), ("attn_gate", "z_proj"), ("ssm_out", "out_proj")):
        mat("blk.0." + gg, m % 0 + n, 128, H, fp4=n == "q_proj")
    for n, sh in (("ssm_alpha.weight", (32, H)), ("ssm_beta.weight", (96, H)), ("ssm_dt.bias", (32,)), ("ssm_a", (32,)), ("ssm_norm.weight", (H,)), ("ssm_conv1d.weight", (64, 4))):
        g["blk.0." + n] = f(*sh)
    for gg, n in (("attn_q", "q_proj"), ("attn_k", "k_proj"), ("attn_v", "v_proj"), ("attn_output", "o_proj")):
        mat("blk.1." + gg, m % 1 + n, H, H)
    mat("blk.2.ffn_up", m % 2 + "up_proj", 2 * H, H), mat("blk.2.ffn_down", m % 2 + "down_proj", H, 2 * H)
    for l in range(3):
        g[f"blk.{l}.attn_norm.weight"] = f(H)
        if l:
            g[f"blk.{l}.loop_adapter_down.weight"], g[f"blk.{l}.loop_adapter_up.weight"] = f(256, H), f(H, 256)
            for n in ("loop_gamma", "loop_beta", "loop_gate", "loop_adapter_gate"):
                g[f"blk.{l}.{n}.weight"], g[f"blk.{l}.{n}.bias"] = f(H, 8), f(H)
    write_safetensors(d / "model-00001-of-00001.safetensors", st)
    w = GGUFWriter()
    w.add("general.architecture", "dory2")
    w.add("dory2.layer_pattern", "M*-")
    for n, a in g.items():
        bf = n == "token_embd.weight"       # stored as it is, so BF16 as in the release
        w.add_raw(n, list(reversed(a.shape)), "BF16" if bf else "F32", (a.view(np.uint32) >> 16).astype("<u2").tobytes() if bf else a.tobytes())
    w.write(d / "bf16.gguf")
    return g, mats


def convert(d, *more):
    return subprocess.run([sys.executable, str(HERE / "convert.py"), "--checkpoint", str(d), "--out", str(d / "out.basalt"), *more], capture_output=True, text=True)


class Dory2(unittest.TestCase):
    def test_fp8_rows_take_the_nearest_code(self):
        w = np.random.default_rng(1).standard_normal((40, 64)).astype(np.float32)
        w[3] = 0
        c, s = D.fp8_rows(w)
        table = np.concatenate([D.E4M3, -D.E4M3])
        best = np.abs(w[:, :, None] / s[:, None, None] - table).min(-1) * s[:, None]
        np.testing.assert_allclose(np.abs(values(c, s) - w), best, atol=1e-6)
        self.assertEqual(int((c & 0x7F).max()), 126)

    def test_a_release_becomes_a_pack(self):
        with tempfile.TemporaryDirectory() as t:
            d = pathlib.Path(t)
            g, mats = release(d)
            r = convert(d, "--gguf", str(d / "bf16.gguf"))
            self.assertEqual(r.returncode, 0, r.stderr[-2000:])
            f = ModelFile(d / "out.basalt")
            meta = json.loads(f.read("meta"))
            data, tens = f.read("gguf"), meta["tensors"]
            raw = lambda n: data[tens[n]["offset"]:tens[n]["offset"] + tens[n]["bytes"]]
            self.assertEqual([meta["gguf_kv"]["dory2." + k] for k in ("input_layers", "loop_layers", "output_layers", "layer_pattern")], [1, 1, 1, "M*-"])
            codes, sc = mats[0]
            self.assertEqual(raw("blk.0.delta_q.weight"), codes.tobytes() + scale_tiles(sc).tobytes())
            c, s = D.fp8_rows(np.concatenate([g["blk.0.ssm_alpha.weight"], g["blk.0.ssm_beta.weight"]]))
            self.assertEqual((raw("blk.0.delta_coef.weight"), raw("blk.0.delta_coef.scale")), (c.tobytes(), s.tobytes()))
            self.assertEqual(sum(n.endswith(".mix") for n in tens), 10)                    # 1 + 2 + 3 + 4 loops
            self.assertIn("loop.4.3.blk.2.gate", tens)
            self.assertNotIn("loop.4.2.blk.2.gate", tens)                                  # the output block runs once
            self.assertFalse(np.array_equal(np.frombuffer(raw("loop.2.0.gamma"), "<f4"), np.frombuffer(raw("loop.4.0.gamma"), "<f4")))

    def test_the_gguf_is_needed(self):
        with tempfile.TemporaryDirectory() as t:
            d = pathlib.Path(t)
            release(d)
            r = convert(d)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("--gguf", r.stderr + r.stdout)


if __name__ == "__main__":
    unittest.main()

"""A dory2 pack (NVIDIA Nemotron-Labs Dory 2.0 4B: a dense decoder whose middle layers run K times a token) from NVIDIA's
two releases of the model, for tools/convert/convert.py:

  --checkpoint DIR  nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4: the NVFP4 matrices, the tokenizer, template and config
  --gguf FILE       the BF16 GGUF (nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF): every other tensor

  gguf              NVFP4 matrices as NVFP4_PLANES (type 45), the release's codes and scales, `weight_scale_2` as `<name>.scale`;
                    the matrices the release keeps in 8 bits as F8_E4M3 rows (type 44), rounded here once from BF16: a row's
                    FP32 scale amax / 448 in `<name>.scale`, the codes nearest; the embedding BF16; norms and other vectors F32.
                    The loops' conditions depend on K and the loop alone, so the pack holds their tables
                    (`loop.<K>.<k>.*`) for K = 1 .. 4 in place of the network that makes them.
  tokenizer/*, meta from the NVFP4 release's files

Needs numpy.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import sys
import tempfile
import time

import numpy as np

import checkpoint as C
import model_sections as S
from checkpoint_museglimmer import Checkpoint, planes_bytes, scale_tiles

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from gguf_reader import GGUFFile  # noqa: E402
from model_file import TENSOR_ALIGN  # noqa: E402

ARCH = "dory2"
TYPE_ID = {"F32": 0, "BF16": 30, "F8_E4M3": 44, "NVFP4_PLANES": 45}
MAX_LOOPS = 4
# the pre-tokenizer split of the release's tokenizer.json (the cased letter classes, a digit a piece)
SPLIT = (r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
         r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
         r"|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+")

_c = np.arange(127)
E4M3 = np.where(_c < 8, _c / 8 * 2.0 ** -6, (1 + (_c & 7) / 8) * 2.0 ** ((_c >> 3).astype(float) - 7)).astype(np.float32)
E4M3_MID = (E4M3[1:] + E4M3[:-1]) / 2


def fp8_rows(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """f32 rows -> E4M3 codes and a scale a row (amax / 448; 1 for a row of zeros)."""
    s = np.abs(w).max(1) / np.float32(448)
    s[s == 0] = 1
    c = np.empty(w.shape, np.uint8)
    for r in range(0, len(w), 2048):
        x = w[r:r + 2048] / s[r:r + 2048, None]
        c[r:r + 2048] = np.searchsorted(E4M3_MID, np.abs(x)).astype(np.uint8) | (np.signbit(x).astype(np.uint8) << 7)
    return c, s.astype(np.float32)


def silu(x):
    return x / (1 + np.exp(-x))


class Source:
    """The BF16 GGUF's tensors as f32."""

    def __init__(self, path):
        self.g = GGUFFile(path)
        self.t = {t.name: t for t in self.g.tensors}

    def kv(self, key):
        v = self.g.metadata.get(f"{ARCH}.{key}")
        if v is None:
            raise S.ConvertError(f"the GGUF has no {ARCH}.{key}")
        return v

    def raw(self, name) -> np.ndarray:
        t = self.t.get(name)
        if t is None:
            raise S.ConvertError(f"the GGUF has no tensor {name}")
        if t.type_name not in ("BF16", "F32"):
            raise S.ConvertError(f"{name} is {t.type_name}: the BF16 GGUF is needed")
        shape = tuple(int(d) for d in reversed(t.shape))
        return np.memmap(self.g.path, "<u2" if t.type_name == "BF16" else "<f4", "r", self.g.data_start + t.offset, shape)

    def f32(self, name) -> np.ndarray:
        a = self.raw(name)
        return (a.astype(np.uint32) << np.uint32(16)).view(np.float32) if a.dtype == np.uint16 else np.asarray(a, np.float32)


class Plan:
    """The pack's `gguf` tensors in order: (name, type, ne, bytes function, how)."""

    def __init__(self, ck: Checkpoint, src: Source):
        self.ck, self.src, self.items = ck, src, []
        c = ck.config
        if c.get("model_type") != ARCH:
            raise S.ConvertError(f"config.json: model_type {c.get('model_type')}, expected {ARCH}")
        self.h = int(c["hidden_size"])
        self.blocks = [int(c[k]) for k in ("n_input_layers", "n_recurrent_layers", "n_output_layers")]
        kinds = {"linear_attention": "M", "full_attention": "*", "mlp": "-"}
        self.pattern = "".join(kinds.get(k, "?") for k in c["layer_types"])
        if "?" in self.pattern or len(self.pattern) != sum(self.blocks) or self.pattern != str(src.kv("layer_pattern")):
            raise S.ConvertError("the two releases' layers differ")
        if int(c["loop_conditioning_max_loops"]) != MAX_LOOPS:
            raise S.ConvertError(f"config.json: loop_conditioning_max_loops is not {MAX_LOOPS}")
        f = src.f32
        self.add("token_embd.weight", "BF16", [self.h, int(c["vocab_size"])], lambda: src.raw("token_embd.weight").tobytes(), "as_stored")
        self.fp8("output", lambda: f("output.weight"))
        self.vec("output_norm.weight", f("output_norm.weight"))
        self.vec("loop_norm.weight", f("loop_entry_norm.weight"))
        self.vec("loop_alpha", np.logaddexp(0, f("state_alpha.weight")))
        self.vec("loop_update.bias", f("state_update.bias"))
        self.fp8("loop_update", lambda: f("state_update.weight"))
        for l, kind in enumerate(self.pattern):
            self.layer(l, kind)
        self.conditions()

    def add(self, name, type_name, ne, fn, how):
        self.items.append((name, type_name, ne, fn, how))

    def vec(self, name, a):
        a = np.asarray(a, "<f4").reshape(-1)
        self.add(name, "F32", [a.size], a.tobytes, "f32")

    def fp8(self, name, get):
        """A matrix rounded to FP8 rows; its tensor and its scales share one rounding."""
        made = {}

        def part(i):
            if not made:
                made["v"] = fp8_rows(get())
            b = made["v"][i].tobytes()
            if i == 1:
                made.clear()
            return b
        rows, K = get().shape
        self.add(name + ".weight", "F8_E4M3", [K, rows], lambda: part(0), "fp8_rows")
        self.add(name + ".scale", "F32", [rows], lambda: part(1), "fp8_rows")

    def mat(self, name, gguf_name, st):
        """An NVFP4 matrix as the release stores it, else the BF16 matrix in FP8 rows."""
        t = self.ck.t.get(st + ".weight")
        if t is None:
            raise S.ConvertError(f"no tensor {st}.weight")
        if t[2] != "U8":
            return self.fp8(name, lambda: self.src.f32(gguf_name + ".weight"))
        rows, K = t[3][0], t[3][1] * 2
        if rows % 128 or K % 64:
            raise S.ConvertError(f"{st}: {rows} x {K} is not whole NVFP4 tiles")
        self.ck.need(st + ".weight_scale", "F8_E4M3", [rows, K // 16])

        def planes():
            sc = self.ck.raw_rows(st + ".weight_scale", 0, rows, K // 16)
            if (sc & 0x80).any() or (sc == 0x7F).any():
                raise S.ConvertError(f"{st}.weight_scale: a UE4M3 scale with the sign bit set or NaN")
            return self.ck.raw(st + ".weight") + scale_tiles(sc).tobytes()
        self.add(name + ".weight", "NVFP4_PLANES", [K, rows], planes, "nvfp4_as_stored")
        self.vec(name + ".scale", [self.ck.f32(st + ".weight_scale_2")])

    def layer(self, l, kind):
        f, g, b, st = self.src.f32, f"blk.{l}.", f"blk.{l}.", f"model.layers.{l}.mixer."
        self.vec(b + "norm", f(g + "attn_norm.weight"))
        if kind == "M":
            for a, n, s in (("q", "attn_q", "q_proj"), ("k", "attn_k", "k_proj"), ("v", "attn_v", "v_proj"),
                            ("gate", "attn_gate", "z_proj"), ("output", "ssm_out", "out_proj")):
                self.mat(f"{b}delta_{a}", g + n, st + s)
            self.fp8(b + "delta_coef", lambda: np.concatenate([f(g + "ssm_alpha.weight"), f(g + "ssm_beta.weight")]))
            for a, n in (("dt", "ssm_dt.bias"), ("a", "ssm_a"), ("gamma", "ssm_norm.weight"), ("conv", "ssm_conv1d.weight")):
                self.vec(f"{b}delta_{a}", f(g + n))
        elif kind == "*":
            for a, s in (("q", "q_proj"), ("k", "k_proj"), ("v", "v_proj"), ("output", "o_proj")):
                self.mat(f"{b}attn_{a}", f"{g}attn_{a}", st + s)
        else:
            self.mat(b + "ffn_up", g + "ffn_up", st + "up_proj")
            self.mat(b + "ffn_down", g + "ffn_down", st + "down_proj")
        if l >= self.blocks[0]:
            self.fp8(b + "adapter_down", lambda: f(g + "loop_adapter_down.weight"))
            self.fp8(b + "adapter_up", lambda: f(g + "loop_adapter_up.weight"))

    def conditions(self):
        """Every loop's gains, shifts and gates for K = 1 .. 4: linear maps of a conditioning vector of (progress, budget)."""
        f = self.src.f32
        lin = lambda n, x: f(n + ".weight") @ x + f(n + ".bias")
        half = 128
        freq = np.exp(np.arange(half) * (-np.log(100.0) / half))
        wave = lambda v: np.concatenate([np.cos(100.0 * v * freq), np.sin(100.0 * v * freq)])
        n_in, n_loop, n_out = self.blocks
        maps = {(l, a): (f(f"blk.{l}.{n}.weight"), f(f"blk.{l}.{n}.bias") + one)
                for l in range(n_in, len(self.pattern))
                for a, n, one in (("gamma", "loop_gamma", 1), ("beta", "loop_beta", 0), ("gate", "loop_gate", 1), ("adapter_gate", "loop_adapter_gate", 0))}
        for K in range(1, MAX_LOOPS + 1):
            for k in range(K):
                c = lin("loop_cond_down", silu(lin("loop_cond_up", np.concatenate([wave((k + 1) / K), wave(K / MAX_LOOPS)]).astype(np.float32))))
                b = f"loop.{K}.{k}."
                self.vec(b + "gamma", lin("loop_entry_gamma", c) + 1)
                self.vec(b + "beta", lin("loop_entry_beta", c))
                self.vec(b + "mix", lin("loop_input_mix", c))
                self.vec(b + "exit", lin("loop_exit_gate", c) + (1 if k == 0 else 0))
                for l in range(n_in, n_in + n_loop + (n_out if k == K - 1 else 0)):
                    for a in ("gamma", "beta", "gate", "adapter_gate"):
                        w, bias = maps[l, a]
                        self.vec(f"{b}blk.{l}.{a}", w @ c + bias)

    @staticmethod
    def type_bytes(type_name, ne):
        if type_name == "NVFP4_PLANES":
            return planes_bytes(ne[1], ne[0])
        return {"F32": 4, "BF16": 2, "F8_E4M3": 1}[type_name] * int(np.prod(ne))


def model_kv(ck: Checkpoint, plan: Plan, name: str) -> dict:
    c = ck.config
    gen = json.loads((ck.dir / "generation_config.json").read_text(encoding="utf-8"))
    A = ARCH + "."
    kv = {"general.architecture": ARCH, "general.type": "model", "general.name": name, "general.license": "other", "general.license.name": "openmdw-1.1",
          "general.file_type": TYPE_ID["NVFP4_PLANES"], "general.quantization_version": 2,
          A + "block_count": len(plan.pattern), A + "input_layers": plan.blocks[0], A + "loop_layers": plan.blocks[1], A + "output_layers": plan.blocks[2],
          A + "layer_pattern": plan.pattern, A + "context_length": int(c["max_position_embeddings"]), A + "embedding_length": plan.h,
          A + "feed_forward_length": int(c["intermediate_size"]), A + "vocab_size": int(c["vocab_size"]),
          A + "attention.head_count": int(c["num_attention_heads"]), A + "attention.head_count_kv": int(c["num_key_value_heads"])}
    for k, key in (("top_p", "general.sampling.top_p"), ("temperature", "general.sampling.temp")):
        if k in gen:
            kv[key] = C.f32(gen[k])
    kv.update(C.tokenizer_kv(ck, ARCH, SPLIT))
    return kv


def build(a, Job, fingerprint, die) -> None:
    import tokenizer
    if len(a.gguf or []) != 1 or a.head or a.dflash2 or a.drafter:
        die("a Dory 2 --checkpoint takes --gguf FILE (the BF16 release), --out, --name and --force")
    out = pathlib.Path(a.out)
    if out.exists() and not a.force:
        die(f"{out} exists (use --force to overwrite)")
    try:
        ck = Checkpoint(a.checkpoint)
        plan = Plan(ck, Source(a.gguf[0]))
        name = a.name or "Nemotron-Labs Dory 2.0 4B NVFP4"
        kv = model_kv(ck, plan, name)
    except S.ConvertError as e:
        die(str(e))
    partial, w = S.stage_pack(out)
    job = Job(w)
    ok = False
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tokenizer.extract_metadata(kv, pathlib.Path(tmp))
            print("writing sections:", flush=True)
            for p in sorted(q for q in (pathlib.Path(tmp) / "tokenizer").iterdir() if q.is_file()):
                job.file(f"tokenizer/{p.name}", p)

            def parts():
                for n, type_name, ne, fn, _ in plan.items:
                    b = fn()
                    if len(b) != Plan.type_bytes(type_name, ne):
                        raise S.ConvertError(f"{n}: {len(b)} bytes, expected {Plan.type_bytes(type_name, ne)}")
                    yield b
            t = time.time()
            offs = w.add_parts("gguf", parts(), TENSOR_ALIGN)
            job._report("gguf", w.entries[-1][2], time.time() - t)
            tens = {n: {"type": ty, "type_id": TYPE_ID[ty], "shape": [int(x) for x in ne], "bytes": Plan.type_bytes(ty, ne), "offset": off, "how": how}
                    for (n, ty, ne, _, how), off in zip(plan.items, offs)}
            meta = {"format": "basalt", "version": 2, "name": name, "arch": ARCH, "converter": {"tool": "tools/convert/convert.py"},
                    "sources": [{"path": p.name, "size": p.stat().st_size, "fingerprint_sha256_first_last_64mib_and_size": fingerprint(p)}
                                for p in [*ck.shards, pathlib.Path(a.gguf[0])]],
                    "gguf_kv": kv, "tensors": tens, "license": {"name": "OpenMDW-1.1"},
                    "checkpoint": {"dir": pathlib.Path(a.checkpoint).name, "config_sha256": hashlib.sha256((ck.dir / "config.json").read_bytes()).hexdigest()}}
            job.bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        w.close()
        ok = True
    except S.ConvertError as e:
        die(str(e))
    finally:
        if not ok:
            try:
                w.f.close()
            except OSError:
                pass
            partial.unlink(missing_ok=True)
    S.publish_pack(partial, out, a.force)
    print(f"done: {len(job.rows)} sections, {out.stat().st_size / (1 << 30):.3f} GiB, {time.time() - job.t0:.1f} s -> {out}")

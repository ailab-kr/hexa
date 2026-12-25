"""A block drafter joins a dory2 pack as its `draft` section; no other section moves.

  python tools/convert/dory2_draft_attach.py --into PACK.basalt --drafter DIR --undo-dir NEWDIR [--format nvfp4|bf16]
  python tools/convert/dory2_draft_attach.py --into PACK.basalt --undo NEWDIR        the pack as it was, bit for bit

DIR holds model.safetensors (the drafter's BF16 matrices, FP32 vectors and its words' ids, `words`) and config.json. The
matrices go in as NVFP4 planes (each block of 16 values under the scale of least squared error) or BF16 as trained (the
gated pairs NVFP4 either way: the engine runs those in 4 bits only). The target checks every draft, so their rounding changes the speed, never the output. meta.draft records the settings and where
each tensor lies in the section.

Needs numpy.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import tempfile

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import checkpoint_experts  # noqa: E402
import checkpoint_qwen35 as Q35  # noqa: E402
from dfly_attach import read_header  # noqa: E402
from model_file import ModelFile, append_section, undo_append  # noqa: E402

SECTION, TYPE_ID = "draft", {"F32": 0, "I32": 26, "BF16": 30, "NVFP4_PLANES": 45}
LAYER = ("q", "k", "v", "ctx_k", "ctx_v", "o", "gate", "up", "down", "attn_norm", "ffn_norm", "q_norm", "k_norm")
SHARED = ("ctx_rows", "ctx_embd", "ctx_norm", "mask", "step_embd", "step_norm", "step_gate", "step_up", "step_down", "out_norm", "out", "head", "words")


def die(msg: str):
    raise SystemExit(f"dory2_draft_attach: {msg}")


def slots(words: np.ndarray, vocab: int) -> np.ndarray:
    """A token's row in the drafter's head, -1 for none."""
    if len(np.unique(words)) != len(words) or words.min() < 0 or words.max() >= vocab:
        die("the drafter's words are not distinct tokens of the vocabulary")
    s = np.full(vocab, -1, "<i4")
    s[words] = np.arange(len(words))
    return s


def matrix(raw: np.ndarray, shape: list[int], fmt: str) -> tuple[bytes, str, float | None]:
    """A BF16 matrix's bytes as stored, its type, and an NVFP4 matrix's scale."""
    if fmt == "bf16":
        return raw.tobytes(), "BF16", None
    if shape[0] % 128 or shape[1] % 64:
        die(f"a matrix of {shape[0]} x {shape[1]} is not whole NVFP4 tiles")
    codes, sc, s = checkpoint_experts.nvfp4_quantize((raw.astype(np.uint32) << np.uint32(16)).view(np.float32).reshape(shape))
    return codes.tobytes() + Q35.nvfp4_scale_tiles(sc).tobytes(), "NVFP4_PLANES", float(np.float32(s))


def attach(pack: pathlib.Path, folder: pathlib.Path, fmt: str, undo: str) -> None:
    m = ModelFile(str(pack))
    meta = json.loads(m.read("meta"))
    if meta.get("arch") != "dory2":
        die(f"{pack} is not a dory2 pack")
    if SECTION in m.names():
        die(f"{pack} has a drafter already")
    cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    kv = meta["gguf_kv"]
    if cfg.get("model_type") != "dory2_block_draft" or cfg["hidden_size"] != kv["dory2.embedding_length"] or cfg["vocab_size"] != kv["dory2.vocab_size"]:
        die(f"{folder}: config.json is not a drafter for this model")
    src = folder / "model.safetensors"
    head, base = read_header(src)
    want = [f"layers.{l}.{n}" for l in range(cfg["layers"]) for n in LAYER] + list(SHARED)
    if missing := [n for n in want if n not in head]:
        die(f"{src} lacks {', '.join(missing[:6])}")
    data, tens = np.memmap(src, np.uint8, "r"), {}
    with tempfile.NamedTemporaryFile(dir=pack.parent, prefix=".draft-", suffix=".bin", delete=False) as f:
        try:
            def put(name, blob, kind, shape):
                f.write(b"\0" * (-f.tell() % 256))
                tens["draft." + name] = {"type": kind, "type_id": TYPE_ID[kind], "shape": shape[::-1], "bytes": len(blob), "offset": f.tell()}
                f.write(blob)
            for n in want:
                t = head[n]
                raw = np.asarray(data[base + t["data_offsets"][0]:base + t["data_offsets"][1]])
                if n == "words":
                    s = slots(raw.view("<i4"), cfg["vocab_size"])
                    put("slot", s.tobytes(), "I32", [len(s)])
                elif t["dtype"] == "F32":
                    put(n, raw.tobytes(), "F32", [raw.size // 4])
                else:
                    blob, kind, scale = matrix(raw.view("<u2"), t["shape"], "nvfp4" if n.endswith(("gate", "up")) else fmt)
                    put(n + ".weight", blob, kind, t["shape"])
                    if scale is not None:
                        put(n + ".scale", np.float32(scale).tobytes(), "F32", [1])
            f.close()
            meta[SECTION] = {"section": SECTION, "format": fmt, **{k: v for k, v in cfg.items() if k != "model_type"}, "tensors": tens}
            append_section(str(pack), SECTION, f.name, json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"), undo)
        except (ValueError, FileExistsError) as e:
            die(str(e))
        finally:
            f.close()
            pathlib.Path(f.name).unlink(missing_ok=True)
    m = ModelFile(str(pack))
    if not m.verify(SECTION) or not m.verify("meta"):
        die(f"{pack}: the new sections do not read back as written; --undo {undo} puts the file back")
    print(f"done: {pack}, a drafter of {m.section(SECTION)[1] / (1 << 20):.0f} MiB")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--into", type=pathlib.Path, required=True)
    p.add_argument("--drafter", type=pathlib.Path)
    p.add_argument("--undo-dir")
    p.add_argument("--undo")
    p.add_argument("--format", choices=("nvfp4", "bf16"), default="nvfp4")
    a = p.parse_args()
    if a.undo:
        undo_append(str(a.into), a.undo)
        print(f"done: {a.into} as it was")
    elif a.drafter and a.undo_dir:
        attach(a.into, a.drafter, a.format, a.undo_dir)
    else:
        p.error("--drafter and --undo-dir, or --undo")


if __name__ == "__main__":
    main()

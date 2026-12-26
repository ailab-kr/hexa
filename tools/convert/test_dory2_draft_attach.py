"""tools/convert/dory2_draft_attach.py: a mini drafter joins a mini dory2 pack; what the section holds, the undo, the refusals."""
import json
import pathlib
import struct
import sys
import tempfile
import unittest

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import dory2_draft_attach as A  # noqa: E402
from model_file import ModelFile, ModelWriter  # noqa: E402

VOCAB, HIDDEN = 300, 64
VECTORS = ("attn_norm", "ffn_norm", "q_norm", "k_norm", "ctx_norm", "step_norm", "out_norm", "mask")
WORDS = np.array([5, 299, 0, 17], "<i4")


class Dory2DraftAttachTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = pathlib.Path(self.tmp.name)
        self.pack = self.dir / "p.basalt"
        w = ModelWriter(str(self.pack))
        w.add_bytes("gguf", b"g" * 1000)
        w.add_bytes("meta", json.dumps({"arch": "dory2", "gguf_kv": {"dory2.embedding_length": HIDDEN, "dory2.vocab_size": VOCAB}, "tensors": {}}).encode())
        w.close()
        self.names = [f"layers.0.{n}" for n in A.LAYER] + list(A.SHARED)
        self.write(self.names, WORDS)

    def write(self, names, words):
        rng, head, data = np.random.default_rng(3), {}, b""
        for n in names:
            if n == "words":
                kind, x = "I32", words
            elif n.endswith(VECTORS):
                kind, x = "F32", rng.standard_normal(8).astype("<f4")
            else:
                kind, x = "BF16", (rng.standard_normal((128, 64)).astype("<f4").view("<u4") >> 16).astype("<u2")
            raw = x.tobytes()
            head[n] = {"dtype": kind, "shape": list(x.shape), "data_offsets": [len(data), len(data) + len(raw)]}
            data += raw
        h = json.dumps(head).encode()
        folder = self.dir / "drafter"
        folder.mkdir(exist_ok=True)
        (folder / "model.safetensors").write_bytes(struct.pack("<Q", len(h)) + h + data)
        (folder / "config.json").write_text(json.dumps({"model_type": "dory2_block_draft", "hidden_size": HIDDEN, "vocab_size": VOCAB, "layers": 1, "words": len(words)}))

    def attach(self, undo="undo"):
        A.attach(self.pack, self.dir / "drafter", str(self.dir / undo))

    def test_the_section_holds_every_tensor_and_the_undo_gives_the_pack_back(self):
        before = self.pack.read_bytes()
        self.attach()
        m = ModelFile(str(self.pack))
        self.assertTrue(m.verify("draft"))
        self.assertEqual(m.read("gguf"), b"g" * 1000)
        rec, sec = json.loads(m.read("meta"))["draft"], m.read("draft")
        self.assertEqual((rec["layers"], rec["words"]), (1, len(WORDS)))
        t = rec["tensors"]["draft.slot"]
        slot = np.frombuffer(sec[t["offset"]:t["offset"] + t["bytes"]], "<i4")
        self.assertEqual([slot[w] for w in WORDS], [0, 1, 2, 3])
        self.assertEqual(int((slot >= 0).sum()), len(WORDS))
        q = rec["tensors"]["draft.layers.0.q.weight"]
        self.assertEqual((q["type"], q["shape"]), ("NVFP4_PLANES", [64, 128]))
        self.assertIn("draft.layers.0.q.scale", rec["tensors"])
        A.undo_append(str(self.pack), str(self.dir / "undo"))
        self.assertEqual(self.pack.read_bytes(), before)

    def test_a_second_drafter_a_missing_tensor_and_repeated_words_are_refused(self):
        self.write(self.names[1:], WORDS)
        with self.assertRaises(SystemExit):
            self.attach()
        self.write(self.names, np.array([5, 5], "<i4"))
        with self.assertRaises(SystemExit):
            self.attach()
        self.write(self.names, WORDS)
        self.attach()
        with self.assertRaises(SystemExit):
            self.attach("undo2")


if __name__ == "__main__":
    unittest.main()

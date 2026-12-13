"""Export Qwen4-35B BF16 answer-path scores on a single GPU, loading one layer at a time."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

from tools.quality_suite.slice_paths import EOS, inputs


def load_streamed(directory):
    import torch
    from accelerate import init_empty_weights
    from safetensors import safe_open
    from transformers import AutoConfig
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForCausalLM

    index = directory / "model.safetensors.index.json"
    files = json.loads(index.read_text(encoding="utf8"))["weight_map"]
    config = AutoConfig.from_pretrained(directory, local_files_only=True).text_config
    config._attn_implementation = "eager"
    config._experts_implementation = "eager"

    # Keep real rotary buffers. Creating the 40 GB n-gram table on CPU even
    # transiently can exhaust system memory before Accelerate moves it to meta.
    original = torch.nn.Embedding.__init__

    def meta_embedding(module, *args, **kwargs):
        kwargs["device"] = "meta"
        original(module, *args, **kwargs)

    with init_empty_weights(), patch.object(torch.nn.Embedding, "__init__", meta_embedding):
        model = Qwen4MoeForCausalLM(config).eval()

    embedding = model.model.layers[1].ple.ple_embedding.ngram_embedding
    prefix = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_"
    shards = sum(name.startswith(prefix) for name in files)
    if not shards or embedding.num_embeddings % shards:
        raise ValueError("expected equally sized Qwen4-35B n-gram shards")
    length = embedding.num_embeddings // shards

    def tensor(name):
        with safe_open(directory / files[name], framework="pt", device="cpu") as weights:
            return weights.get_tensor(name)

    def lookup(ids):
        # The reference conversion concatenates shards in numeric order along dim 0.
        output = torch.empty((*ids.shape, embedding.embedding_dim), device=ids.device)
        partition = ids // length
        for shard in partition.unique().tolist():
            table = tensor(f"{prefix}{shard}.weight")
            if table.shape != (length, embedding.embedding_dim) or table.dtype != torch.bfloat16:
                raise ValueError("unexpected n-gram table geometry or precision")
            mask = partition == shard
            output[mask] = table[(ids[mask] % length).cpu()].to(ids.device)
        return output

    embedding.forward = lookup

    def load(name):
        def before(module, args):
            state = {}
            for key, parameter in module.named_parameters():
                if parameter is embedding.weight:
                    continue
                path = (name + "." + key).replace("model.", "model.language_model.", 1)
                state[key] = tensor(path).cuda()
            module.load_state_dict(state, assign=True, strict=False)
        return before

    def release(module, args, result):
        for child in module.modules():
            for key, weight in child.named_parameters(recurse=False):
                empty = torch.empty_like(weight, device="meta")
                setattr(child, key, torch.nn.Parameter(empty, requires_grad=False))

    for module in model.modules():
        for name, buffer in module.named_buffers(recurse=False):
            setattr(module, name, buffer.cuda())
    blocks = {"model.embed_tokens", "model.hyper_connection_mixer", "lm_head"}
    blocks.update(f"model.layers.{i}" for i in range(config.num_hidden_layers))
    for name in sorted(blocks):
        module = model.get_submodule(name)
        module.register_forward_pre_hook(load(name))
        module.register_forward_hook(release)
    return model


def score(model, rows):
    import torch

    # Right padding follows every scored position. The causal model cannot see it.
    sequences = [row["ids"] + row["answer"] for row in rows]
    length = max(map(len, sequences))
    padded = torch.tensor([seq + [0] * (length - len(seq)) for seq in sequences], device="cuda")
    hidden = model.model(input_ids=padded, use_cache=False).last_hidden_state
    positions = [(i, j) for i, row in enumerate(rows)
                 for j in range(len(row["ids"]) - 1, len(sequences[i]))]
    selected = hidden[tuple(torch.tensor(axis, device="cuda") for axis in zip(*positions))]
    logits = model.lm_head(selected).float().log_softmax(-1)
    values, ids = logits.topk(8)
    labels = [target for row in rows for target in row["answer"] + [EOS]]
    target_lp = logits[torch.arange(len(labels)), labels].tolist()
    predictions = iter(zip(labels, target_lp, ids.tolist(), values.tolist(), strict=True))
    for row in rows:
        row["scores"] = []
        for _ in range(len(row["answer"]) + 1):
            target, lp, top, logp = next(predictions)
            row["scores"].append(dict(target=target, lp=lp, top=top, logp=logp))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--pack", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a fresh reference path")
    rows = list(inputs(args.pack))
    import torch

    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        model = load_streamed(args.checkpoint)
        with torch.inference_mode():
            score(model, rows)
    finally:
        torch.set_default_dtype(previous)
    with args.output.open("x", encoding="utf8") as out:
        json.dump(rows, out, allow_nan=False)


if __name__ == "__main__":
    main()

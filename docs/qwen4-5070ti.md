# Qwen4-35B-A3B on one or two RTX 5070 Ti cards

These optional configurations target the NVFP4 pack and short Python output questions.
All use four slots, an 8,192-token context, int8 KV, low reasoning and the same frozen
[code ranking](configuration/qwen4-35b-code.prof). Keep the ranking under
`docs/configuration/` in the working directory. Copy the chosen JSON next to
`Qwen4-35B-A3B-NVFP4.basalt` in `models/`. Start one server at a time from the repository root.

| Hardware | Configuration | What it does |
| --- | --- | --- |
| One card | [1x](configuration/qwen4-35b-5070ti-1x.json) | Runs DFlash2 on GPU 0 with the model's automatic VRAM reserve |
| Two cards, try first | [2x peer](configuration/qwen4-35b-5070ti-2x-peer.json) | GPU 0 runs all layers and DFlash2. GPU 1 computes additional experts and can help with long prompt reads |
| Two cards, alternative | [2x split](configuration/qwen4-35b-5070ti-2x-split.json) | Divides layers and KV across GPUs by available memory and uses MTP because DFlash2 cannot run across a layer split |

```sh
bin/basalt serve --config models/qwen4-35b-5070ti-1x.json
# Or, with two cards visible to CUDA, choose one of these
bin/basalt serve --config models/qwen4-35b-5070ti-2x-peer.json
bin/basalt serve --config models/qwen4-35b-5070ti-2x-split.json
```

Use alias `qwen4-code`. Check device numbering with `nvidia-smi -L`. The two-card
files explicitly require devices 0 and 1. If GPU 0 drives a busy display, also measure
`"gpu": "1,0"` to put the other card first. On both cards the working set depends on other
processes. Leave shares unset so placement can account for available VRAM. The split
configuration retains reproducibility, which disables the second pipeline chain.
See [GPU configuration](configuration/gpus.md) for details.

## Memory budget

The 1x file removes the 2,300 MiB reservation of the [fast code preset](qwen4-code-speed.md)
and selects GPU 0 explicitly. The engine reserved 700 MiB on the tested WSL2 host.
On a busy GPU, if VRAM pressure causes paging or unstable latency, switch back to the
fast code preset. The actual slot count can change across starts.

On the local pack, 40 layers × 256 experts give 10,240 entries. Each 1,769,488-byte
NVFP4 expert uses 1,769,728 bytes after alignment. With 5,952 entries on GPU 0, the
remaining 4,288 need about 7.07 GiB on GPU 1 for expert slots alone. Add other
allocations and runtime reserves separately. Check the startup log for actual unique
coverage and copies. Never add copies to the unique resident count.

**Two-card validation is pending hardware.** The host test `qwen4exp_peer_deal_test`
checks unique coverage with one byte too little, exact capacity and one extra slot at
both 4,992 and 5,952 primary entries. The split budget test checks allocation accounting.
These tests cannot measure transfers, GPU execution or answer quality on a second card.
For a fair comparison with peer mode, measure split against a one-card MTP control too.
Use the same model, context, clients and prompt order. Record each card's power limit
and verify the actual placement after every restart.

## Repeating the single-card check

Use the [code timing procedure](qwen4-code-speed.md) with the fast coding preset as A and
the 1x preset as B. Keep the same engine revision. Leave automatic placement on for both
because the placement policy is the change being measured. Keep the ranking fixed.
Restart in A, B, B, A order. For each start, warm up once and run the low-effort slice
pass twice, followed by the mixed check at offset 24. Use new report names each time.

For a separate check, start a fresh server for each configuration and run

```sh
uv run --locked python -m tools.evaluate_exact --port 8080 --model qwen4-code --strict --offset 30 --count 6 --effort low --max-output-tokens 1024 --report fresh.json
uv run --locked python -m tools.evaluate_load --port 8080 --model qwen4-code --workers 4 --requests 40 --rows 128 --example --report load.json
```

One RTX 5070 Ti 16 GB at a 300 W limit, WSL2, driver 621.12, CUDA 13.3, native engine
built from `fabae35f` (unchanged in `cb892d55`). The first four totals were 27.964,
24.501, 28.770 and 27.602 seconds. A host test suite ran concurrently with the second B
run. We discarded the entire timing series and repeated all four starts without that load.

| Order | GPU slots | Mean request hit rate | Generated tokens | Wall seconds | Exact |
| --- | ---: | ---: | ---: | ---: | ---: |
| A1 | 4992 | 93.98% | 4195 | 27.299 | 168/168 |
| B1 | 5952 | 97.51% | 4228 | 25.625 | 168/168 |
| B2 | 5952 | 97.51% | 4228 | 24.364 | 168/168 |
| A2 | 4992 | 93.98% | 4195 | 27.318 | 168/168 |

The two reductions were 6.1% and 10.8%, or 8.5% pooled. Each run has 120 unique
questions and 48 repeats. Placement affected generation length. Scores cover final
answers only. These are warmed serial application measurements on one GPU.

Separate checks scored 72/72 on both presets. The example-assisted streaming test
scored 40/40 on both. Its single runs took 7.08 seconds on A and 6.16 seconds on B.
The four longer prompts had a median of 1,854 input tokens. This does not establish
full-context capacity or general coding accuracy.

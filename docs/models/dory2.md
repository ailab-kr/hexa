# Dory 2.0 4B

[한국어](dory2.ko.md)

NVIDIA's Nemotron-Labs Dory 2.0 4B (OpenMDW-1.1, text only): a small dense model that runs its middle layers several times
for each token. It needs little memory and does well at tools, code, extraction from long documents and mathematics. NVIDIA
lists English as its only supported language; read [Korean](#korean) before using it for Korean writing.

## Set up

1. Build Hexa ([building](../building.md)) and make the Python environment.

   ```sh
   git clone https://github.com/ailab-kr/hexa.git
   cd hexa
   cmake --workflow --preset release
   uv sync --locked
   ```

2. Download NVIDIA's two releases (3.5 GB and 8.2 GB, no account needed) and make the pack from them. The pack takes the
   4-bit matrices from the first and rounds the 8-bit ones once from the second, which can be deleted afterwards.

   ```sh
   uvx --from huggingface_hub hf download nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4 --local-dir dory2-nvfp4
   uvx --from huggingface_hub hf download nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf --local-dir dory2-bf16
   mkdir -p models
   uv run --locked python tools/convert/convert.py --checkpoint dory2-nvfp4 --gguf dory2-bf16/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf --out models/Dory-2.0-4B-NVFP4.basalt
   ```

3. Serve it.

   ```sh
   bin/basalt serve --model models/Dory-2.0-4B-NVFP4.basalt --max-context 65536 --reasoning-effort low --host 127.0.0.1 --port 8080
   ```

On Windows use `.\bin\basalt.exe` and create `models` with `mkdir models`.

## Settings

| Setting | Values | Notes |
| --- | --- | --- |
| `--loops` | 1 to 4, default 2 | How often the middle layers run for each token. NVIDIA recommends 2 to start with. |
| `--reasoning-effort` | `high` (default), `low`, `none` | `low` asks for the model's short thinking. `none` is quick and much less accurate. |
| `--max-context` | up to 262,144 | Allocated whole at the start. |
| `--kv` | `int8` (default), `fp16` | |
| `--spec` | 0 to 7; default 7 with a [block drafter](#block-drafter), else 3, 4 past two loops, 0 at one loop | Without a block drafter the model drafts with one loop and checks with all of them. |
| `--max-running` | 1 to 8 | Each slot holds a whole context. Slots take turns; their windows are not batched. |

NVIDIA recommends temperature 1.0 and top-p 0.95, which the pack sets. For tools and extraction, a request may set
temperature 0.

## Memory

What the card holds after a first request, two loops and the int8 cache (the whole card, an idle desktop's 0.3 GiB included):

| `--max-context` | Memory |
| ---: | ---: |
| 16,384 | 4.0 GiB |
| 65,536 | 4.9 GiB |
| 262,144 | 8.3 GiB |

One loop takes 0.5 GiB less at 65,536 tokens. It was measured on a 16 GB card; an 8 GB card has not been tried.

The embedding table (0.75 GiB) stays in page-locked host memory.

## Measurements

One RTX 5070 Ti at 300 W, two loops, a 65,536-token context, `low` effort, temperature 0, one request at a time.

| Task | Right | Seconds each |
| --- | ---: | ---: |
| Tool tasks of several steps, in Korean | 24 of 24 | 3.3 |
| Questions on Korean documents of 7,400 to 51,600 tokens | 24 of 24 | 4.2 |
| HumanEval 100 to 163 | 60 of 64 | 5.3 |

Prompts are read at 2,400 to 2,900 tokens/s and replies written at about 140 to 200 tokens/s, both slower with a longer context.
These are small sets that show the port works; they do not rank models.

## Block drafter

A pack may hold a small second network (98 MiB) that drafts up to six tokens in one pass. The engine uses it when it is
there. The target still checks every draft, so greedy output does not change. No drafter is published yet; one is added to a
pack, or taken out again, with

   ```sh
   uv run --locked python tools/convert/dory2_draft_attach.py --into models/Dory-2.0-4B-NVFP4.basalt --drafter DIR --undo-dir undo
   uv run --locked python tools/convert/dory2_draft_attach.py --into models/Dory-2.0-4B-NVFP4.basalt --undo undo
   ```

Measured on the same RTX 5070 Ti, two loops, `low` effort: six short questions went from 215 to 287 tokens/s, and 206 tasks
(tools, SQL, bug fixes, extraction, reasoning, long documents) took 1.36 times less time at temperature 0 and 1.37 at 0.3.
All 206 replies were the same text with and without it, at 0.3 with the same seed. It adds about 0.2 GiB on the card.

## Korean

Dory mixes English, Chinese and Japanese words into Korean text. BF16 weights do the same, so it is not a matter of
precision. `--script-filter only-ko` (or `"script_filter": "only-ko"` in a request) keeps other scripts and Latin letters out of
the answer when the question is in Korean alone; a question with Latin letters in it is answered freely. Leave it off for
questions about other languages. Wording can stay unnatural, and Dory knows less about Korea than larger models: prefer
another model for text people will read.

## What does not run

One card only; no images. `basalt-bench --quality` has no BF16 reference for this model yet.

## How it works

The code is in `src/models/dory2`. Of 52 layers the first 14 run once, the next 24 run K times and the last 14 once. The first
block's rows enter every loop again, and each loop has gains, shifts and gates of its own, which the pack holds as tables for
K = 1 to 4. A layer mixes tokens with a gated delta product (a recurrent state), with attention without rotary positions, or
is a squared-ReLU MLP.

- **Drafts** without a block drafter: one loop over the caches of the last loop. A draft writes its rows there and the check writes each of them
  again, so drafts keep no memory of their own.
- **Block drafter:** four layers of attention over the target's last 1,024 head rows and a SwiGLU, then a small step from each
  drafted token to the next.
- **Windows:** the recurrent state after each of a window's rows stays, so refused drafts are cut off by starting the next
  window at an earlier state.
- **Prompts:** chunks of 256 tokens. A prompt read in parts gives the same bits as one read whole. Checkpoints near the end
  of a long message let another question about the same document go on from there.

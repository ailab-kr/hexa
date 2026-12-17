# Korean prose in QuantumAI on one RTX 5070 Ti

Use [384K Chat](qwen4-5070ti.md#korean-chat-on-one-card) for general use,
including mixed-language work and frequent switching between short chats.
For Korean writing, [384K Prose](configuration/qwen4-35b-5070ti-384k-prose.json)
adds the [auto-ko filter](multilingual.md#reduce-stray-latin-words-in-korean-prose).
It reduces stray Latin words while keeping acronyms such as TV and SNS.
Keep `auto` for translation, code or exact spelling of foreign names.

The preset also [caps thinking at 96 tokens](qwen4-short-ko.md) on short
Korean questions for faster first text and delivery. The measurements on
this page predate the cap. Add `--short-ko-budget-tokens 0` to repeat them.

On WSL2, [compare model file locations](qwen4-wsl-storage.md) across
server restarts before choosing where to store the pack.

On a 24-core Core Ultra 7 270K Plus, [compare 12 and 20 CPU workers](qwen4-prose-workers.md)
for single-request generation and visible delivery.

See [the greedy output head measurements](qwen4-greedy-head.md) for
44 Korean conversations and a separate server replay.

## Setup

Use the same model, ranking, draft vocabulary and QuantumAI connection
as [384K Chat](qwen4-5070ti.md#korean-chat-on-one-card). Check
[the startup budget](fast-replay.md#reproduce-a-startup-memory-budget)
on several starts. This preset requires at least 640 MiB. A smaller budget
stops startup. Use 384K Chat with just `"script-filter": "auto-ko"` in its
model entry if you cannot guarantee that much space. This fallback leaves
the cache settings automatic and can give different results.

```sh
cp docs/configuration/qwen4-35b-5070ti-384k-prose.json models/
bin/basalt serve --config models/qwen4-35b-5070ti-384k-prose.json
```

Compared with 384K Chat, the preset changes five settings.

| Setting | Chat | Prose | Effect |
| --- | --- | --- | --- |
| `script-filter` | `auto` | `auto-ko` | Soft redraw for Latin word pieces in a Hangul reply after thinking |
| `short-ko-budget-tokens` | 0 | 96 | Limit thinking on [short Korean questions](configuration/sampling.md#short-korean-chat) at low effort |
| `conversation-cache-min-tokens` | 256 | 8192 | Skip parking short conversations. Returning to one may require reading it again |
| `kv_replay_mib` in `engine.exp` | automatic | 640 | Pin the starting memory budget before deducting the reserve |
| `vram-reserve-mib` | 480 | 416 | Leave 224 MiB in the plan after the reserve, with less spare VRAM for other work |

The 8,192 threshold controls caching for suspended conversations. Both
presets keep the 393,216-token context limit, INT8 KV, 6,694 initial expert
slots, DFlash2 spec 8, low reasoning, temperature 0 and seed 97.

## Controlled replay

We used one 16 GB RTX 5070 Ti at 300 W, WSL2, CUDA 13.3, driver 621.12,
Qwen4-35B-A3B NVFP4, QuantumAI backend `e7b36f8` and Codex 0.177.3.
Both policies ran on the same Hexa binary built from `4adff65e` with
the `ec93ea0d` filter changes before comment and access cleanup.
Executable SHA-256 was `9b706b6988a1e277afb5114038d934a6aa0d01b6a219cf6a838b15cfd19ea053`.

We set the same 640 MiB budget and 416 MiB reserve in both policies.
Control used Chat with these two changes. Fast used Prose. All other
overrides were local paths, port and alias. The app used the
[same instructions, order and scoring](qwen4-korean-replay.md#validation-in-quantumai)
on each fresh server. We measured local WebSocket turns from submission
through completion, excluding the browser and network tunnel.

Each run first retrieved three values from 392,679 uncached input tokens
through the app's Responses relay. The expert cache shrank to 4,106 slots.
The subsequent 20 Korean chats used separate read-only threads. Their
rates describe short conversations following a long document. They exclude
the document, 79 controls and the eight-chapter story.

| Run | Retrieval (s) | Generated (tok/s) | Delivered (tok/s) | First text (ms) | Acceptance (%) | Flags /20 | Original /60 | Corrected /60 | Mixed /15 | Shortest chapter |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PinControl1 | 28.15 | 226.09 | 126.74 | 694.8 | 53.78 | 9 | 57 | 60 | 15 | 440 |
| PinFast1 | 28.10 | 226.62 | 128.85 | 642.7 | 53.97 | 0 | 57 | 60 | 15 | 459 |
| PinFast2 | 27.97 | 225.88 | 128.56 | 642.3 | 53.97 | 0 | 57 | 60 | 15 | 459 |
| PinControl2 | 28.04 | 225.97 | 126.53 | 697.4 | 53.78 | 9 | 57 | 60 | 15 | 440 |

The [per-turn data](qwen4-384k-prose.tsv) use the
[Chat columns and exact scoring sets](qwen4-korean-replay.md#validation-in-quantumai).
Generated tokens/s divide all output tokens including reasoning by decode
time. Delivered tokens/s divide retokenized visible text by total turn time.
Pool token counts and times before division. First text is the median.
Acceptance is the percentage of proposed draft tokens accepted.
Flags count replies selected by the existing `tools.audit_answers` checker,
which exempts common abbreviations. The last column is the shortest chapter
in characters, excluding headings and the final marker.

Pooling the two starts for each policy, generation was 226.03 tokens/s
on Control and 226.25 on Prose. Delivery moved from 126.64 to 128.71
tokens/s (+1.6%). Median first text moved from 696.0 to 642.3 ms.
All 40 chats per policy completed. None reached both 250 generated and
150 delivered tokens/s. Reasoning accounted for 39.7% of generated tokens
on Prose. One slow turn (ID 97) used 1,227 reasoning tokens for 410
visible tokens. The small speed difference covers both filter and cache
changes. It does not isolate the effect of either one.

All four runs shared 100 normalized requests. All 79 control answers
matched across policies, including the same three original misses.
Within each pair all 100 final texts, generation and reasoning counts,
draft proposals and accepted draft counts matched. Both Prose stories
had eight chapters in order, a separate final marker and 2,110 visible
tokens. The text differs between policies. The guard changes decoding
and can change the substance of a sentence.

Nine of 20 distinct Control chats contained unexpected Latin words per
run. Prose had zero flagged chats and retained TV and SNS. The same
20 prompts ran twice, so these are 20 distinct cases. The filter cannot
guarantee language purity or preserve every intended foreign term.

## Why pin the budget

In a separate [automatic-budget run](qwen4-384k-prose-auto.tsv) with the
stock 480 MiB reserve, both Chat starts had 640 MiB available and both
candidate starts had 736 MiB. The cache retained 4,068 and 4,125 slots
respectively at the first long allocation. Chat delivered 133.87 tokens/s
and the candidate 128.74. The original exact scores were 58 and 57 out
of 60, with 60/60 corrected and 15/15 mixed for both. All eight chapters
fell short of 400 characters on Chat. All eight passed on the candidate.
The memory difference prevents attributing these differences to the filter.
All 100 output texts repeated within each pair. The last story request
trace in KFast2 was missing at shutdown, so only 99 input hashes per run
could be compared across all four starts.

The results cover one GPU, one order and a small set of repeated prompts.
The public tables support recalculation. Repeating the app run also requires
the local fixtures. The controls do not establish BF16 parity or the
factual accuracy of open-ended prose.

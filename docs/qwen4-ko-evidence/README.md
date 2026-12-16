# Korean generation on one RTX 5070 Ti

[한국어](README.ko.md) · 2026-12-16 · Qwen4-35B-A3B · 16 GB VRAM · 32 GB system RAM

Keep [384K Chat](../qwen4-5070ti.md#korean-chat-on-one-card) as the general recommendation.
The kernel changes saved at most 0.2% in paired engine replays. The faster draft
selector changed 11 of 12 outputs. Neither result supports changing the defaults.

## What reached the local app

Each run in [app.tsv](app.tsv) covers 12 previously seen and 32 held-out chats,
79 exact-answer controls and one eight-chapter story. Only the 44 chats count
toward the rates. All runs used NVFP4, INT8 KV, DFlash2 width 8, Korean draft
vocabulary, 6,694 expert slots, 20 workers, reproducible mode, seed 97 and temperature 0.

| Run | Change | Generated tokens/s | Visible tokens/s | Exact controls | Matching bodies |
|---|---|---:|---:|---:|---:|
| K330A | Reference | 251.19 | 148.12 | 76/79 | 124/124 |
| K330B | Expert kernel width 512 | 246.04 | 145.26 | 76/79 | 124/124 |
| K341B | Fixed INT8 geometry | 252.15 | 148.68 | 76/79 | 124/124 |

Filter by run and `kind` in `seen, held`. Divide total tokens by total decode
seconds for generation. For delivery, divide retokenized visible tokens by elapsed
seconds from turn submission to completion. Times are in ms. The reference generated
29,277 tokens including 10,930 reasoning tokens and delivered 18,285 visible tokens.
No reference chat reached 300 generated tokens/s. Remote transport and browser
rendering are outside the measurement. Runs were collected at different times,
with some concurrent CPU compilation. Use the engine replays below for paired results.

The 393,216-token limit was enabled for short chats. A separate uncached retrieval
check succeeded with 392,679 input tokens. Long-document reasoning remains unscored.
The story generated 2,331 tokens including reasoning, with all eight chapters in
order and the end marker present. Body matches compare against an earlier run.
Three controls added the Korean particle “로” after a name. Repeatability alone
does not establish factual accuracy.

## Two short explanations on the same PC

[Three public prompts](tasks.json) · [All 18 requests in execution order](demo.tsv)

| Configuration | Mean server tokens/s | First nonblank text, ms | Completion, s |
|---|---:|---:|---:|
| L · llama.cpp | 64.7 | 535.6 | 3.18 |
| H · Hexa | 220.2 | 101.5 | 1.06 |
| D · llama.cpp with DFlash2 | 33.6 | 534.3 | 5.88 |

Average each of `server_tps`, `first_ms` and `end_ms` over rainbow and ice,
twice each per configuration. The client timed from HTTP submission through stream
completion. Model loading and one warm-up per block were excluded. The separate
copy task reproduced all 182 characters in six runs. Each body hash uses the
concatenated UTF-8 content chunks. NA indicates an unavailable or inapplicable field.

- Windows with Ubuntu WSL2, Core Ultra 7 270K Plus, one request at a time.
  Context 8,192, output cap 384, seed 97, temperature 0, thinking disabled.
  Warm up with “안녕하세요. 한국의 수도 이름만 써 주세요.” before the three prompts.
- L and D used llama.cpp b13358 (08c00f2be), CUDA 13.5, MXFP4 MoE GGUF,
  Q8_0 KV, 12 threads, flash attention and automatic GPU placement. Free memory
  targets were 1,024 and 2,072 MiB respectively. D used a BF16 DFlash2 draft
  with up to seven proposals.
- H used Hexa ce26be9b, CUDA 13.3 Release sm_120, NVFP4, INT8 KV, auto-ko,
  Korean DFlash2 vocabulary, width 8, 6,694 expert slots and 20 workers.

The 3.40× ratio compares two configurations on two prompts. Quantization,
speculation, prefix reuse, CPU settings and server timing conventions differ.
Hexa returned 356 and 425 characters versus 298 and 348 for L. Explanation
quality was ungraded. On ice, H emitted identical text in 145 windows with
82 of 169 proposals accepted both times. Decode took 1,266.2 and 977.6 ms.
The source of that spread is unresolved.

## Kernel and draft experiments

[Engine replays](replay.tsv) preserve run order within each study. Each run
contains 12 single requests after one warm-up. Pool token counts and decode
times across repeats. The visible suffix here can include special tokens.
Use the app table for delivery. Experimental variants were local builds.

| Study | Run IDs in order | Pooled tokens/s | Decision |
|---|---|---|---|
| 330 · b5936a58 | A1 B1 B2 A2 | A 245.65, B 246.14 | Width 512 lost the second pair |
| 341 · 4d568189 | A1 B1 B2 A2 | A 246.31, B 246.56 | Fixed geometry gain too small |
| 341 | d0-run, d10-run | 241.37, 242.01 | Wider candidate pool at margins 0 and 1 changed 11 outputs each |
| 341 | R1 F1 F2 R2 | R 245.80, F 245.49 | Per-row waiting did not help |
| 350 | A1 J1 O1 A2 D1 O2 C1 | A 245.87, J 245.03, O 251.91, D 244.26, C 246.66 | Keep A |

In 350, J trained on first and consecutive hits, O on the first alone, and D on
verified positions. O repeated exactly but reduced the visible suffix from 5,281
to 4,702 tokens per run. C disabled substitutions and recovered all 12 reference
sequences. A separate diagnostic hit the length limit after repeating a Han
character 128 times with auto-ko. Count this as a quality failure.

In [341 offline scoring](shortlist.tsv), context scoring shortlisted 16 of 128
candidates. Of 438 newly covered Korean targets, 63 won selection while 53
previous hits were lost. In [350 diagnostics](misses.tsv), 1,308 of 2,420
verified first-proposal misses across two 16-request sets lacked the target in
the top 16. Reordering alone cannot recover those misses.

The 350 reference produced 7,776 tokens in 4,660 windows per run, about 1.67
tokens every 6.79 ms including all decode work. At that yield, 300 tokens/s
would require 5.56 ms per window. This is a budget, not a measured GPU limit.
Next, repeat identical sequences while tracing cache misses and CPU/GPU waits,
then measure consecutive accepted tokens per millisecond on unseen prompts.
Check exact answers, repetition, long replay and app delivery before promotion.

Relevant tests cover [expert rows](https://github.com/ailab-kr/hexa/commit/4d568189),
[INT8 verification](https://github.com/ailab-kr/hexa/commit/b122c40a) and
[conditional draft scores](https://github.com/ailab-kr/hexa/commit/ce26be9b).
The tables support recalculation. Private app inputs, experimental binaries and
weights are excluded, so only the public demo prompts are supplied for reruns.

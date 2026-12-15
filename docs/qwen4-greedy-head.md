# Exact greedy token selection on one RTX 5070 Ti

Hexa now reads the high six bits of each weight when screening the
248,320-row INT8 vocabulary for one to five tokens at a time. Windows
of six to eight tokens keep the original mixture of four and six bits. The
extra bits tighten the bounds and reduce exact dot products in the second
pass. This requires no model conversion or new setting. The draft model,
generated tokens and context limit stayed fixed in the paired tests.

See [follow-up experiments](qwen4-korean-followups.md) for corrections
in ongoing chats, draft agreement, long inputs and server overhead.

## QuantumAI on a local WebSocket

Across **44 Korean conversations** on Qwen4-35B-A3B NVFP4, generation
rose from 241.50 to 249.45 tokens/s and delivery from 142.85 to
147.29 tokens/s at 12 workers. With [20 CPU workers](qwen4-prose-workers.md)
on this host, rates reached 252.48 and 148.96. The latter configuration
cleared 250 generated and 150 delivered tokens/s in 15 of 88 turns
across two starts. No turn reached 300 generated tokens/s.

| Build and workers | Initial 12 | Next 16 | Final 16 | All 44 |
| --- | ---: | ---: | ---: | ---: |
| A, original, 12 | 236.4 / 137.2 | 239.6 / 140.7 | 247.0 / 148.9 | 241.5 / 142.9 |
| B, new screen, 12 | 244.6 / 141.7 | 247.4 / 145.0 | 254.9 / 153.5 | 249.4 / 147.3 |
| C, new screen, 20 | 247.6 / 143.3 | 250.6 / 146.8 | 257.8 / 155.1 | 252.5 / 149.0 |

Each cell gives generated / delivered tokens per second across two
starts. The first 12 chats were used for tuning. The next two sets
were added in stages. We had seen all three sets in a study of a
uniform six-bit screen before this confirmation run. The pooled
improvement from A to B over all 44 was 3.29% for generation and 3.11%
for delivery. Paired 95% bootstrap intervals across question IDs were
2.91 to 3.68% and 2.76 to 3.47% (10,000 samples, seed 97). These describe
variation across the questions on this machine.

| Start | Retrieval s | Generated/s | Delivered/s | Median first text ms |
| --- | ---: | ---: | ---: | ---: |
| GA1 | 27.59 | 241.52 | 142.90 | 703.90 |
| GB1 | 27.62 | 249.32 | 147.23 | 708.99 |
| GC1 | 27.52 | 252.92 | 149.20 | 704.49 |
| GC2 | 27.55 | 252.04 | 148.71 | 706.22 |
| GB2 | 27.58 | 249.57 | 147.36 | 714.24 |
| GA2 | 27.58 | 241.49 | 142.80 | 711.29 |

[App measurements](qwen4-head-app.tsv) follow the [worker test
protocol](qwen4-prose-workers.md#local-quantumai-results) with 16 more
questions (`fresh`) after `held`. Every start retrieved the expected
values from a separate 392,679-token uncached input. The chats measured
short prompts after that request. The app used local read-only threads.
The timing stops at WebSocket completion and excludes a remote tunnel
and browser rendering. Generation counts reasoning tokens (37.33% of
all generated tokens). Delivery counts retokenized final answers over
the entire wall time including input and reasoning.

All six starts had identical normalized requests and identical final
answers, token counts and draft statistics on all 124 tasks. Literal
control accuracy was 76/79 throughout. IDs 103, 150 and 156 contained
an extra Korean particle. One chat had four Han characters. The story
repeated with 2,331 generated tokens, eight ordered chapters of at least
323 characters each and the required ending. The measurements show
agreement on these tasks. Open-ended chat quality was not independently
graded. The public tables omit application context and text.

## A separate server replay

A local Responses client replayed the same 93 requests per fresh start
in A1, B1, B2, A2 order at 12 workers. It sent one control, the 12 initial
chats, 78 controls, a story and then the 392,679-token retrieval. The
request context and order differ from the live app. These 12 chats
spent 32.09% of generated tokens on reasoning. See the [turn
measurements](qwen4-head-kernel.tsv).

| Start | Generated/s | Delivered/s | ms/window | Median first text ms |
| --- | ---: | ---: | ---: | ---: |
| A1 | 234.768 | 151.546 | 7.1077 | 417.39 |
| B1 | 243.456 | 156.972 | 6.8541 | 415.17 |
| B2 | 242.857 | 156.702 | 6.8710 | 416.64 |
| A2 | 234.301 | 151.330 | 7.1219 | 418.11 |

Pooled generation rose from 234.53 to 243.16 tokens/s and delivery from
151.44 to 156.84. The paired 95% intervals for the differences were
+7.23 to +10.04 and +3.86 to +7.30 tokens/s. Each start had 7,776
generated tokens, 4,660 windows and 52.72% draft acceptance in the chat
portion. All 93 texts and counts matched, including a 4,477-token story.
The same chapter was short in both builds (284 of 300 characters).
Literal scores were 76/79 with misses on 103, 144 and 150. Retrieval
passed after all four restarts.

## Why more bits helped

On a six-bit tile of signed bytes q, the missing suffix of q + 128
is between zero and three. For four-bit tiles the maximum is 15. Summing
the negative and positive activations separately gives safe lower and upper bounds. An
exact prefix of 1,024 rows seeds the threshold. Every possible winner,
including a tie at the threshold, gets the exact INT8 dot product.
Only discarded rows can retain different bounds. The full head, K above
one and other vocabulary sizes keep their existing paths.

In paired CUPTI diagnostics on a preliminary all-six-bit screen over
77 windows, screening went from 374.0 to 448.4 microseconds per
window. Exact row work including the seed fell
from 347.0 to 8.3 microseconds. These are kernel durations from separate
instrumented runs. The speed claims above use uninstrumented runs.

[Microbenchmarks](qwen4-head-micro.tsv) use the median of 21 graph
replays at 248,320 rows. For two columns, the greedy pass took 602.8
and 603.2 microseconds on A, 465.8 and 465.1 on B. Minimum effective
weight bandwidth rose from about 529 to 821 GB/s. The minimum counts
the exact prefix and one screen read (1,280 or 1,536 bytes per remaining
row). It excludes scales, second reads and non-weight traffic.

The original all-six-bit experiment lost about 1.2% on the seeded
structured fixture. Its 966 windows included 866 at width eight.
In the Korean tests, 96.6% of 9,320 Korean replay windows had at most five
columns. We retained the cheaper mixed screen for wide windows and
reran all fixtures. This is a scheduling heuristic based on observed
workloads. More confident predictions can need fewer exact second reads.

[Seeded basalt-bench measurements](qwen4-head-bench.tsv) include times,
token counts, window counts and draft statistics in launch order.
For the structured fixture, A took 10.1004 and 10.1429 ms/window
(99.006 and 98.592 passes/s). B took 10.0932 and 10.0859 ms/window
(99.077 and 99.148 passes/s). We treat this as near parity. The
conversation and prose fixtures use temperature 0.6. Their sampled
paths do not establish a speed gain from the greedy screen. An earlier
unseeded run varied in length, so only the fixed-seed comparison is
used here.

## Reproduction

All measurements used one 16 GB RTX 5070 Ti at **300 W**, Core Ultra 7
270K Plus, WSL2 ext4, driver 621.12 and CUDA 13.3. Hexa revisions were
`8099443e` (runtime identical to `1314c2ae`) and `3cd43a7b`.
The executables had these SHA-256 digests.

- A `85340f2032bfc4d0ceed525ec3f8526296780d231a1547d52b1e870d19f3caf6`
- B and C `5c106b0be3cd6a38fc7dddafe9446a54c880503779c1031f0eb6f33bd8d072e2`

The app and replay used [384K Prose](qwen4-korean-prose.md#setup)
with local paths, port and alias. Both pinned 6,694 initial GPU expert
slots, the same expert profile, 640 MiB replay budget, 416 MiB reserve,
DFlash2 spec 8, INT8 KV, temperature 0, seed 97 and reproducible mode.
No experts were on SSD. The benchmark below uses its own fixture temperatures.

```sh
build/i8p_head_parity 248320 2
build/i8p_head_parity --bench
pack=models/Qwen4-35B-A3B-NVFP4.basalt
set -- --kv int8 --spec 8 --max-context 393216 --drafter dflash2 \
  --expert-cache 6694 --expert-profile docs/configuration/qwen4-35b-ko.prof \
  --draft-vocab docs/configuration/qwen4-35b-ko-dflash2.bin \
  --pool-workers 12 --adapt-swaps 64 --adapt-every 6 --prefill-cpu-share 0 \
  --reproducible --max-running 1 --exp request_tiers=1,cum_scale=1.10,kv_replay_mib=640 \
  --ram-reserve-mib 4096 --vram-reserve-mib 416 --prefill auto:16384
python3 tools/greedy_identity.py "$REF" "$NEW" --model "$pack" --tokens 300 -- "$@"
bin/basalt-bench --model "$pack" --engine "$ENGINE" --fixtures data/bench \
  -t conv,struct,prose --logs "$LOGDIR" --seed 97 -- "$@"
```

Use the previous and candidate executables for `REF` and `NEW`.
For each fixture run set `ENGINE` to the corresponding executable and
`LOGDIR` to a fresh directory. Greedy identity matched 900/900 tokens
across three prompts. The deployed-size randomized head test found zero
differing exact values or top-K failures. The new CPU double reference
checks all eight positions at every supported greedy width, including
repeated tied rows. Maximum absolute and relative errors of winning
logits were zero for both builds on the exactly representable test inputs.

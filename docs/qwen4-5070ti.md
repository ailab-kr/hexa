# Qwen4-35B-A3B on one or two RTX 5070 Ti cards

These optional configurations target the NVFP4 pack. Serial, general and all three
384K presets use one slot. The others use four. All use INT8 KV and low
reasoning. All 384K presets allow 393,216 tokens, general allows 12,288
and the others allow 8,192. Serial mixed, general, short and fixed 384K use
a [multilingual ranking](configuration/qwen4-35b-serial-mixed.prof).
384K Chat and 384K Prose use a [Korean chat ranking](configuration/qwen4-35b-ko.prof).
The remaining presets use a [code ranking](configuration/qwen4-35b-code.prof).
Keep the rankings under
`docs/configuration/` in the working directory. Copy the chosen JSON next to
`Qwen4-35B-A3B-NVFP4.basalt` in `models/`. Start one server at a time from the repository root.

| Hardware | Configuration | What it does |
| --- | --- | --- |
| One card | [1x](configuration/qwen4-35b-5070ti-1x.json) | Runs DFlash2 on GPU 0 with the model's automatic VRAM reserve |
| One card, one request | [Serial](#single-request-generation) | More GPU experts and eight CPU workers for sequential generation |
| One card, mixed prompts | [Serial mixed](#serial-generation-with-cuda-graphs) | One slot with a multilingual expert ranking |
| One card, longer outputs | [General](#general-generation-on-a-cpu-with-spare-cores) | One slot with 16 CPU expert workers |
| One card, short independent requests | [Short](#short-independent-requests) | One slot, skip parking conversations under 256 tokens |
| One card, Korean conversation | [384K Chat](#korean-chat-on-one-card) | One slot, adaptive experts and Korean draft vocabulary |
| One card, Korean writing | [384K Prose](qwen4-korean-prose.md) | Reduce Latin word intrusions with 640 MiB startup headroom |
| One card, long documents | [384K](#long-documents-on-one-card) | Fixed ranking and a 16,384-token prompt chunk limit |
| One card, independent tasks | [Batch](#optional-batch-preset-for-four-independent-requests) | Optimized for four concurrent requests with no conversation reuse |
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

## Throughput for independent tasks

On the same 300 W RTX 5070 Ti, use the existing 1x preset and up to four concurrent
clients for independent work. For one interactive conversation keep requests sequential.
The client-side concurrency setting changes neither the model nor the server configuration.

Using [timed exact checks](evaluation.md#measure-throughput-on-independent-exact-tasks),
we sent the same prompts first with one worker then four, restarted the server and
reversed the order. Each server received four warmup prompts at index 40. The slice
test used indices 0–11. The separate mixed test used indices 52–57 (omit `--code-only`,
set `--offset 52 --count 6`). We excluded an exploratory mixed set at offset 36 from
the comparison because four of its prompts overlapped warmup.

| Cases | Workers | Exact per run | Wall seconds (first / second) | Request p95 (first / second) |
| --- | ---: | ---: | ---: | ---: |
| Slice | 1 | 48/48 | 7.218 / 6.977 | 0.165 / 0.156 |
| Slice | 4 | 48/48 | 5.060 / 5.210 | 0.511 / 0.528 |
| Mixed | 1 | 72/72 | 10.626 / 10.455 | 0.175 / 0.167 |
| Mixed | 4 | 72/72 | 8.054 / 8.195 | 0.550 / 0.596 |

The p95 is per request, in seconds, within each invocation. Four workers improve
throughput by keeping multiple requests in flight. This increases the time a single
request spends waiting for its response. It does not accelerate a single generation.

### Serial screening

Four single starts on the 1x workload above (168 requests each, all exact) took
24.837 s with unchanged settings, 28.093 s with `prompt-cache=0`, 24.907 s with
`prefill-cpu-share=0.25` and 24.888 s with `max-running=1`. One slot allowed 6,579 resident
experts versus 5,952, but did not reduce wall time. Keep four slots for shared use.

### Single-request generation

Copy [the serial JSON](configuration/qwen4-35b-5070ti-serial.json) beside the same
NVFP4 pack. Start from the repository root.

```sh
bin/basalt serve --config models/qwen4-35b-5070ti-serial.json
```

This preset queues additional requests. It sets `max-running=1`,
`vram-reserve-mib=512` and `pool-workers=8`. Use 1x for concurrent conversations
or if display applications compete for VRAM. Check free memory and resident
expert counts at startup. CPU topology and available VRAM affect these results.

We used one RTX 5070 Ti (300 W, driver 621.12) and a Core Ultra 7 270K Plus
under WSL2. Both configurations ran the same native binary (source
`fabae35f`), model, code profile, int8 KV and low effort. The 1x server chose
23 CPU workers. Both servers received **one request at a time**.

Follow the [serial ABBA procedure](evaluation.md#measure-throughput-on-independent-exact-tasks).
Each row excludes warmup. The generation rate uses summed engine token counts
and generation times. Wall time includes prompt processing and client overhead.

| Start | Exact | Tokens | Decode seconds | Tokens/s | Wall seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1x A1 | 168/168 | 4294 | 11.2736 | 380.89 | 24.775 |
| Serial B1 | 168/168 | 4261 | 9.6777 | 440.29 | 23.868 |
| Serial B2 | 168/168 | 4261 | 9.7013 | 439.22 | 23.854 |
| 1x A2 | 168/168 | 4294 | 11.1529 | 385.01 | 24.619 |

Generation improved 15.60% and 14.08% in the two orders. Pooled speed rose
from 382.94 to 439.75 tokens/s (+14.84%). Total wall time fell 3.39%.
Final answers matched across configurations. Token counts differed, so this
does not establish identical reasoning or accuracy on arbitrary prompts.

In separate screening runs, one slot with the 512 MiB reserve delivered
408.11 tokens/s with automatic CPU workers, 433.26 with four and 437.99
with eight. All three generated 4,261 tokens. The worker setting accounts for
part of the gain. We did not isolate the cost of individual CPU synchronizations.

Two CUDA experiments stayed out of the preset. Parallel predecessor scoring
reduced the isolated DFlash2 selector time but did not speed up the full run.
Reusing the confidence values in that path gave 406.51 tokens/s versus 408.11
for the existing path. Reducing the NVFP4 gate/up pipeline from four stages
to two took 86.5 µs versus 85.3 and 85.8 µs at eight rows in the tile check.

After each run we also asked for the comma-separated Python output of
integers 1 through 100 and 101 through 200 in four languages without the
strict system instruction. The separate exact scores were 4/8 for 1x
and 6/8 for serial on both starts. All mismatches were extra Markdown
fences. The serial preset still added fences on both Spanish questions.
These eight questions are excluded from the speed comparison.

### Serial generation with CUDA Graphs

For short multilingual code, arithmetic and field lookups, copy
[serial-mixed](configuration/qwen4-35b-5070ti-serial-mixed.json) next to the pack
and keep [its ranking](configuration/qwen4-35b-serial-mixed.prof) in the repository.
It has the same one-slot limit, eight CPU workers and 512 MiB reserve as serial.

```sh
bin/basalt serve --config models/qwen4-35b-5070ti-serial-mixed.json
```

On this build **both** serial presets can reuse the DFlash2 CUDA graph for
a single slot. The existing graph path checks available memory and context
positions. Proposals with an explicit draw still use the solo bank.
Look for `captured batch draft graph (count=1` in the engine log.
The measured graph had 87 nodes. No driver clock or power override was used.

Use the [ABBA commands](evaluation.md#measure-throughput-on-independent-exact-tasks)
with `--beat-tps 480`. For A use the 3f3f512e serial setup (native source
fabae35f). For B use this build and serial-mixed. Switching JSON alone on the
new build does not recreate A. The same GPU, driver, CPU and pack were used
as in the preceding experiment.

| Start | Exact | Tokens | Decode seconds | Tokens/s | Wall seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| A1 | 168/168 | 4260 | 9.7169 | 438.41 | 24.044 |
| B1 | 168/168 | 4258 | 9.2090 | 462.37 | 23.093 |
| B2 | 168/168 | 4258 | 9.1207 | 466.85 | 22.943 |
| A2 | 168/168 | 4261 | 9.7026 | 439.16 | 23.846 |

Both comparisons improved (+5.47% and +6.31%) but **neither passed 480**.
Pooled generation rose from 438.79 to 464.60 tokens/s (+5.88%).
Wall time fell 3.87%. The automatic expert cache held 6,692 entries on
A1 and 6,695 on the other starts. Placement and token counts can change
with available memory. These figures measure the combined changes.

Two separate checks followed each timed run. The first repeated the eight
long-output tasks above. The second used `--code-form indices --offset 1024
--count 6` with the strict mixed settings.
Every start scored 6/8 on long answers (extra fences on both Spanish
prompts) and 72/72 on the additional mixed questions. No claims about
other languages, arbitrary workloads or BF16 parity follow from these checks.

#### Calibration and screening

The ranking only controls placement. A calibration build passed an empty
resident mask to `rank_learned_profile` in `serve/tier_profile.cpp` to sort
by accumulated routing counts before using the original code ranking to
break ties. The normal profile writer still prioritizes resident experts.
Using the same model settings, start from the code ranking with adaptive
placement, one slot, eight workers, 512 MiB VRAM reserve and 4096 MiB RAM
reserve. Set a fresh absolute `expert-profile-save` path, set
`expert-profile-save-every` to 0.1 and shut down cleanly after the strict
low-effort runs. Use code-only offset/count 640/1, 600/12, 612/12 and then
mixed 652/12. None of these 244 prompts appeared in the timed runs. They
share task templates, so these results are workload-specific. Reuse the
included file for comparisons as routing can vary between calibrations.

Single-start screens on the 168 prompts measured 440.99 tokens/s with
the previous serial setup, 446.17 with the new ranking alone and 449.54
with that ranking plus a wider NVFP4 gate/up stage. The isolated eight-row
tile test took 143.4 µs twice at the original shape and 145.4 and 141.2 µs
with the wider stage. The latter did not consistently improve performance.
The wider stage and an experimental smaller draft vocabulary are excluded.

### Stopping verification at a proposed end token

For a single slot, a greedy linear neural draft can include the end token
(EOS) before its last position. If the draft proposes EOS at position i,
the target still scores it in row i−1. A match ends the response. A mismatch
emits the target's correction and invalidates the remaining draft. Skipping
rows from i onward saves work in both cases. The draft cannot stop the request
on its own. Tree, lookup, grammar-constrained and sampled paths are unchanged.

Use serial-mixed throughout, with 675543d3 as A and the shortened windows
as B. Repeat the 168-question serial test above with four warmups per start.
Automatic placement yielded 6,694 expert slots on A and 6,695 on B.
The comparison includes that placement difference. All four runs generated 4,258 tokens each and scored 168/168.

| Run | Decode ms | Decode tokens/s | Wall seconds |
| --- | ---: | ---: | ---: |
| A1 | 9,251.0 | 460.27 | 23.046 |
| B1 | 8,837.2 | 481.83 | 22.612 |
| B2 | 8,868.1 | 480.15 | 22.716 |
| A2 | 9,205.2 | 462.56 | 23.084 |

Both B runs exceeded 480 tokens/s. Pooled decode rose from 461.42 to 480.99 tokens/s
(+4.24%). Total wall time for two runs fell from 46.13 to 45.33 seconds.
These rates measure short answers, with one request in flight. The mixed
72-question subset alone ran at 458.26 and 457.11 tokens/s on B. Longer answers
amortize the final window over more tokens.

All four runs also passed 72/72 separate index questions and 6/8 long
outputs. Both Spanish answers still included Markdown fences. One correct Japanese
response used 312 generated tokens on A and 322 on B.
Matching final answers on these tests does not imply identical internal
token sequences or parity with BF16.

#### Fixed expert count on different inputs

To check whether the speedup depended on placement, set `expert-cache` to
6,694 on both builds. Keep the four warmups and the same question types
but use offsets 2200 and 2212 for the two code sets and 2224 for the mixed
set. These inputs are separate from the 480 target suite. Score each set
with `tools.compare_serial_decode.validate` using its actual offset, count
and code-only flag. Each run produced 4,233 tokens and passed 168/168.

| Run | Decode ms | Decode tokens/s | Wall seconds |
| --- | ---: | ---: | ---: |
| A1 | 8,807.9 | 480.59 | 22.610 |
| B1 | 8,576.4 | 493.56 | 22.477 |
| B2 | 8,606.5 | 491.84 | 22.432 |
| A2 | 8,853.7 | 478.11 | 22.635 |

Pooled decode improved from 479.35 to 492.70 tokens/s (+2.79%).
Wall time fell from 45.24 to 44.91 seconds across both starts.
One control also exceeded 480. Compare paired runs on the same inputs
when evaluating the change.

### General generation on a CPU with spare cores

Try [general](configuration/qwen4-35b-5070ti-general.json) for one request at
a time on a host with enough CPU cores for 16 expert workers plus the host
thread. It keeps the serial mixed ranking, requests 6,694 GPU expert slots
and allows 12,288 tokens. Check the actual slot count in the log. More CPU
workers can compete with other applications. Keep the eight-worker preset
for short requests unless a local comparison supports switching.

```sh
bin/basalt serve --config models/qwen4-35b-5070ti-general.json
```

We measured the worker change alone with the same 12,288-token limit on
both sides. The host was a Core Ultra 7 270K Plus running WSL2 with one
RTX 5070 Ti 16 GB at 300 W, driver 621.12 and CUDA 13.3. The engine used
d9eb26ed and the benchmark used eb6b348b. Run four fresh processes from
the repository root with the same pack and fixtures.

```sh
for run in A1 B1 B2 A2; do
  workers=8
  if [ "${run#B}" != "$run" ]; then
    workers=16
  fi
  bin/basalt-bench --fixtures data/bench --model models/Qwen4-35B-A3B-NVFP4.basalt \
    --seed 164 --gpu 0 -t conv,struct,prose -o json --token-ids \
    --engine bin/basalt --logs "logs-$run" -- \
    --max-context 12288 --kv int8 --drafter dflash2 \
    --expert-profile docs/configuration/qwen4-35b-serial-mixed.prof \
    --expert-cache 6694 --pool-workers "$workers" --ram-reserve-mib 4096 \
    --vram-reserve-mib 512 --reproducible --adapt-swaps 0 --peer-adapt-swaps 0 \
    --prefill-cpu-share 0 --diag-tier-frozen > "$run.json" || exit 1
done
for run in B1 B2 A2; do
  python -m tools.compare_bench_tokens --check-work A1.json "$run.json" || exit 1
done
```

| Workers | Run order | Conversation | Structured | Prose | Pooled tokens/s |
| ---: | --- | ---: | ---: | ---: | ---: |
| 8 | A1, A2 | 156.14 | 389.10 | 115.07 | 268.55 |
| 16 | B1, B2 | 163.49 | 406.43 | 122.39 | 282.15 |

Overall decode rates in execution order were 267.40, 282.50, 281.79 and
269.72 tokens/s. Pooling divides total tokens by total decode seconds
(+5.1%). Structured generation accounts for 7,230 of 9,318 tokens per
run. All four runs matched on token IDs, finish reasons, draft counts
and expert hits. Hit rates were 69.8%, 82.9% and 54.7% respectively.
Only the CPU worker count changed. The gain applies to these fixtures
and this host. The comparison excludes loading and prefill, and identical
output at one seed cannot establish accuracy relative to BF16.

In a separate 300-request replay with no prompt reuse, the parsed general
preset matched all 10,016 output IDs and passed all 168 labeled questions.
Median time to first token increased from 69.0 to 80.3 ms, and total request
time rose from 35.82 to 39.10 seconds. That control used 8,192 tokens, eight
workers and a 256-token minimum for conversation caching. Several settings
differ here, so this comparison cannot isolate the cause of the delay.

An independent single-run check with eight workers raised the cumulative
draft threshold (`--exp cum_scale=1.25`). Conversation acceptance rose
from 65.0% to 70.5%, but windows with no proposals rose from 26 to 47
and tokens per window fell from 2.49 to 2.43. Overall throughput was
269.15 versus 269.20 tokens/s. Keep the default threshold and check
`draft_windows.windows_without_drafts` alongside acceptance.

#### Checking the structured answer

For the standard Qwen `data/bench/struct.ids` task, use the pack's matching
Hugging Face `tokenizer.json` and the Python `tokenizers` package. Pass
two separate seeded JSON reports with `--token-ids` and the same decode
tasks in the same order.

```sh
python -m tools.compare_bench_tokens A1.json B1.json \
  --qwen-struct-tokenizer path/to/tokenizer.json
```

The `struct` results grade both runs independently, even if they emit the
same wrong answer. Each repetition must stop with `<|im_end|>` and contain
only an array of 200 objects. The check enforces key order, JSON types,
the four-category cycle and the requested values. Duplicate keys fail.
The overall comparison still requires identical token IDs and finish reasons
on every task. Conversation and prose do not have answer keys here. Verify
the fixture and tokenizer separately because a report does not include
the prompt text.

#### Checking placement across requests

For a worker or kernel comparison, `--check-work` requires the same aggregate
expert hits, lookups, verification windows, drafts and acceptances per test,
including the suffix split. It needs complete `draft_windows` diagnostics.
Counts can match despite different execution order. When testing a new draft
policy, compare IDs and finish reasons without this option and report the
work changes separately.

Check each engine log after warmup. The requested expert count can stay
the same across runs while elastic KV changes the live count mid-request.

```sh
grep -E 'startup budget|the expert cache .* slots, in|decode expert cache hit rate' logs-*/engine.log
```

In a 16-worker repeat of the sequence above, the same experimental binary
started with either 640 or 704 MiB in the reproducible KV budget. Growing
KV from 4,096 to 8,184 cells took another 46 MiB. With 512 MiB reserved
and 112 MiB for graphs, only 16 MiB remained in the first run. The cache
shrank from 6,694 to 6,676 slots and stayed there when KV shrank. The
second run kept all 6,694 slots. Both produced the same 7,230 structured
tokens, but used 973 versus 972 verification windows. The following prose
outputs differed at token 29 and ended at 1,105 versus 1,200 tokens.
Do not compare the pooled rates across these two workloads.

A KV floor can move the tradeoff to startup. In two baseline runs with
`--kv-pool 8192`, the floor took 51 MiB and reduced the cache to 6,690 slots.
Both runs matched on 9,331 IDs and work counts, yet neither reproduced the
9,318-token reference. Compare against a saved reference as well as a repeat.

#### Worker split sensitivity

On the same Core Ultra 7 270K Plus and single RTX 5070 Ti at 300 W, we
screened a different CPU task split. Use the general generation command
above with the eb6b348b benchmark, a 480 MiB reserve and the seeds below.
A used the 7acaf54f engine with 16 workers. B used a local experiment on
that revision with 19 workers. For NVFP4 experts with 2,048 input and 512
intermediate dimensions, B set `gu_share` to 0.5 in
`ExpertPool::split_multi_batch` before computing the part counts. This
gives gate/up and down equal task budgets. The experiment kept the AVX2
default of eight tasks per thread. This split is experimental and is not
a preset. Both factors changed together.

```text
seed build tokens conv_ms struct_ms prose_ms tokens/s
164 A 9318 5325.8 17558.2 9700.4 285.97
164 B 9318 5222.5 17374.7 9569.5 289.68
164 B 9318 5242.9 17389.8 9575.3 289.31
164 A 9318 5631.3 17573.8 9770.8 282.57
164 A 9318 5319.4 17504.7 9794.4 285.67
164 B 9318 5230.5 17441.4 9570.7 289.00
164 B 9318 5259.5 17412.5 9710.8 287.75
164 A 9318 5302.3 17556.2 9743.4 285.81
173 A 9359 5411.4 17777.7 9567.7 285.71
173 B 9359 5282.4 17488.6 9328.1 291.57
173 B 9359 5303.2 17473.5 9325.0 291.54
173 A 9359 5338.8 17600.7 9471.2 288.76
207 A 9445 6750.6 17509.5 8125.6 291.64
207 B 9445 6707.7 17358.4 8030.0 294.27
207 B 9445 6724.7 17389.2 8051.5 293.64
207 A 9445 6786.1 17519.5 8143.0 291.08
```

Within each seed, all token IDs, finish reasons and work counts matched,
and the cache held 6,694 GPU slots after KV growth. Pooling the two blocks
on screening seed 164 gave 285.00 versus 288.93 tokens/s. The slowest A
conversation took 5,631 ms. The held-out seeds gave 287.23 versus 291.55
and 291.36 versus 293.96 tokens/s. Compare each B to its own A since
different seeds generated different numbers of tokens.

In a separate four-run ABBA replay of 300 short requests, elapsed times
were 39.119, 39.064, 39.196 and 39.214 seconds. Median time to first token
was 79.75, 80.11, 80.69 and 80.26 ms. All four runs matched 10,016 output
IDs and passed all 168 labeled questions. The small throughput gain did
not translate into consistently earlier first tokens.

#### CPU expert rows on AVX-VNNI

The AVX-VNNI and AVX-VNNI-INT8 NVFP4 kernels process one weight row at
a time for multiple tokens. They still decode each block once for all
tokens. This reduces register pressure without changing the reduction order.

On the host above, single-thread measurements with two tokens gave these
median microseconds per call over five A/B/B/A rounds of 120 calls per
sample. Bandwidth counts only packed weight bytes (36 per 64 values),
so it includes cache reuse. Gate/up reads two 512 by 2,048 matrices and
down reads one 2,048 by 512 matrix. All widths from one to eight matched
the previous output bit for bit. In `nvfp4_cpu_rows_test`, maximum absolute
and relative errors against double precision were 2.59e-6 and 1.26e-4
for gate/up and 3.32e-7 and 4.75e-4 for down.

| CPU path | Projection | Before us | After us | Before GB/s | After GB/s |
| --- | --- | ---: | ---: | ---: | ---: |
| AVX-VNNI | gate/up | 95.13 | 76.25 | 12.40 | 15.47 |
| AVX-VNNI | down | 49.04 | 37.20 | 12.03 | 15.86 |
| AVX-VNNI-INT8 | gate/up | 69.53 | 59.33 | 16.97 | 19.88 |
| AVX-VNNI-INT8 | down | 36.54 | 28.82 | 16.14 | 20.47 |

Repeat the general generation command above at 300 W with 16 workers
throughout, switching only `--engine`. A used d9eb26ed. B changed only
`src/kernels/cpu/nvfp4_avx2_rows.inc` (Git blob
`e93b53ca1d67177962aea2ca4615ef2adc76f8df`). The benchmark used eb6b348b.
The three rows per run follow the conversation, structured and prose order.

```text
run fixture tokens decode_ms windows ms/window passes/s tokens/s ID_SHA256_prefix
A1 conv 888 5323.4 356 14.9534 66.8746 166.811 01f53762c1ea
A1 struct 7230 17615.1 972 18.1225 55.1799 410.443 cb863e78f0fd
A1 prose 1200 9783.4 628 15.5787 64.1904 122.657 d98bf290d7d4
B1 conv 888 5297.4 356 14.8803 67.2028 167.629 01f53762c1ea
B1 struct 7230 17562.7 972 18.0686 55.3446 411.668 cb863e78f0fd
B1 prose 1200 9753.5 628 15.5311 64.3871 123.033 d98bf290d7d4
B2 conv 888 5326.4 356 14.9618 66.8369 166.717 01f53762c1ea
B2 struct 7230 17535.9 972 18.041 55.4291 412.297 cb863e78f0fd
B2 prose 1200 9711.3 628 15.4639 64.6669 123.567 d98bf290d7d4
A2 conv 888 5275.9 356 14.8199 67.4766 168.313 01f53762c1ea
A2 struct 7230 17567 972 18.073 55.331 411.567 cb863e78f0fd
A2 prose 1200 9706.1 628 15.4556 64.7016 123.634 d98bf290d7d4
```

Token hashes use little-endian signed 32-bit IDs. All 9,318 IDs, finish
reasons and expert hit counts matched across the four runs. Pooled decode
was 285.52 versus 285.88 tokens/s. Both candidate runs fall inside the
baseline range (284.76 to 286.28). The kernel savings are measurable in
isolation. This run does not establish an end-to-end speedup. A separate
300-request greedy replay matched all 10,016 IDs and passed all 168 labeled
questions on both builds.

#### Unsigned AVX-VNNI dot products

The AVX-VNNI path in 82aae3d6 adds 12 to each NVFP4 codebook value.
For each group of four Q8 activations it initializes the integer accumulator
to `-12 * sum(y)`. This cancels the offset exactly and lets every row reuse
the same correction. The signed AVX-VNNI-INT8 path keeps its original dispatch.

To isolate the unsigned path on the 270K Plus, the two **test builds** set
both local `vnni8` selectors in `src/kernels/cpu/nvfp4_avx2.cpp` to false.
A used the engine in 38237d58 and B used the row implementation in 82aae3d6.
Repeat the general generation command above with the eb6b348b benchmark,
16 workers throughout and a 480 MiB VRAM reserve. Keep the 6,694 GPU slots
through KV growth. The RTX 5070 Ti power limit was 300 W. The rate divides
9,318 tokens by the sum of the three decode times.

```text
block build conv_ms struct_ms prose_ms tokens/s
1 A 5276.4 17519.5 9702.5 286.72
1 B 5357.4 17557.8 9727.8 285.45
1 B 5322.3 17534.2 9724.5 285.99
1 A 5329.7 17563.0 9747.5 285.48
2 A 5330.1 17614.4 9780.5 284.74
2 B 5280.4 17503.2 9687.2 286.97
2 B 5278.5 17527.5 9707.1 286.59
2 A 5325.4 17478.2 9751.1 286.23
```

The two blocks gave opposite signs for the throughput change. All eight
runs matched the saved reference on token IDs, finish reasons, expert hits,
lookups and draft counts. The row optimization does not establish an
end-to-end speedup on this host.

### Profiling one slot

With `max-running` set to 1 and `profile` enabled, the solo verifier logs
GPU stages every 128 windows. Host `run entry` starts immediately before
verification and excludes idle time and prompt reads. Enable `wait-stats`
for a separate CPU wait stage. Otherwise the combine kernel can wait for
the CPU itself and `waitCPU` understates that cost. Profiling changes kernel
scheduling. Disable both options for speed comparisons.

For a separate CPU work check, add `--decode-timing` to the engine options
after `--` in the general generation command. When a slot used CPU experts,
look for `basalt decode CPU experts` in its engine log.

- **Routed entries** count token and expert pairs served by the CPU.
- **Jobs** count groups of entries sharing one expert. A full group starts
  a new job even if the expert is the same.
- **Logical blob bytes** count the packed expert size once per job. This
  measures the weight data assigned to the CPU. Cache reuse, prefetches
  and other memory traffic can change physical DRAM reads.

Use one slot to compare work per output token. Like expert cache counts,
each participating slot includes the whole shared round. Summing across
slots would double count shared work. The counters cover slot verification
and exclude separate prompt processing.

With window logging enabled, `basalt-bench -o json` includes a `cpu_experts`
object for each decode row with recorded CPU work. For two seeded,
decode-only runs with `--token-ids` and `--decode-timing`, run

```sh
python -m tools.compare_bench_tokens --check-cpu A.json B.json
```

This includes `--check-work` and compares jobs, routed entries and logical
blob bytes per row. Missing CPU summaries fail the check, including on
GPU-only rows. For draft policy changes, compare token IDs and finish
reasons without either work flag, then inspect the counters separately.
Equal totals can hide differences between individual windows.

### Short independent requests

Use [short](configuration/qwen4-35b-5070ti-short.json) for a sequence of
unrelated questions with a single client. It changes just one setting in
serial-mixed. The engine skips parking an outgoing conversation in RAM when
it contains fewer than 256 tokens. The active conversation can still be
continued. If you alternate between several short conversations, use
serial-mixed to preserve reuse when returning to an earlier conversation.

```sh
bin/basalt serve --config models/qwen4-35b-5070ti-short.json
```

On 29dcbb30 we compared serial-mixed (A) and short (B) on the same 168
questions. Each recorded start had four warmup questions. Other tuning
experiments ran between A1 and B1 and between B1 and B2. The final pair
ran consecutively. All four runs scored 168/168 with 4,258 generated tokens,
72/72 on separate index questions and 6/8 on long outputs. Both Spanish
answers still included Markdown fences.

| Run | Decode tokens/s | Wall seconds |
| --- | ---: | ---: |
| A1 | 481.55 | 22.545 |
| B1 | 481.19 | 20.926 |
| B2 | 476.55 | 21.028 |
| A2 | 480.25 | 22.686 |

Total time fell from 45.23 to 41.95 seconds (7.24%).
The 500 tokens/s goal was missed. Use this preset for its shorter request
time. The decode rate alone excludes the cost of saving a conversation.

For the final pair we also streamed 48 additional prompts after the timed
suite, before the index and long-output checks. With the server running,
use a different report path for each run.

```sh
python -m tools.measure_visible_latency --port 8080 --report visible.json
```

The clock starts before the HTTP request. It stops at the first nonblank
answer text or the completed event, respectively. Reasoning events do not
count as visible answers. Both starts returned all 48 correct answers.

| Run | First text median / p95 (ms) | Completed median / p95 (ms) |
| --- | ---: | ---: |
| A2 | 129.0 / 140.7 | 133.4 / 144.6 |
| B2 | 117.9 / 132.3 | 122.6 / 136.4 |

In a second check we reversed the streaming test order (A then B). The
same 48 responses passed each time. First visible text fell from 130.2 to
118.4 ms at the median and from 139.2 to 130.2 ms at p95. Completion fell
from 134.6 to 123.0 ms at the median and from 144.1 to 135.0 ms at p95.

Before those streams, each server ran the 168 questions at offsets 2200,
2212 and 2224 with automatic expert placement. Both passed 168/168 with
4,233 tokens. Wall time fell from 22.432 to 20.602 seconds. Decode rates
were 491.48 and 493.63 tokens/s respectively. The consistent improvement
across these tests was in response latency.

#### Narrow expert tiles on SM 120

We compared 57554660 (A) with the single-slot reporting fix and an L2
prefetch hint for the narrow NVFP4 expert tiles (B). Profiling was off.
The hint requests 128 bytes while each asynchronous weight copy still
transfers 16 bytes to shared memory. The arithmetic is unchanged.

On one 300 W RTX 5070 Ti with driver 621.12 and CUDA 13.3, we used the
short preset and the same four warmup and 168 timed questions per start.
Other candidate screens ran between A1 and B1.

| Run | Decode tokens/s | Wall seconds |
| --- | ---: | ---: |
| A1 | 480.24 | 20.836 |
| B1 | 486.19 | 20.809 |
| B2 | 486.28 | 20.751 |
| A2 | 481.45 | 20.909 |

All four runs generated 4,258 tokens and scored 168/168, 48/48 streamed,
72/72 on indices and 6/8 on long outputs with the same two Spanish
formatting errors. The 120 code questions reached 502.74 and 502.36
tokens/s on B. The full suite missed 500 both times. Median time to first
visible text across the two sets of 48 streams was 117.74 ms for A and
116.96 ms for B. These runs do not establish a perceptible latency gain.

#### Sampling the prompt tail in one pass

For a single greedy Qwen4 DFlash2 request, the last few prompt tokens
and the row that predicts the first answer can fit in one verifier window.
The slot commits all rows and emits only the final pick. Checkpoint boundaries,
active history penalties, grammar constraints and logprob requests keep
the separate passes. Long generations amortize the saved pass over more tokens.

On the same RTX 5070 Ti, 300 W, driver 621.12, CUDA 13.3, WSL2 and
short preset, we compared a2065d90 (A) with the folded path (B).
The engine placed 6,694 expert slots on the GPU for A1 and B1, and 6,695 for B2 and A2. Each start had four
warmup questions. We screened other candidates between A1 and B1.
The following runs used the serial 48 + 48 + 72 suite above and
`tools.compare_serial_decode --beat-tps 500`.

| Run | Generated tokens | Decode ms | Tokens/s | Wall seconds | First visible median ms | Completion median ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A1 | 4258 | 8730.8 | 487.70 | 20.620 | 116.50 | 121.95 |
| B1 | 4258 | 7855.3 | 542.05 | 19.877 | 113.30 | 118.30 |
| B2 | 4258 | 7814.9 | 544.86 | 19.877 | 112.12 | 117.50 |
| A2 | 4258 | 8771.1 | 485.46 | 20.770 | 117.49 | 123.19 |

Across four starts, all 168 timed answers, 72 index answers and 48
separate streamed answers per start matched. Long outputs scored 6/8
with the same Spanish code fences. One Japanese long answer had the
same visible text with a different generated length. These are exact
answer checks, not a BF16 comparison. We checked the API's token counts
and times against the native summaries including warmup. An earlier
screen omitted the time for a token sampled before admission. We discarded
that result and fixed the accounting in e1e34a4f.

### Korean chat on one card

For Qwen4-35B-A3B NVFP4 on one 16 GB RTX 5070 Ti, copy the
[384K Chat configuration](configuration/qwen4-35b-5070ti-384k-chat.json)
next to the model. Keep the [expert ranking](configuration/qwen4-35b-ko.prof)
and [draft token IDs](configuration/qwen4-35b-ko-dflash2.bin) in
`docs/configuration/` and launch from the repository root. For another
working directory, set both `expert-profile` and `draft-vocab` to absolute
paths. Use the same pack and tokenizer as the [vocabulary recipe](#optional-korean-dflash-2-vocabulary-for-qwen4).

```sh
cp docs/configuration/qwen4-35b-5070ti-384k-chat.json models/
bin/basalt serve --config models/qwen4-35b-5070ti-384k-chat.json
```

For a separately started server, set QuantumAI's `auto_start_llm` to
`false`, `llm_port` to `8080`, `model_name` to `"qwen4-code"` and `ctx` to
`393216`. Match the port and alias if you change them in the preset.
Check the Hexa startup log for `adapt-swaps=64`,
`pool=12` and `ctx=393216`. The preset starts with 6,694 expert slots,
uses a 480 MiB reserve and adjusts placement as requests arrive.
The model defaults to temperature zero and seed 97. Client sampling
overrides and changes to request order or available VRAM can change replay.
The [repetition cutoff](configuration/sampling.md#repeated-text-in-chat-answers)
can stop intentional repetition. Count truncated responses as incomplete.
See the [app validation](qwen4-korean-replay.md#operating-decision).

### Long documents on one card

The original configuration keeps fixed expert placement, the mixed
ranking, eight CPU workers and a 512 MiB VRAM reserve. Use it to
reproduce the retrieval checks below or to keep the previous behavior.

Use the [384K preset](configuration/qwen4-35b-5070ti-384k.json) for one
request at a time. Copy it next to the pack and start from the repository root.

```sh
bin/basalt serve --config models/qwen4-35b-5070ti-384k.json
```

The 393,216-token limit includes instructions, chat formatting and output.
The preset uses DFlash2 and INT8 KV. It starts with 6,694 GPU expert slots
and caps prompt chunks at 16,384 tokens (`--prefill auto:16384`). Smaller
chunks let the prompt reader borrow fewer expert slots. Check the startup
log for how many lendable slots also have a copy in RAM. Restoring a
file-backed slot can be expensive on a shared filesystem.

The initial count must fit at startup. If it does not, set `expert-cache`
to `"auto"` and recheck quality and timings. A different CPU/GPU expert split
can change output tokens. KV growth also takes slots during a long read.
In the first run below the GPU count fell to 4,064 at full KV allocation.

#### Retrieval check

We tested the native engine at 7066f01b in WSL2 with a 16 GiB card and
about 23 GiB of guest RAM. Each fresh process ran the same 300 short
requests followed by three independent documents in increasing size.
We sent token IDs directly with greedy decoding and checked that the engine
read every input token with zero reuse. Each document mixed English, Korean,
Japanese and Chinese inspection records. The answer had to contain exactly
three four-digit codes in order, from 5%, 50% and 95% of the input.
The output budget was 256 tokens.

| Input tokens | First token, run 1 | First token, run 2 |
| ---: | ---: | ---: |
| 130,560 | 8.21 s | 8.15 s |
| 261,632 | 17.07 s | 17.11 s |
| 392,704 | 26.31 s | 26.35 s |

Times include sending the IDs and stop at the first generated token, which
may be reasoning. They exclude server startup, tokenization and HTTP.
Both starts retrieved all nine codes. All 303 output sequences matched
across starts. The first 300 also matched the 8K reference token for token.
The short mixed suite is a subset of the 300 requests. It scored 168/168
on each start at 574.78 and 570.57 decode tokens/s. Those rates apply to short inputs.
This small retrieval test does not measure general long-document reasoning
or sustained serving under load.

### Optional batch preset for four independent requests

Copy [the batch JSON](configuration/qwen4-35b-5070ti-batch.json) beside the NVFP4 pack
and launch from the repository root with the same code ranking in place.

```sh
bin/basalt serve --config models/qwen4-35b-5070ti-batch.json
```

Send up to four independent requests at once to `qwen4-code`. The only change from
1x is `prompt-cache=0`. The engine reads each prompt from the start and skips keeping
conversation checkpoints. For sequential requests or follow-up questions use the regular
1x configuration. A single client saw slower completion with caching off in the screen above.

We restarted in the order below using the same 300 W GPU, native engine and 5,952
resident experts each time. On each start warm up with four code prompts at offset 40
using one worker. Run the slice and mixed tests above in order with four workers,
then the separate 40-request example-assisted streaming test. The exact-task times
exclude warmup, server startup and streaming.

| Run | Slice seconds | Mixed seconds | Total seconds | Exact | Generated tokens | Streaming seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1x A1 | 5.179 | 8.127 | 13.306 | 120/120 | 2989 | 6.075 |
| Batch B1 | 4.197 | 7.168 | 11.365 | 120/120 | 2984 | 6.127 |
| Batch B2 | 4.407 | 7.150 | 11.556 | 120/120 | 2984 | 6.063 |
| 1x A2 | 5.126 | 8.277 | 13.403 | 120/120 | 2989 | 6.104 |

The batch preset reduced wall time by 14.6% and 13.8% in the two orders.
Pooled correct answers per second increased from 8.99 to 10.47. Token counts differed
slightly, so exact final answers do not imply identical generation paths. The separate
streaming check passed 40/40 each time with no consistent speed gain. These results
apply to this short four-client workload on one card.

### Optional Korean DFlash 2 vocabulary for Qwen4

The drafter scores the first increasing tier of `mtp/draft_vocab` and a rotating set
of context tokens. In the tested 35B NVFP4 pack only 36 of 6,793 token IDs that
decode individually to text containing a Hangul syllable were in that first tier.
You can keep all 40,282 base IDs and add the missing ones without repacking weights.
From the repository root, with Python `tokenizers` installed, supply the matching
model and tokenizer paths. The output file must be new.

```sh
python3 - MODEL.basalt TOKENIZER_DIR/tokenizer.json ko.bin <<'PY'
from pathlib import Path
import struct, sys
from tokenizers import Tokenizer
from tools.model_file import ModelFile

pack, tokenizer, output = sys.argv[1:]
model = ModelFile(pack)
raw = model.read("mtp/draft_vocab")
ids = [v for v, in struct.iter_unpack("<i", raw)]
end = next((j for j in range(1, len(ids)) if ids[j] < ids[j - 1]), len(ids))
tok = Tokenizer.from_file(tokenizer)
base = set(ids[:end])
assert len(base) == end and end and min(base) >= 0 and max(base) < tok.get_vocab_size()
hangul = {i for i in tok.get_vocab().values() if any("가" <= c <= "힣" for c in tok.decode([i]))}
rows = sorted(base | hangul)
print(end, len(hangul), len(base & hangul), len(rows))
with Path(output).open("xb") as f:
    f.write(struct.pack(f"<{len(rows)}i", *rows))
PY
```

Use `--drafter dflash2 --draft-vocab /absolute/path/to/ko.bin`, or put the path in
`engine.draft-vocab` in a single-model server config. The file is one strictly
increasing list of little-endian int32 IDs. Only use it with the tokenizer it was
built for. Remove the setting to restore the embedded vocabulary. The target
verifies every proposal. Different proposals can change verification windows
and generated text even at temperature zero. Compare answer quality, repeated
outputs, first visible token and total time on your workload before adoption.

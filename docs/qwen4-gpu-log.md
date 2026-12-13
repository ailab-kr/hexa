# Qwen4-35B-A3B GPU optimization log

## Target and decision rules

The target is one RTX 5090 with the Qwen4-35B-A3B NVFP4 pack. Establish a separate
baseline for each GPU, driver, power limit and expert placement. Record the actual resident
count from the engine. On the 5090 first test all 10,240 experts resident if memory permits.
With all experts resident, investigate the fused route-and-plan path separately. A partial
residency result cannot establish a 5090 speedup.

1. Start with a 5% reduction in the target stage. Require exact IDs and weight bits on router
   changes. Run `route_plan_parity` on both builds. Its top-8 check covers all 40,320 orders
   of eight same-lane winners and two tie cases independently of the shared GPU implementation.
2. Require zero lost answers and no transport errors. For a candidate to progress, target at
   least 3% lower end-to-end time in both orders. Rerun at the next 5% target from the new
   baseline after a win. Keep the last accepted build if the direction reverses.
3. Before promoting a speed change run the standard cold `basalt-bench` fixtures in ABBA order
   at pinned placement. Inspect prefill, decode and concurrent p95 separately. Where numerics
   change, require the [paired BF16 quality suite](precision/quality-suite.md) too.
4. Record the hypothesis, revision, placement, ordered timings, accuracy and decision.
   Use diagnostic runs to choose the next bottleneck. Keep their timings out of release comparisons.

## 2026-12-13 · Partial residency on sm_120

RTX 5070 Ti 16 GB, 300 W power limit, WSL2, driver 621.12, CUDA 13.3.73.
Engine A was `fabae35f`. Candidate B used the same sources with a local replacement of
`native_router.cu` (SHA-256 `58f035090f167dee6e3083ada6283f8a245c0f3456ad221487b75f59fa6f9386`).
One warp instead of eight in the standalone router removes seven early exits. An eight-key
network uses 19 compare-exchanges instead of 24. The selection order and accumulation stay fixed.

**Kernel screen.** A 32-bit repeated search increased single-warp latency and was discarded.
For B, the native batched router agreed on all 131,072 rows including 256/512 experts,
8/10 winners and both normalization settings. In a CUDA graph of 256 repeated router launches
replayed 16 times per sample, the median across three ABBA blocks for eight rows was
1.282 µs (A) and 1.254 µs (B). The 2.18% change missed the 5% target.

**Application screen.** Use the [fast coding preset](configuration/qwen4-35b-code-fast.json)
with `expert-cache` pinned to 4992. Restart for each row. Use the [measurement commands](qwen4-code-speed.md)
with one four-request warmup at offset 40, two consecutive low-effort slice passes and the
mixed check. These are serial wall seconds after warmup. The repeated slices test timing
stability and do not increase the number of distinct questions.

| Order | Slice | Repeat | Mixed | Total | Exact | Generated tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A1 | 8.040 | 8.297 | 11.945 | 28.282 | 168/168 | 4195 |
| B1 | 8.258 | 7.783 | 12.173 | 28.213 | 168/168 | 4195 |
| B2 | 7.933 | 7.918 | 11.827 | 27.678 | 168/168 | 4195 |
| A2 | 8.001 | 7.992 | 11.651 | 27.644 | 168/168 | 4195 |

**Decision.** Keep A. The pooled difference was 0.06% and the direction reversed in
the second comparison. Removing idle warps changed resource use but the same single warp
still performs the serial selections. There is no reliable application gain here.

### Follow-up screens

The original build used 13.568 and 13.579 seconds for prompt reads and 12.667 and
12.585 seconds for generation (sum of rounded engine timings, excluding four warmup
requests). A separate diagnostic with `profile` and `decode-timing` enabled showed
9.95 ms shared verification per 13.14 ms decode window over 73 windows in 12 questions.
This is an aggregate stage measurement. No individual kernel is assigned that entire cost.

Single-start exploratory runs below each change one setting on A. These do not establish
speedups. The first three produced the same 3,496 accepted drafts out of 4,295 proposals
as A. Narrowing or widening the cap did not change aggregate draft work in this sample.

| Setting | Slice | Repeat | Mixed | Total seconds | Exact |
| --- | ---: | ---: | ---: | ---: | ---: |
| `spec=6` | 7.903 | 7.918 | 11.576 | 27.397 | 168/168 |
| `spec=12` | 8.042 | 7.796 | 11.928 | 27.767 | 168/168 |
| `CUDA_DEVICE_MAX_CONNECTIONS=1` | 7.972 | 8.003 | 11.902 | 27.877 | 168/168 |
| `short-read=96` | 9.567 | 9.526 | 14.535 | 33.628 | 168/168 |
| `prompt-cache-root=16` | 7.500 | 7.809 | 11.658 | 26.967 | 168/168 |

With `short-read=96`, prompt time rose to 20.277 seconds. With just the cache threshold
lowered, each measured request reused 36 tokens from the common instruction but reads still
took 13.531 seconds. A shorter uncached suffix can fall under the default 64-token threshold
for reading through decode windows. Test that interaction by keeping the lower cache threshold
and setting `short-read=0` to use the batched prompt path. The combined settings
took 8.187, 8.156 and 12.400 seconds (28.743 total, 168/168). With the same 6,048 reused
tokens, read time rose to 15.349 seconds. Keep the default short-read threshold.

The cache-only run generated 4,170 tokens versus 4,195 on A. Because a reused prefix can
change floating-point rounding, compare answer accuracy and output length alongside latency.
The repeated system instruction is specific to this evaluation. A request with no shared
prefix has no such reuse opportunity.

### Cache retest and next target

The initial cache-only screen warranted a second ABBA on the unchanged engine.
Only `prompt-cache-root` changed, from 2048 to 16. The profile and 4,992 slots stayed fixed.

| Run | Wall seconds | Prompt seconds | Generation seconds | Tokens | Exact |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original 1 | 27.808 | 13.644 | 12.608 | 4195 | 168/168 |
| Cache 1 | 27.371 | 13.778 | 11.831 | 4170 | 168/168 |
| Cache 2 | 26.994 | 13.566 | 11.662 | 4170 | 168/168 |
| Original 2 | 27.493 | 13.553 | 12.410 | 4195 | 168/168 |

Keep the existing settings. The two wall-time differences were 1.57% and 1.82%.
Neither met 3%. Prompt reads did not improve. Generated token counts and draft acceptance
changed, so the reduction cannot be attributed to avoided prompt work alone.

Next isolate shared verification. Measure graph replay and the expert tier separately for
one, four and eight rows with the same input IDs. On the measured configuration target
12.48 ms or less per decode window (5% below 13.14 ms), then repeat the application check.
For RTX 5090, collect a fresh baseline and apply the relative target to that measurement.

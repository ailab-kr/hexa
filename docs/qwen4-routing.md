# Comparing Qwen4 expert routes with MAGMA

[한국어](qwen4-routing.ko.md) · [Paired expert IDs](qwen4-routing-anchors.tsv) · [Comparator](../tools/compare_qwen4_routes.py)

## A transfer check before interpreting training drift

On one RTX 5070 Ti 16 GB, changing only the requested expert cache size from
6,000 to 5,000 slots changed at least one expert in **128 of 320** committed
layer rows. The eight output IDs remained identical. The two observations
can coexist. Measure output quality independently from routing changes.

This uses the public [MAGMA transfer prompt](https://github.com/ailab-kr/magma/blob/50b1ffc/benchmarks/pc2/HEXA.md)
with a frozen, unmerged Qwen4-35B-A3B NVFP4 pack. No optimizer steps or
precision changes were involved. Hexa e08927b5, WSL2, 32 GB system RAM,
300 W power limit, fresh process per run. The verified dense_i8 section
hash matches the [archived source section](https://github.com/ailab-kr/magma/blob/50b1ffc/benchmarks/pc2/pool9/hexa.json).
The automatic-cache trace differs from that older base run on revision
01c4b1ad4. Matching one section and eight tokens cannot establish full pack,
placement or trace identity across machines.

| Run order | Expert slots | Pool workers | SHA-256 prefix of both routing dumps |
|---|---:|---:|---|
| Automatic, twice | 6,335 | 23 | fc97f3b0ce160734 |
| A, B, B, A · A | 6,000 | 20 | 5606f3f7dea4f22c |
| A, B, B, A · B | 5,000 | 20 | a3641bb165fc1c74 |
| Worker control, twice | 6,000 | 12 | 5606f3f7dea4f22c |

Every output was `5 6 363 2 9 10 4838 1665`. The 20-worker A/B pair
changed the ordered top eight on 245 rows, including 117 order-only
changes. Only 151 of 2,560 expert selections were replaced (5.90%).
Set changes by five-layer block, from layer zero, were 6, 9, 7, 15, 22,
24, 23 and 22 out of 40 each. Later layers can inherit earlier drift.
These are dependent rows from one synthetic prompt. They do not rank
training sensitivity, measure language proficiency or predict speed.

## Repeat on an idle machine

Use the same binary, tokenizer and base pack for both arms. Run in a fresh
directory. Repeat the CLI line with the indicated slots and unique stems.
Keep each log with its original dump. The binary format has no run ID.

```bash
CUDA_VISIBLE_DEVICES=0 "$HEXA/bin/basalt" --model "$PACK" --tokens 1,2,3,4 \
  --max-new 8 --max-context 512 --vram-reserve-mib 1600 --ram-reserve-mib 4096 \
  --greedy --deterministic --exp concur9_logit_hash=1 --expert-cache 6000 \
  --pool-workers 20 --dump-routing A1.routes --dump-mixed A1.bin > A1.log 2>&1
python3 "$HEXA/tools/compare_qwen4_routes.py" A1 B1 > comparison.json
```

For the automatic control omit both cache size and worker count. Record actual
slots and workers from each log. Compare A1/A2 and B1/B2 before A1/B1.
Use a separate run without diagnostics for latency or throughput claims.

## What the comparator counts

The [CLI verification loop](../src/models/qwen4exp/load/decode.cpp) starts
with one row and then runs seven eight-row windows. On this probe zero of
49 proposals were accepted. Each window's first row is the committed input
that produces the next token. The remaining 1,960 layer rows include 1,126
set changes by position, but the proposed input IDs are unavailable.
Never mix those rows with the 320 committed rows.

The tool accepts only this prompt, window geometry and zero acceptance.
It checks 2,280 little-endian records of type `<10i8f`, ordered by window,
layer and row. Each has a layer, K=8, eight distinct IDs in 0–255 and
eight finite weight fields. Verification uses zero placeholders.
The dump has no ninth score. `margin_8_9` is null.

In `hexa.qwen4.routes.v1`, steps and layers start at zero. If outputs
diverge at step j, compare through j inclusive and exclude subsequent
steps. `ordered_changed` counts unequal lists, `set_changed` ignores
permutations, and `replacements` sums 8 minus intersection size per row.
For each layer, `top8_counts` holds sparse expert counts for the reference
and candidate in order. Each map sums to eight times the aligned steps.
Missing IDs have count zero. Only compare these counts within a layer.

## Cross-project handoff

Keep MAGMA training and Hexa inference independent. Share revision, binary
and section digests, tokenization and prompt identity, GPU placement, precision,
phase, padding mask, language, task and exact route denominators. Exclude
private inputs, model weights and credentials. Match actual input IDs and
positions before joining rows. A training replay and a speculative window
are distinct phases. Aggregate separately by layer and projection where
applicable. A common layer number alone does not establish a matched input.

For the next experiment, fix the expert cache and compare base/base,
merged/merged, then base/merged. For changed outputs use teacher-forced
identical prefixes in a separate experiment. To attribute drift, PC2 can
hold selected IDs fixed, then IDs and weights fixed, after the same optimizer
update. Score loss, routing changes and independent answer quality separately.
Future margin measurements require pre-selection scores for ranks eight and
nine in the same score space. A cheap inference probe cannot establish
causality in [P-0594](https://github.com/ailab-kr/magma/blob/50b1ffc/benchmarks/pc2/SENSITIVITY.ko.md).

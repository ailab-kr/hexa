# Model file location in WSL2

For Korean chat on WSL2, test the model on the Linux filesystem as well
as on the mounted Windows drive. Compare the same questions across fresh
server starts. The first two chats on the second Linux run slowed down
enough to materially change the result. Keep those requests in the score.
The preset and the model bytes can stay the same.

## One RTX 5070 Ti at 300 W

A used a Windows drive mounted through 9p. B used a separate copy on
ext4 in the WSL virtual disk. Both used Qwen4-35B-A3B NVFP4,
Hexa `b0414618`, the same binary and the [384K Prose preset](qwen4-korean-prose.md#setup).
The [per-request data](qwen4-wsl-storage.tsv) include all 372 requests
in execution order. Only the 12 chat requests per start contribute to the
rates below. Each start uses the same questions.

| Start | Generated tok/s | Delivered tok/s | Median first text ms | Per-chat generation p10 tok/s |
| --- | ---: | ---: | ---: | ---: |
| A1 | 216.46 | 140.03 | 445 | 185.62 |
| B1 | 225.40 | 145.75 | 426 | 193.41 |
| B2 | 215.78 | 139.69 | 474 | 177.89 |
| A2 | 217.74 | 140.78 | 444 | 187.20 |

Pooling both starts per location gives 217.10 vs 220.48 generated
tokens/s (+1.56%) and 140.40 vs 142.65 delivered tokens/s.
The paired 95% bootstrap interval for the generation difference was
-3.07 to +8.38 tokens/s. We pooled both starts for each question,
then sampled the 12 questions with replacement 10,000 times, seed 97.
The interval spans zero. This run does not establish a consistent speedup.
It covers only one machine and two starts per location.

Each pair of starts took 9,320 decode windows. The verifier accepted
6,232 of 11,820 proposed tokens, giving 15,552 generated tokens including
the one guaranteed token per window. If every proposal succeeded at the
same window count and cost, B would yield (9,320 + 11,820) / 70.5368 =
299.70 tokens/s. This arithmetic illustrates the limited scope for gains
from acceptance alone. Changing the drafts also changes the windows and
their costs, so it gives no hardware speed limit.

All 93 final texts, generated counts, reasoning counts, window counts and
draft totals matched across all starts. The 79 exact checks scored 76/79.
Three answers added the same Korean particle. Seven of eight chapters
reached 300 characters in the long writing task, with the end marker
present. Retrieval from 392,679 uncached tokens passed on all four starts.
The chats reused a 6,127-token prefix and added 177 to 191 uncached tokens.
These measurements cover short chats and a separate long input. They do
not establish accuracy against BF16 or general writing quality.

## How to compare

Run from the repository root. In a copy of the preset set the model path
to the pack under test. Use absolute paths for the ranking and draft
vocabulary and point the client at the same model alias. The runs used
a different loopback port per start. The model starts with 6,694 expert
slots on the GPU and computes misses on the CPU with 12 workers.
KV storage grows on demand up to the configured 393,216-token limit.

```sh
python -m serve.server --config /path/to/config.json --engine-bin /path/to/engine --tokenizer /path/to/tokenizer
```

Send sequential streaming requests to `/v1/responses`. Start with one
mixed-language control to load the model. Follow it with 12 Korean chats,
14 mixed controls, 64 exact tasks, the story and the retrieval task.
The local fixtures replayed QuantumAI requests. Original prompts remain
private. The timings exclude the app UI, browser and remote tunnel.

Divide the sum of generated tokens, including reasoning, by total decode
seconds. For delivered throughput, retokenize the visible answer and
divide the sum by full request seconds, including prompt processing.
First text is measured from sending the request. The p10 uses linear
interpolation between sorted per-chat rates. The last two flags before
the input counts compare final text to A1 and final text plus generation,
window and draft counts to the first start at that location.

Pack SHA-256 `09bc931b1a7b8e2544fcc2b9d8c567f72e778fd4b4cbad0d7c21f7a74e3d07c0`

Engine SHA-256 `a7ef1dd4c026790071a0d31b00b24a47bb41cb90f9f65aa2a4d33eb1867b3a7f`

## Reading the next input during a draft

For one active DFlash2 request with direct I/O, Hexa can start reading
the n-gram rows for the next known token as soon as the previous window
has committed its token history. The GPU is already working on the draft.
The verifier checks the row keys before using them. It can append reads
for the remaining positions or fall back to gathering the full window
if the keys differ.

On the same RTX 5070 Ti at 300 W, a second comparison kept the model
on ext4 and changed only the scheduling of the first read. A used
`2c8fadb3` and B used `25508f75`. The [request data](qwen4-draft-prefetch.tsv)
follow the same configuration, command, order and scoring described
above. This comparison has its own baseline. The 12 chats in each start
are the only requests used for the speed comparison. Component tests
ran during part of B1's subsequent quality checks.

| Start | Generated tok/s | Delivered tok/s | Median first text ms | Generation p10 tok/s | ms/window |
| --- | ---: | ---: | ---: | ---: | ---: |
| A1 | 225.58 | 145.96 | 425 | 192.12 | 7.397 |
| B1 | 234.31 | 151.32 | 418 | 200.40 | 7.122 |
| B2 | 234.34 | 151.37 | 415 | 200.76 | 7.121 |
| A2 | 225.55 | 145.91 | 426 | 192.02 | 7.398 |

Generation rose from 225.57 to 234.33 tokens/s (+3.88%) and
delivery from 145.93 to 151.35 tokens/s (+3.71%). The paired
95% intervals for the differences were +8.40 to +9.07 and +4.57 to
+6.34 tokens/s, respectively. These intervals describe the question
sample. The two restarts per build give limited evidence about longer
runs or other machines.

Both builds generated 15,552 tokens over 9,320 decode windows in the
two chat runs. The improvement came from shorter windows. All 93 texts
and token counts matched across all four starts, including the same
three exact failures, short fifth chapter and successful retrieval.
There was no change to sampling, model weights or the context limit.
The separate greedy check matched all 900 token IDs across three fixtures.
Use the same assets and adaptive tier settings for this check.

```sh
python tools/greedy_identity.py "$REF" "$NEW" --model "$PACK" --tokens 300 -- \
  --kv int8 --spec 8 --max-context 393216 --drafter dflash2 --expert-cache 6694 \
  --expert-profile docs/configuration/qwen4-35b-ko.prof \
  --draft-vocab docs/configuration/qwen4-35b-ko-dflash2.bin --pool-workers 12 \
  --adapt-swaps 64 --adapt-every 6 --prefill-cpu-share 0 --reproducible \
  --max-running 1 --exp request_tiers=1,cum_scale=1.10,kv_replay_mib=640 \
  --ram-reserve-mib 4096 --vram-reserve-mib 416 --prefill auto:16384
```

Baseline SHA-256 `82dee65dc6ead6000318d9bd2b924ecab343c66fb86b1031aad76f54ee3682a3`

Candidate SHA-256 `85340f2032bfc4d0ceed525ec3f8526296780d231a1547d52b1e870d19f3caf6`

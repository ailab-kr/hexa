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

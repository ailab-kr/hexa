# Korean conversation on one RTX 5070 Ti

## Operating decision

Use [384K Chat](configuration/qwen4-35b-5070ti-384k-chat.json) for Korean
conversation on one 16 GB RTX 5070 Ti. Follow the
[launch instructions](qwen4-5070ti.md#korean-chat-on-one-card) to load the
matching ranking and draft vocabulary. The [fixed configuration](configuration/qwen4-35b-5070ti-384k.json)
remains available for the earlier long-document tests. Neither preset
changes the engine defaults for other users.

The chat preset follows ranking B below, including the sampling settings,
12 workers and 480 MiB reserve. It stops visible output after 64 consecutive
copies of the same token containing a letter. The context ceiling is 393,216.
The ranking contains only expert coordinates and ranks. The draft vocabulary
contains 47,039 sorted little-endian int32 token IDs. It adds Hangul syllable
tokens to the pack's first tier. Use it only with this model and tokenizer.

For Korean writing, see the [384K Prose comparison](qwen4-korean-prose.md)
with a fixed startup budget and a separate check for stray Latin words.

### Validation in QuantumAI

The [per-turn data](qwen4-384k-chat.tsv) compare the fixed preset (Old)
and 384K Chat (New) on the same Hexa engine at `26fcc380`. Each row below
started a new server. Both used the same 300 W RTX 5070 Ti, Qwen4-35B-A3B
NVFP4, QuantumAI backend and local WebSocket client described below. We
overrode only model location, asset paths, alias and port in the preset.
The client used a fresh read-only thread and the same Korean instructions
on every turn. No web browser or tunnel was timed.

Each start first sent 392,679 uncached tokens through the app's Responses
relay. The prompt asked for three values near the start, middle and end.
Then the app ran 15 mixed-language controls, 64 exact tasks, 20 Korean
chats and one long writing task. Chat rates exclude those other tasks.
They measure short conversations **after** a long input. The 392,679-token
document belonged only to the retrieval request.

| Run | Retrieval (s) | Chats /20 | Generated (tok/s) | Delivered (tok/s) | With failures | First text median (ms) | Original /60 | Corrected /60 | Mixed /15 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RelOld1 | 27.85 | 20 | 111.55 | 68.21 | 68.21 | 779.4 | 56 | 60 | 15 |
| RelNew1 | 28.07 | 20 | 226.02 | 126.69 | 126.69 | 692.6 | 57 | 60 | 15 |
| RelNew2 | 28.07 | 20 | 226.07 | 126.51 | 126.51 | 701.5 | 57 | 60 | 15 |
| RelOld2 | 27.93 | 19 | 108.6 | 78.81 | 63.64 | 771.7 | 56 | 60 | 15 |

All four starts retrieved all three values. Across two 384K Chat starts,
40/40 conversations completed. Pooling their counts and times gives
226.04 generated and 126.60 delivered tokens/s. The median time to first
visible text was 697 ms. The two starts used the same 20 questions.
The earlier 230.67 tokens/s result came from a different workload.

The fixed preset completed 39/40 chats, generating 110.25 tokens/s
and delivering 72.91 on completed turns. RelOld2 ID 8 repeated text
until the 16,384-token limit. Including its 22.68 seconds with zero
credit gives 65.94 delivered tokens/s. Median first text on completed
turns took 772 ms. The fixed preset used the pack's temperature of 1.0.
Its two starts matched on 79/79 control answers and 0/20 chat answers.

After the long input, all 100 turns matched across both chat starts on
final text, generated token count, reasoning count, draft proposals and
accepted drafts. The story had 2,105 visible tokens, all eight chapters
reached 400 characters and the final line was the requested end marker.
The three missed original controls were identical on repeat. Nine of
20 chat replies per start contained Latin text, including stray foreign
words. No Han or Japanese script was flagged in those 20 replies.

For the TSV, compare `answer_group` only within one ID. For `chat` and
`story`, `ok` indicates completion with usable text. For controls it
requires an exact response in one call without tools. Combine `exact`
with either `original-only` or `replacement` for the two 60-item scores.
Mixed item 184 places the expected value directly after the equals sign.
`chapters_400` counts chapters reaching 400 characters. `script_review`
lists scripts flagged for review. A flag can also be a valid name.
Compute generation as 1,000 × summed `predicted_n` / summed `predicted_ms`
over completed chats. Use summed `visible` / summed `elapsed_ms` with the
same factor for delivery. Include all elapsed times and give failed turns
zero credit for the adjusted rate.

This comparison tests complete presets, including different sampling and
expert placement policies. It cannot isolate a kernel improvement. The same
request order and memory environment matter. The controls do not establish
general factual accuracy, BF16 equivalence or replay under arbitrary histories.

### Earlier reasoning controls

A [separate diagnostic](qwen4-korean-controls.tsv) used 36 chats, 60 exact tasks, four replacement
items with corrected Korean particles and 15 mixed-language controls.
It used ranking B, 640 MiB pinned headroom, a chat-specific instruction
and the 64-token loop limit. The same GPU was limited to 300 W.
Rates are tokens per second. The adjusted column includes all 36 turn times.

| Reasoning | Chats complete | Generation | Delivery | Adjusted | Exact, original | Exact, corrected | Mixed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Low | 36 | 217.88 | 143.64 | 143.64 | 58/60 | 60/60 | 14/15 |
| Low, capped at 32 tokens | 36 | 209.06 | 169.11 | 169.11 | 51/60 | 53/60 | 14/15 |
| Off | 34 | 210.81 | 176.19 | 126.73 | 36/60 | 37/60 | 12/15 |

In the controls file, `LimitA`, `Limit32` and `LimitOff` follow the table order.
Use IDs 100–159 for the original set. Replace 103, 144,
150 and 156 with 160–163 in the corrected set. IDs 180–194 check intentional
foreign terms and code. Count only single-call exact matches without tools.
The replacements change the scoring set, so the original scores remain
visible. One mixed control had a line break immediately after an equals sign.
These are single runs for screening. No setting met both 250 generated and
150 delivered tokens/s while preserving the low-effort control scores.

- Keep normal multilingual text and code intact. A blanket Latin penalty
  reduced language flags from 22 to 2 but lost three corrected exact answers.
- Keep memory pinning for controlled replay. With 6,630 slots and 736 MiB,
  all 73 requests matched across four starts with and without a preceding
  392,679-token document. The same chat failed by repetition on all four.
- Compare delivery including failed turns. Require control answers, completion
  and replay consistency to hold before changing the recommendation.

## What the client received

Both rankings in this earlier experiment used **adaptive** swaps. The
+0.28% difference in delivery including failures compared two rankings.
It gave no estimate for the fixed 384K configuration. Four B failures
consumed 117.5 seconds. The B rates below precede the repetition cutoff.

[Per-turn measurements](qwen4-korean-replay.tsv) cover 100 chat requests and
60 exact-answer controls in each run. Each row below is one fresh server start
in execution order. Rates are tokens per second. The power limit was 300 W.

| Run | Chat complete | Generation | Answer delivery | With failed time | First text median (ms) | Exact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A1 | 99 | 211.06 | 110.65 | 105.49 | 809.7 | 56/60 |
| B1 | 98 | 231.21 | 128.96 | 107.33 | 638.3 | 56/60 |
| B2 | 98 | 230.12 | 128.86 | 107.43 | 634.1 | 56/60 |
| A2 | 98 | 208.00 | 116.62 | 108.73 | 820.4 | 56/60 |

Pool token counts and times across runs before dividing. A and B delivered
113.55 and 128.91 on completed turns, or 107.08 and 107.38 with failures.
A paired bootstrap of the latter difference gave a 95% interval from
−25.67% to +26.59%. Sample 100 prompt IDs with replacement, keep all four
runs for each ID and recompute the ratio of B to A minus one. Use
`random.Random(147765).choices` in Python for 5,000 draws and take sorted
indices 125 and 4874. The 95 prompts that passed in a single call across all
runs gave +9.72%. Excluding problematic prompts changes the question.

- **Generation** divides generated tokens including reasoning by engine decode
  time for completed turns. **Answer delivery** counts only final answer text,
  tokenized once with the model tokenizer, over the entire local app turn.
  **With failed time** gives failed turns zero credit and keeps their cost.
- The TSV uses milliseconds. For chat, `ok` means completed with a usable
  final message. It does not grade factual correctness. For exact tasks use
  `single` to require a matching answer in one call without tools. Zero
  `first_ms` means missing. Compare `answer_group` only within a prompt ID.
  The file omits prompts, text, paths, identities and reasoning.
- Recompute the two delivery columns from the repository root with Python.

```python
import csv

with open("docs/qwen4-korean-replay.tsv", encoding="utf-8") as f:
    rows = list(csv.DictReader(f, delimiter="\t"))
for run in ("A1", "B1", "B2", "A2", "A", "B"):
    chat = [r for r in rows if r["run"].startswith(run) and r["task"] == "chat"]
    good = [r for r in chat if r["ok"] == "1"]
    n = sum(int(r["visible"]) for r in good)
    print(run, *(round(1000 * n / sum(float(r["elapsed_ms"]) for r in s), 2)
                 for s in (good, chat)))
```

## How to interpret outliers

A1, prompt 20 generated 16,384 tokens in 16.5592 seconds, or 989.42 tokens/s.
The output hit its length limit. After 236 reasoning tokens and 191 answer
tokens, the same token repeated 15,957 times. A replay reached the end of
the useful prefix 2.19 seconds after the request, about 87 tokens/s.
The highest generation rate among 393 completed chat turns was 301.38.
A [repeated-token limit](configuration/sampling.md#repeated-text-in-chat-answers)
can bound this cost. A cutoff still counts as a failure.

In separate diagnostics on 29 matched single-call chats, draft acceptance
was 69.79% during reasoning and 45.00% during visible text. Turning off reasoning
on the broader 30-chat sample raised delivery from 125.33 to 172.51, but exact
controls fell from 11/12 to 7/12. See [phase measurement](fast-replay.md#measure-draft-acceptance-during-the-answer).

A1 and A2 agreed on only 20 of 97 shared successful single-call chat answers.
After prompt 20 the two starts restored different numbers of GPU expert slots
(6,694 and 6,676). Holding startup headroom at 704 or 672 MiB reproduced the
corresponding next four answers. At 640, 672 and 704 MiB, two starts per
setting matched on 12/12 short replay cases including token counts. Compare
the same history and [record the startup budget](fast-replay.md#reproduce-a-startup-memory-budget).
B1 and B2 agreed on all 96 shared successful single-call chat answers.
Equal scores across rankings did not imply identical answers.

## Conditions and limitations

Both rankings used the same Hexa native sources at `bd28700e`, a single 16 GB
RTX 5070 Ti (300 W), WSL2, CUDA 13.3, driver 621.12 and Qwen4-35B-A3B NVFP4.
The local QuantumAI backend at `e7b36f8` and Codex 0.177.3 used a new read-only
thread per request. The client measured from turn start to completion over a
local WebSocket. Browser rendering and the remote tunnel were outside the test.

Use low reasoning, temperature 0, seed 97, script filter auto, 393,216 maximum
context, INT8 KV, DFlash2 with spec 8, Korean draft vocabulary, one reproducible
slot, 6,694 expert slots, 12 workers, 480 MiB reserve, 64 adaptive swaps every
six windows and `request_tiers=1,cum_scale=1.10`. A used the
[mixed ranking](configuration/qwen4-35b-serial-mixed.prof). B used routing
counts from 16 separate calibration prompts. The [B profile](configuration/qwen4-35b-ko.prof) SHA-256 was
`88985c0faad8a4adf9400be4f9946f7e1f7be52cfbe4298cc1aad6d6767fd940`.

This is an application diagnostic. Placement and startup headroom varied.
The table supports recalculation of the rates. Replaying the original run
also requires the local app fixtures. These data do
not establish a kernel speedup, BF16 parity or independent multilingual quality.

## Long-input check on the same GPU

At `0aae037a`, two fresh starts with ranking B, `kv_replay_mib=640` and
`answer-loop-tokens=64` retrieved all three values in a synthetic document
(about 5%, 50% and 95% of the way through the text). The local relay reported
392,679 uncached input tokens and 46 generated tokens on each run, under the
393,216 limit. Wall times were 28.20 and 28.25 seconds. On both runs the next
13 chats and 60 exact tasks matched across starts on final text, generation
count, draft proposals and accepted drafts. Both scored 56/60. Reproducing
a mistake still counts as a mistake. This tested one document twice and the
same history, with no comparison to a fresh short-only session.

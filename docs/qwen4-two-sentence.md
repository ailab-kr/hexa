# Two-sentence Korean chat on one RTX 5070 Ti

Measure delivered text over the whole local QuantumAI turn. The server
option `--two-sentence-ko-budget-tokens N` is opt-in and defaults to
zero. The 384K Prose single-sentence limit remains separate. The rule
matches 43 of the 44 chats, zero of 79 exact controls and zero of one
long story. One chat uses the pre-existing single-sentence cap.

## Conditions

One RTX 5070 Ti 16 GB, 32 GB system RAM, WSL2, Qwen4-35B-A3B NVFP4,
INT8 KV, 393,216 context, DFlash2 with spec 8, auto-ko, greedy, seed 97.
These runs use 6,566 expert slots and 20 workers. The distributed
384K Prose preset uses 6,694 and 12. The app used the local Responses
relay and the WebSocket client. Remote networking and browser rendering
are outside the measurement. The compiled engine and the QuantumAI
backend stayed fixed. Only the Python service and budget selection varied.

- Engine binary SHA-256 `5fd6e83b188bfeda3d2a5571963861803f38c426aba0d3b5ade09e96ebcce54c`
- Expert profile SHA-256 `88985c0faad8a4adf9400be4f9946f7e1f7be52cfbe4298cc1aad6d6767fd940`
- QuantumAI server SHA-256 `39bdb048a0ef97da3cab03aa83deca0db55c879ef98b797928e903c697791779`
- Local fixture SHA-256 `c596e59bc5c75a06438849c77a5349e6fa82e4ff36e1237b80c94b613906658a`

We compared the ordered request objects after excluding client metadata,
prompt cache keys and input item IDs. One separate baseline launch was
ineligible. Its different app home appeared in the developer message,
changing the model input on all 124 turns. Its chat delivery was 156.12
tokens/s and one additional control failed. The matched baselines come
from an earlier session on the same day. This comparison is exploratory
and run order was not randomized.

## Per-run results

M7A and M7B are the earlier control runs with the one-sentence cap off
and on, respectively. B uses 192 tokens for the second rule, C uses 96,
D uses 128 and E uses 160. All new runs keep the one-sentence cap at 96.
The server can append wrap-up tokens after the budget.

| Run | Generated tok/s | Delivered tok/s | First text p50 ms | Total s | Reasoning tokens | Visible tokens | ≥170 /44 | Script count | Retrieval s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M7A1 | 254.03 | 140.32 | 739.3 | 127.48 | 12654 | 17888 | 13 | 2 | 27.55 |
| M7B1 | 253.90 | 140.68 | 741.3 | 128.05 | 12654 | 18014 | 13 | 2 | 27.56 |
| M7B2 | 253.64 | 140.50 | 736.0 | 128.21 | 12654 | 18014 | 13 | 2 | 27.63 |
| M7A2 | 253.71 | 140.14 | 743.3 | 127.64 | 12654 | 17888 | 13 | 2 | 27.72 |
| B1 | 242.64 | 166.29 | 626.7 | 108.39 | 6514 | 18024 | 17 | 0 | 27.56 |
| C1 | 240.24 | 179.33 | 457.5 | 98.81 | 4244 | 17720 | 32 | 9 | 28.09 |
| C2 | 243.38 | 181.57 | 456.6 | 97.59 | 4244 | 17720 | 32 | 9 | 27.84 |
| E1 | 243.96 | 171.99 | 616.2 | 106.00 | 5810 | 18231 | 24 | 10 | 27.78 |

The 128-token trial failed on chat 1041. The relay stopped a repeated
word with `repetition_limit`. The run is excluded in full from speed
comparisons. Removing only that turn would hide a quality failure.

For the [numeric records](qwen4-two-sentence.tsv), take IDs 1000–1043.
Divide the sum of visible tokens by total elapsed seconds. Generation
uses total generated tokens over predicted seconds. First text is the
median over the 44 client timestamps. The script count is the number
of code points in U+3040–30FF, U+3400–9FFF or U+0400–04FF. It cannot
establish linguistic quality. Compare answer groups only within the
same question. Other rows cover 79 exact controls and story 900.
The retrieval time on row 900 belongs to a separate uncached request
with 392,679 prompt tokens. Replaying the app requires the local fixtures.

## Reading the results

Two 96-token runs reached 180.45 delivered tokens/s pooled, up 28.35%
over M7B. A paired bootstrap over question IDs (10,000 samples, NumPy
seed 97, pooling repeats per ID) put the change between +12.2% and
+54.6% at 95%. This only describes question mix. Generated speed fell
4.72%. Averaging the two timings per question, 36 of 44 reached the
first text sooner and 32 finished sooner. Two chats contained unintended
Chinese fragments in both runs. Keep this setting experimental.

In the completed runs above, all 79 exact outputs and the long story
matched the reference hashes. The same three controls failed (103, 150,
156). Both C runs matched on all 124 answer hashes. B and E are single
runs. Their timing needs independent repetition. B had no script matches.
E contained unintended Chinese text in two answers. These checks cannot
certify the semantic quality of free-form replies.

[Public scoring probes](qwen4-ko-budget-probes.md) cover different
questions and use a separate API path.

## Forced budget checks

The direct Chat Completions probe used the same model, context ceiling,
slot count and workers, with a 4,096-token output limit and temperature
zero. The server ran without either Korean cap. We sent each of the 80
public prompts once per condition, either omitting the request budget
or overriding it explicitly. A separate routing test checked all 80
inputs against the optional policy. It excludes all 64 word problems
and selects all 16 recall questions. The counts below measure forced
budgets, not the automatic policy.

| Request budget | Word problems /64 | Recall /16 | Incomplete |
| --- | ---: | ---: | ---: |
| Server default | 60 | 13 | 0 |
| 192 | 59 | 13 | 0 |
| 160 | 60 | 13 | 0 |
| 128 | 60 | 14 | 0 |
| 96 | 60 | 13 | 0 |

The default and 96 missed the same IDs (3, 27, 38, 52, 68, 73, 77).
At 192, item 7 included the right number but appended a follow-up after
it. At 128, item 73 followed the requested format. Item 68 returned
주황색 instead of 주황 in all five runs. It counts as a strict mismatch
even though the color is correct. These results do not establish broad
accuracy parity. No candidate was made the default.

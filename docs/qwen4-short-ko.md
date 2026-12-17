# Short Korean chat on one RTX 5070 Ti

[384K Prose](qwen4-korean-prose.md#setup) caps thinking at 96 tokens on
short Korean questions at low effort. To turn the cap off, run the server
from the repository root with the following command.

```sh
bin/basalt serve --config models/qwen4-35b-5070ti-384k-prose.json --short-ko-budget-tokens 0
```

Alternatively, remove `"short-ko-budget-tokens"` from the model entry.
Other presets leave the cap off. The [eligibility rules](configuration/sampling.md#short-korean-chat)
cover the last user message. A short prompt can still need substantial
reasoning. Turn the cap off for demanding work. A caller can supply
an explicit reasoning budget to override it.

## Coverage depends on the questions

On a separate 44-chat QuantumAI replay, only **one** request matched the
single-sentence rule. Across the two runs per setting, the app delivered
140.23 tokens/s without the cap and 140.59 with it. Both settings used
12,654 reasoning tokens per run. The only changed chat used 54 reasoning
tokens either way. The change in delivery came with a longer reply.
The earlier 40-chat results below should not be extrapolated to this mix.

See the [44-chat measurements and failure cases](qwen4-two-sentence.md).
The [two-sentence option](configuration/sampling.md#short-korean-chat)
is disabled by default. Check both [reasoning regressions](qwen4-ko-budget-probes.md)
and repeated app outputs before setting a second budget.

## What changed

The server now restores the Korean filter state when a thinking budget
splits a reply into multiple passes. An optional per-model cap then
limits thinking for eligible questions. It applied to 33 of the 40
distinct chats, and to none of the 79 controls or the long story.
The two policies used the same 393,216-token limit and DFlash2 settings.

With the cap, aggregate visible delivery rose from 134.29 to 158.63
tokens/s (+18.1%). Generation fell from 222.37 to 215.61
tokens/s (-3.0%). Reasoning dropped from 35.6% to 21.1% of generated
tokens. The app delivered 32,988 visible tokens across 80 turns versus
30,228 for the control. Mean completion time moved from 2813.6 to
2599.5 ms. The gain includes a change in answer length.

Median time to first text fell from 644.5 to 467.7 ms. Across the 80
paired observations, first text arrived sooner in 63 and the full turn
finished sooner in 51. The first 20 questions measured 128.77 and 156.16
delivered tokens/s. A separate 20 measured 140.49 and 161.22. Only 42
of the 80 turns with the option enabled reached 150 delivered tokens/s
individually. None reached both
250 generated and 150 delivered tokens/s. The generation goal remains open.

## App measurements

Each row started a fresh server. Base used 384K Prose as it was then,
without a cap.
Route added only the 96-token cap. Both used the same native build
(`b503513b`, SHA-256 `82dee65dc6ead6000318d9bd2b924ecab343c66fb86b1031aad76f54ee3682a3`)
and Python server at `03dcf61d`. We used one 16 GB RTX 5070 Ti at 300 W,
Qwen4-35B-A3B NVFP4, WSL2, CUDA 13.3, driver 621.12, QuantumAI backend
`e7b36f8` and Codex 0.177.3. The local app used its Responses relay and
WebSocket client. Browser rendering and the remote tunnel are outside
these timings.

| Run | Retrieval (s) | Generated (tok/s) | Delivered (tok/s) | Median first text (ms) | Mean elapsed (ms) | Reasoning (%) | Draft acceptance (%) | Delivery ≥150 /40 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PlusBase1 | 28.08 | 222.49 | 134.31 | 644.5 | 2813.3 | 35.61 | 52.47 | 14 |
| PlusRoute96a1 | 28.13 | 215.52 | 158.53 | 465.0 | 2601.2 | 21.06 | 49.63 | 21 |
| PlusRoute96a2 | 28.25 | 215.70 | 158.73 | 469.6 | 2597.8 | 21.06 | 49.63 | 21 |
| PlusBase2 | 28.09 | 222.26 | 134.28 | 641.2 | 2813.9 | 35.61 | 52.47 | 14 |

All four starts retrieved three values from 392,679 uncached tokens.
The first long allocation reduced the expert cache from 6,694 to 4,106
slots. We followed the [Prose test order](qwen4-korean-prose.md#controlled-replay)
and appended 20 new threads after the story. Chat rates include only the
two groups of short conversations. All 160 chat turns completed.

For the [per-turn data](qwen4-short-ko.tsv), pool `chat` and `extra` rows.
Divide total `predicted_n` by total `predicted_ms` for generation and
total retokenized `visible` by total `elapsed_ms` for delivery. Multiply
both by 1,000. The cap column is the selected short-chat limit. Zero
means the normal policy. The 96-token cap can incur wrap-up tokens.
The [remaining columns and scores](qwen4-korean-replay.md#validation-in-quantumai)
follow the earlier benchmark. Replaying the full request stream requires
the local fixtures.

## Scored answers

We compared four thinking policies on 168 generated Korean questions with
known answers and 20 open-ended chats. The questions cover arithmetic,
dates, tables, ordering, Python output, word problems, facts, spelling
and format rules. Each question ran once per policy and each chat twice,
at temperature 0 and seed 97. The server ran on the same GPU with the
Prose settings except an 8,192-token context and 20 CPU workers. We called
Chat Completions directly, so these rates exclude the app.

Here every request carried the cap, including the 120 questions the short
Korean rule would leave uncapped. "Eligible" counts the 48 it selects.
All 20 chats are eligible.

| Policy | Eligible /48 | Other /120 | Chat delivered (tok/s) | Chat median first text (ms) | Chat reasoning (%) | Chats with Han characters /20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Low effort, no cap | 48 | 119 | 178.6 | 838 | 29.7 | 0 |
| 96 tokens | 48 | 117 | 217.4 | 381 | 13.5 | 0 |
| 48 tokens | 48 | 118 | 233.6 | 216 | 8.9 | 4 |
| Reasoning off | 46 | 116 | 259.5 | 65 | 0.2 | 1 |

The two answers lost at 96 tokens were an ordering puzzle and a recursive
function. The rule selects neither. A 48-token cap was faster but put Han
characters into four chats. Turning reasoning off lost six answers and
gained one, and one reply ran to the output limit without an answer.

Only 16 of the 48 eligible questions used more than 96 thinking tokens
without a cap, so this is a small test of harder short questions. Chat
answers were not graded for content. The 96-token replies were 6% shorter
in visible tokens.

## Quality and limits

All 120 answers and their token and draft counts repeated within each
pair. Both policies produced identical text on all controls (57/60
original, 60/60 corrected, 15/15 mixed) and the 2,110-token story.
The story had eight chapters of at least 459 characters and the required
end marker. These checks cover a fixed history. They do not establish
general accuracy on open-ended chat or BF16 equivalence.

The first 20 chats had no script flags in either policy. Three of the
additional 20 were flagged in each. Both included A/B speaker labels
and MONSTERA. A stray “such” in Base disappeared, while Route used
the brand name Crocs on another turn. A capped story in the short-chat
set (ID 97) also contained awkward phrasing. A clean script check alone
cannot establish fluency.

In separate exploratory runs on this 300 W GPU, a blanket 112-token cap
left one of 20 replies incomplete at 16,384 output tokens. Counting its
time reduced delivery from 156.70 to 113.10 tokens/s. Raising the DFlash2
cumulative threshold scale from 1.10 to 1.30 with the scoped cap increased
draft acceptance from 50.69% to 54.81%, but four chats triggered language
review. These single runs informed selection and do not establish a speedup.

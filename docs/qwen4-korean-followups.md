# Korean chat after the greedy head change

We ran QuantumAI on one RTX 5070 Ti with the [same engine settings and
measurement definitions](qwen4-greedy-head.md#reproduction) as the
44-question test. The A build used 12 workers, B changed only the greedy
screen, and C also increased workers to 20. Results apply to this host
and local backend. Timing starts at the local client and ends at completion.
It excludes the browser and remote network.

## Ten conversations with corrections

Each of six fresh starts passed a separate 392,679-token cold retrieval
request and one control. We opened ten local read-only WebSocket threads.
Within each thread, the first question included a meeting number and the
third corrected it. The fourth turn asked for the current number. We kept
that short check out of throughput calculations.

| Group | Original, 12 | New, 12 | New, 20 |
| --- | ---: | ---: | ---: |
| First question | 245.19 / 145.04 | 253.08 / 149.40 | 254.21 / 149.96 |
| Two follow-ups | 241.49 / 180.92 | 250.88 / 187.62 | 253.08 / 188.97 |
| All three | 242.94 / 166.67 | 251.75 / 172.38 | 253.52 / 173.38 |

Cells give generated / delivered tokens per second, pooling two starts
in A B C C B A order. The 30 answers in each start used 16,117 generated
tokens. At 20 workers, 17 of 60 turns reached both 250 generated and
150 delivered tokens/s. None reached 300 generated tokens/s.

For C, first questions and follow-ups had similar generation rates.
Reasoning consumed 36.3% of generated tokens on first questions and
20.9% on follow-ups. Mean uncached input fell from 210 to 48 tokens.
Per 100 visible tokens, generation took 619 versus 502 ms, input took
42 versus 21 ms and remaining time was 6 versus 7 ms. The questions
and their positions changed together. We cannot isolate the effect
of caching or reasoning from this comparison.

Across the six starts, all 60 corrected numbers matched exactly.
No answer contained a different thread's corrected number. All
41 final texts per start, normalized requests, generated token counts
and proposed and accepted draft counts matched the reference. The
checks cover these ten threads, with no independent grading of prose.

In an earlier pilot, a request about organizing sketches led to three
model calls on one turn, including two tool requests. We stopped that
run. All three substantive prompts in every measured thread explicitly
requested conversation without tools. All measured turns completed
in one call. See the [thread measurements](qwen4-head-threads.tsv).
Turn 0 is the control and turn 4 the number check. Times are in ms.

## First-proposal agreement

We separately traced the draft ID, its score and the target output
at each verification step. We checked emitted text, generated token
counts and draft totals against uninstrumented runs. The traces were
excluded from all timings. Only aggregate counts are published.

| Questions | Reasoning match | Body match | Mean body score | Body match when next token includes Hangul |
| --- | ---: | ---: | ---: | ---: |
| 44 single turns | 3,175/4,298 | 3,698/7,375 | 0.800 | 2,329/5,658 |
| Final 16 of those 44 | 1,196/1,627 | 1,531/2,894 | 0.809 | 942/2,161 |
| 30 turns across 10 threads | 1,205/1,606 | 2,516/4,650 | 0.801 | 1,646/3,597 |

The comparison uses the first DFlash2 proposal against the next token
actually emitted. It excludes steps without a first proposal, windows
that cross the reasoning boundary and any initial prompt replay before
the first DFlash2 block. A token counts as Hangul if its individual
decoding contains a Hangul syllable or compatibility jamo. Byte fragments
are classified separately. The matches differ from whether the engine
kept a proposed row in 10 windows out of the 44 chats and six windows
across the ten threads. We used emitted tokens throughout.

In the final 16 chats, first-proposal agreement was 73.5% in reasoning
and 52.9% in the visible answer. In the ten threads it was 75.0% and
54.1%. The drafter's score alone would substantially overestimate body
agreement if interpreted as a probability of acceptance. The samples
are conditional on the current length policy and the generated texts.

See [agreement counts](qwen4-head-agreement.tsv). QC1 covers single
turns, QM1 covers the thread test. The high-score miss column uses
a score of at least 0.90. The static list excludes any additional
context rows inserted at runtime.

## How much context is in use?

For a separate experiment we filled progressively more of the 393,216
token limit through the app's local Responses relay. Each of six starts
used the same five synthetic Korean journals in increasing size order.
Each journal included three distinct four-digit numbers near 5%, 50%
and 95% of the document. We requested the numbers in order and a
five-paragraph welcome letter. We set the output cap to 2,048. No input
tokens were cached on these 30 calls.

| Input tokens | Original generation | New generation, 12 | New generation, 20 | Input s, 20 | Delivery, 20 | Expert hit rate |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8,169 | 216.31 | 226.27 | 228.75 | 0.554 | 143.38 | 98.4% |
| 65,508 | 201.69 | 211.96 | 212.99 | 3.702 | 86.70 | 98.2% |
| 131,065 | 193.11 | 200.33 | 201.18 | 7.535 | 44.42 | 97.4% |
| 262,124 | 182.22 | 191.43 | 191.60 | 16.113 | 24.90 | 95.9% |
| 390,121 | 156.24 | 163.53 | 163.47 | 25.855 | 14.14 | 92.7% |

Generation and delivery are in tokens/s. For 20 workers, window
time grew from 6.93 to 9.30 ms. The expert hit rate fell as the inputs
grew. This experiment cannot separate attention, expert residency and
the effect of the changing text. At the longest input the new screen
saved about 0.13 s of generation, with roughly 26 seconds spent on
input alone. Each trial included one letter per length.

All 30 attempts returned the numbers correctly and finished. At a
given length, all six final answers and draft counts were identical.
The [per-call table](qwen4-head-context.tsv) counts blank-line-separated
blocks after the numbers. At 8,169 tokens the letter had six paragraphs.
At 262,124 tokens a Markdown rule preceded the five paragraphs. The
other three lengths returned five paragraphs directly. Repeated journals
with simple lookups are a limited test of long-context quality.

## Local server overhead

Before changing the screen we used a C++ client to replay the same
engine protocol as a local Python Responses server on revision
`1314c2ae`. We started the same executable eight times in server,
direct, direct, server, direct, server, server, direct order. Each
start had one warm-up and the 12 initial chat prompts. Python launched
the direct test and parsed the results afterwards. The direct client
skipped HTTP and final-text assembly.

[Per-request measurements](qwen4-head-protocol.tsv) use PA for the
server and PB for direct execution. Generation rates were 234.621 and
234.577 tokens/s, respectively. The difference was smaller than the
run-to-run standard deviations of 0.242 and 0.308. The generated token
counts, windows, proposals and accepted tokens were the same. In the
server runs the residual after input and generation averaged 4.93 ms
per request, including local transport. Removing that entire residual
at fixed output and engine time would move delivery from 151.54 to
151.80 tokens/s. This comparison covers one local request at a time.

## Locating the first missed Hangul token

A second diagnostic build captured the top 16 candidates for each of
the first two draft positions. We matched all draft and verification
records byte for byte with the earlier traces before using these
counts. The diagnostic builds were excluded from speed tests.

| Questions | First mismatches with Hangul target | Missing from static list | Outside top 16 | Inside top 16 |
| --- | ---: | ---: | ---: | ---: |
| 44 single turns | 3,329 | 0 | 1,951 | 1,378 |
| Final 16 of those 44 | 1,219 | 0 | 695 | 524 |
| 30 turns across 10 threads | 1,951 | 0 | 1,091 | 860 |

In 5,658 positions where the next token contained Hangul, the raw
top-ranked candidate matched 1,940 times. After selection, 2,329
matched. Of 2,304 windows that checked at least two drafts, both
proposals matched 693 times. Both targets appeared in their respective
shortlists in 1,157 windows. This is a property of the recorded paths.
The next window can change when the draft changes.

We tried adding one Hangul token that had followed a matching suffix
of two to eight tokens in text already emitted in that thread. Before
thresholding, this recovered 1 of the 695 missing targets on the final
16 and 4 of 1,091 on the ten threads. A threshold chosen on the first
28 chats gave zero net improvement on both evaluations. No serving
change was made. See [shortlist counts](qwen4-head-ranking.tsv) and
[history test](qwen4-head-history.tsv). In the shortlist table, pairs
count positions with two proposals verified. Pair matches require both
emitted tokens to agree with the draft.

## Replaying the original 384K Prose questions

We checked the question file and executable digests against the
[original Prose test](qwen4-korean-prose.md#controlled-replay). A in
this section is the older Prose executable with digest starting
`9b706b69`. B and C use `3cd43a7b`. We kept the model on WSL2 ext4,
used the same local Python service and QuantumAI app for all builds,
and ran A B C C B A. Each start had a separate 392,679-token retrieval
check followed by the original 100 tasks in order.

| Executable, workers | Generation | Delivery | First text, median ms |
| --- | ---: | ---: | ---: |
| Early Prose, 12 | 235.27 | 134.77 | 515.1 |
| Current, 12 | 250.91 | 143.19 | 512.1 |
| Current, 20 | 253.76 | 144.67 | 515.3 |

Generation and delivery cover only the 20 chats and are in tokens/s.
C gained 7.86% and 7.35% over the early executable, respectively.
These gains include changes before the greedy screen. Each build
returned identical texts and counts across the six starts, with 76/79
literal matches. IDs 103, 150 and 156 contained an extra particle.
The story used 2,383 tokens, with eight ordered chapters of at least
428 characters and the required ending. Three chat replies included
seven Han characters in total.

In C, the photo organization question reached 302.48 and 300.87
generated tokens/s. Its 1,231 generated tokens included 905 reasoning
tokens. Only 325 tokens were visible. Delivery was 76.81 and 76.47
tokens/s. Just 2 of 40 turns reached 250 generated and 150 delivered
tokens/s together. A separate transcription control (187) returned the
correct three-token text after about 19 seconds. The trace reported
12,288 reasoning tokens. We counted it in accuracy only.

The [replay table](qwen4-head-legacy.tsv) distinguishes agreement with
A in this run from agreement with the saved historical text. Only
77/100 texts matched the earlier archive. The automatically inserted
date and environment path differed in all 100 normalized inputs.
The speed comparison above uses the matched inputs from this run.

## Explicit copying and extraction

A dedicated run used the same 20-worker configuration and changed only
the model entry's `reasoning-budget-tokens`. After the cold context
check and one warm-up, we asked 15 original questions and 32 additional
ones about literal strings or extracted values. We ran default, 96,
32, 32, 96, default. Each answer had to finish without tools and
match the expected string after trimming only outer whitespace.

| Budget | Correct | Total seconds | Median ms | Mean seconds on ID 187 |
| --- | ---: | ---: | ---: | ---: |
| Prose default | 94/94 | 80.24 | 345.84 | 19.00 |
| 96 | 94/94 | 35.79 | 345.02 | 0.52 |
| 32 | 92/94 | 29.77 | 316.56 | 0.33 |

The 96-token budget reduced aggregate time by 55.4%. Excluding ID 187,
the reduction was 17.8%. On the new 32 alone it was 11.5%. Median time
changed little. The limit left room for closing tokens, so reported
reasoning on ID 187 was 112 tokens with a budget of 96. At 32, both
attempts on ID 184 returned the entire assignment when asked for only
the value after the equals sign.

For a dedicated copy or extraction instance matching the setup above,
set `"reasoning-budget-tokens": 96` in the model entry. This affects
other requests on that instance, so keep the general Prose defaults
for mixed use. The [copy measurements](qwen4-head-transcription.tsv)
use TA for default, TB for 96 and TC for 32.

## Long inputs on consecutive requests

For the same 390K journal we varied the last question. A asked for
a welcome letter and B requested a guide. We sent A A B B and B B A A
on two fresh local app relays using the 20-worker build.

| Request | Reused tokens | Wall time, seconds | Delivered tokens/s |
| --- | ---: | ---: | ---: |
| First | 0 | 29.87–30.38 | 13.1–18.9 |
| Exact consecutive repeat | 390,115–390,117 | 3.53–3.67 | 133.6–147.0 |
| Changed last question | 0 | 28.76–29.23 | 14.3–15.7 |

All eight responses returned the three numbers correctly. For each
question the two replies from immediate repeats matched one another.
They differed from that question's first reply on a fresh server.
In the [reuse table](qwen4-head-reuse.tsv), equality is against the
first request for that question on its fresh server. The speedup on
identical requests does not predict the cost of a follow-up question.

## Isolating automatic context changes

We replayed the nine requests for IDs 180, 144, 156, 0–4 and 97 from
the local app traces on the current 20-worker build. The first was a
warm-up. We varied only the date and the environment path included in
the model input. Four fresh starts used the archived values, a changed
path, a changed date, then both changes. We repeated in reverse order.
One interrupted process was excluded and its condition was restarted.

Changing the path alone or the date alone changed the text of all six
open-ended replies. Each of the 36 requests matched its own repetition
in text, generated count and proposed and accepted draft counts. Text
differences do not establish a quality loss. The [metadata table](qwen4-head-metadata.tsv)
uses ZA for archived, ZP for path only, ZD for date only and ZC for
both. It omits the actual paths, dates and model inputs.

## Optional limit on short Korean turns

After the original question replay, we repeated the same 100 tasks on
two more fresh starts with 20 workers. We added only the existing
[short Korean option](qwen4-short-ko.md), setting
`short-ko-budget-tokens` to 96 in the model entry. The copy-specific
budget was off. Sixteen of the 20 chats were eligible.

| Two starts each | Generation | Delivery | Median first text ms | Mean wall s | Reasoning share |
| --- | ---: | ---: | ---: | ---: | ---: |
| Default, 20 workers | 253.76 | 144.67 | 515 | 2.70 | 39.3% |
| Short Korean, 96 | 249.94 | 164.69 | 422 | 2.33 | 29.1% |

The two additional starts reached 249.45 and 250.43 generated tokens/s.
The pooled rate was below 250. Delivery rose 13.8%, while total visible
length fell from 15,648 to 15,346 tokens. Eight of 40 reached both
250 generated and 150 delivered tokens/s, up from two.

All 100 outputs and counts matched between the additional starts.
All 79 controls and the story matched the default run. The cold lookup
passed twice. Sixteen of 20 chat replies changed from default. Two
contained five Han characters in total. Open answers did not receive
independent quality scores. The [turn comparison](qwen4-head-short.tsv)
uses HC for default and SC for the short Korean option. This was a
sequential follow-up, without alternating conditions.

## Can a repeated long request reproduce its first answer?

We sent the **same** 390,121-token request three times per fresh process.
It asked for three numbers and a five-paragraph welcome letter. The local
Responses relay, seed 97, temperature zero, one slot, 20 workers and
393,216-token ceiling stayed fixed. We checked the serialized request
hashes and the actual answer strings. Generation totals include reasoning.

| Trial | Fresh starts | Prompt tokens reused in order | Generated tokens in order | Distinct texts per start |
| --- | ---: | --- | --- | ---: |
| FN, prompt-cache 0 | 2 | 0 / 0 / 0 | 562 / 543 / 543 | 2 |
| FW, prompt-cache 2 | 2 | 0 / 390,117 / 390,120 | 627 / 573 / 472 | 3 |
| FP, previous CUDA, prompt-cache 2 | 1 | 0 / 390,117 / 390,120 | 627 / 573 / 472 | 3 |
| FK, prompt-cache 0 and full KV pool | 2 | 0 / 0 / 0 | 471 / 471 / 471 | 1 |

FN and FW ran in FN, FW, FW, FN order. Within each condition the two
starts matched at each request position in text, reasoning count,
generation count and draft statistics. The previous build FP also
matched FW at **all three positions**. The changes between successive
requests were already present before the CUDA screening change.

With prompt reuse off, the first FN reply diverged from the second at
visible token index 19 (zero based). Both starts reduced the expert
cache from 4,121 to 4,102 slots during the first generation as the KV
allocation grew by 32 MiB. The next two requests kept 4,102 slots.
Disabling prompt reuse alone did not restore identical text.

For FK we added only `kv-pool full` to FN, keeping the fixed 640 MiB
replay budget. The server reserved 4.43 GiB for KV at startup. During
the same 32 MiB growth, the expert cache stayed at 4,198 slots.
The six replies matched in text, generation count (471), reasoning
count (53) and draft counts (187 of 378 accepted). The answer differed
from FN and FW. All 21 requests returned the three correct numbers
and five paragraphs. Full rereads under FK took 28.74–29.15 seconds
end to end, delivering 14.41 visible tokens/s overall.

This single input supports a diagnostic comparison. We did not isolate
expert placement from other effects of changing the pool. We did not
test prefix reuse with the full pool or adopt either setting by default.
A regression test should compare matching request positions across
builds and separately check repeats within one process.

In the [request data](qwen4-head-cold.tsv), `same_answer` and
`same_counts` refer to the first request of that start. `same_restart`
compares against the same position on the first start in that condition
(FP compares against FW). A first start matches itself. A value of -1
in `first_difference` means the visible tokens all matched.

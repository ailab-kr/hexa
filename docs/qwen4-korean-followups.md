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

# Measuring skipped first proposals in Korean chat

Keep the [adaptive Korean policy](qwen4-adaptive-ko.md) unchanged. Neither
the trained selector nor the one-token CUDA variants established faster
delivery with the required output stability. Only the diagnostic is enabled
on request. It makes no additional model calls.

## Reproduce the diagnostic

On a dedicated Qwen4 DFlash2 server with a single running slot, append
`draft_first_probe=1` to the existing `--exp` list and enable `--draft-log PATH`.
Use the [serial measurement procedure](fast-replay.md). Restrict requests to
greedy text decoding without tools or a grammar. In the slot path, the
optional record `F 1 MATCH CONFIDENCE` immediately precedes its width-one
`W` record. It contains a match bit and a probability rounded to six decimal
places. The probe compares a retained but unoffered first draft with the
actual first output after filtering. It records neither token ID. A matching
proposal is not a committed draft and never counts toward acceptance.

Read `draft_phases.answer.unoffered_first`. As with the existing prefix
statistics, each pass's first and terminal windows and windows spanning
the reasoning boundary are excluded. Coverage divides observed cases by
eligible no-offer windows. The match rate divides matches by observations.
A missing proposal is unknown. Older logs have zero observations and a null
match rate. Each decile starts at its lower bound, and the last includes 1.
This diagnostic does not predict how the next verification would change
if the proposal actually ran. Other execution paths can have lower coverage.

## Observations

The [local app setup](qwen4-draft-cost.md) used a single RTX 5070 Ti,
Qwen4-35B-A3B NVFP4, 393,216 context, INT8 KV, spec 8, temperature 0,
seed 97 and 6,566 expert slots. We compiled the probe against the current
source and replayed it on the previous native build (be53273fa with the
slot change, linked against its existing libraries). The Python service
used a18a9f235 with the analyzer change. This isolates the slot probe from
other native changes. The 44 chats used the local QuantumAI backend over
WebSocket. Delivery includes the wait for the reply. Remote networking
and browser rendering are outside the clock.

X0 and X1 were fresh starts with the optional diagnostic active. Delivery
was 195.60 and 196.36 visible tokens/s. The two runs had identical first-match
counts and matched the P4 baseline on all 124 outputs, including the
4,409-token story. Both retained 76/79 exact answers. The same three
names had an extra syllable. The separate uncached retrieval at 392,679
input tokens passed in 28.28 and 27.92 seconds. Logged runs cannot establish
a change to uninstrumented speed.

Of 11,088 eligible answer windows, 4,308 offered nothing. We could compare
4,307 first candidates. Just 545 matched (12.65%). One window lacked
comparable evidence. Counting all pass positions, including reasoning and
terminal windows in an exploratory trace, had given 551 of 4,329.

| First candidate confidence | Matches | Observations | Match rate |
| --- | ---: | ---: | ---: |
| 0.10 to below 0.20 | 16 | 334 | 4.79% |
| 0.20 to below 0.30 | 108 | 1,218 | 8.87% |
| 0.30 to below 0.40 | 176 | 1,458 | 12.07% |
| 0.40 to below 0.50 | 245 | 1,297 | 18.89% |

These are conditional rates among skipped candidates. The same thresholds
cannot be assumed to hold on other prompts. Even finding all 545 matches
would supply about 0.047 additional first matches per original verification
window (545 / 11,554), before paying for extra rows. The [earlier fixed-cost
estimate](qwen4-draft-cost.md) required an increase of about 0.20 decoded
tokens per window. This comparison is a scale estimate, not a throughput
bound. Changing a draft can change the entire subsequent sequence.

## Exploratory candidates

The [numeric results](qwen4-first-probe.tsv) contain no text or token IDs.
V0, V2 and V7 repeat the exploratory instrumentation on the first 12 chats
after the warm control. Between those runs delivery varied from 187.48 to
196.52 tokens/s. V0 also ran the remaining 32 chats. The short screens
are single observations and use a more verbose probe than the released one.

- V1 staged one activation row per NVFP4 tile. V3 also replaced the
  per-group scan with a warp vote and used three gate/up stages. V4
  narrowed the block. V5 changed only gate/up with two stages. We saw
  capture markers for the new dispatches. The single-token verification
  timer includes host work and waits. V3's 4.992 ms was close to V2's
  4.979 ms. All four preserved the 12 outputs. No timing change justified
  advancing a kernel.
- V6 reranked the first 16 proposals in the CUDA candidate walk, keeping
  the existing first confidence for scheduling. Two 12-hidden-unit networks
  used current and next-position scores, rank, concentration and token
  features including Hangul and leading space. We trained the scoring
  layers on CPU using 30 development prompts and selected a margin on
  another ten. The draft backbone and target weights stayed fixed.
  Previously collected comparison sets covered 16 prompts each. They
  were not new blind tests.

| Fixed positions | Original first matches | Reranked first matches | Net |
| --- | ---: | ---: | ---: |
| 4,319 | 1,604 | 1,643 | +39 |
| 3,767 | 1,547 | 1,554 | +7 |

The combined gain was 46 of 8,086 positions (+0.57 percentage points).
Resampling whole prompts within each set gave a 95% percentile interval
of +0.13 to +1.02 points (20,000 paired draws, seed 1217). This interval
covers fixed-position selection only. In the app, V6 changed all 12 answer
hashes and tokens per window fell from 1.533 to 1.499. The screen does not
show that the changed answers were wrong. It fails the exact replay gate.
The next study should evaluate the full accepted prefix per millisecond
on fresh prompts, including the probability that the target is absent
from the shortlist.
